"""
Tool usage benchmark: how often each agent uses each tool, how long it takes, how often it fails,
and where the orchestration spends its time.

While short scenarios run with the real system, every tool and orchestration component is wrapped
(no agent code changes): agent steps, model predictions, sensor reads, message-bus operations,
decision-log writes, masters, supermaster, safety rules, executor, sensor layer, world events and
SUMO itself. Every call is attributed to the agent that made it. Times are "self time": a master's
time excludes the agent steps it calls, so components add up to the total.

Outputs (results/benchmark/): tools_registry.csv (who may use what), tools_usage.csv (calls, time,
failures per agent and tool), tools_agents.csv, tools_orchestration.csv, tools_usage.png, tools_matrix.png.

  python scripts/benchmark.py tools [--quick]
"""
import importlib
import inspect
import os
import pkgutil
import time
from collections import defaultdict
from contextlib import contextmanager

import numpy as np
import pandas as pd

from ..core import config, tools as registry

OUT = config.path("results", "benchmark")
RUNS = [("combined", "traffix", 15), ("emergency", "traffix", 10),
        ("morning_peak", "traffix_predictive", 10), ("morning_peak", "traffix_rl", 10)]


class Recorder:
    def __init__(self):
        self.stack, self.agent = [], "orchestration"
        self.calls, self.fail = defaultdict(int), defaultdict(int)
        self.total, self.self_time = defaultdict(float), defaultdict(float)
        self.samples = defaultdict(list)

    def run(self, key, fn, *a, **kw):
        frame = [time.perf_counter(), 0.0]
        self.stack.append(frame)
        try:
            return fn(*a, **kw)
        except Exception:
            self.fail[key] += 1
            raise
        finally:
            elapsed = time.perf_counter() - frame[0]
            self.stack.pop()
            if self.stack:
                self.stack[-1][1] += elapsed
            self.calls[key] += 1
            self.total[key] += elapsed
            self.self_time[key] += elapsed - frame[1]
            if len(self.samples[key]) < 4000:
                self.samples[key].append(elapsed)


REC = None


def _wrap(cls, name, key_fn):
    orig = getattr(cls, name)

    def wrapper(self, *a, **kw):
        if REC is None:
            return orig(self, *a, **kw)
        return REC.run(key_fn(self, a, kw), orig, self, *a, **kw)
    setattr(cls, name, wrapper)
    return (cls, name, orig)


class ModelProxy:
    """Times predict / predict_proba of a loaded model, attributed to the agent that owns it."""

    def __init__(self, model, tool, agent):
        self._m, self._tool, self._agent = model, tool, agent

    def __getattr__(self, name):
        attr = getattr(self._m, name)
        if name in ("predict", "predict_proba") and REC is not None:
            return lambda *a, **kw: REC.run(("tool", self._agent, self._tool), attr, *a, **kw)
        return attr

    def __getitem__(self, k):                        # the forecast file holds a dict of two models
        return ModelProxy(self._m[k], self._tool, self._agent)


def _agent_classes():
    from ..agents.base import Agent
    import traffix.agents.junction as j
    import traffix.agents.network as n
    out = []
    for pkg in (j, n):
        for m in pkgutil.iter_modules(pkg.__path__):
            mod = importlib.import_module(f"{pkg.__name__}.{m.name}")
            for _, c in inspect.getmembers(mod, inspect.isclass):
                if issubclass(c, Agent) and c is not Agent and c.__module__ == mod.__name__:
                    out.append(c)
    return out


@contextmanager
def instrument():
    global REC
    from ..agents.base import Agent
    from ..core.decision_log import DecisionLog
    from ..core.messages import MessageBus
    from ..orchestration.master import Master
    from ..orchestration.safety_rules import SafetyRules
    from ..orchestration.supermaster import Supermaster
    from ..orchestration.system import TraffixSystem
    from ..simulation import backend
    from ..simulation.executor import Executor
    from ..simulation.sensors import SensorLayer as Sensors
    from ..simulation.world import World
    REC = Recorder()
    patches = []
    agent_of = lambda self: getattr(self, "name", type(self).__name__)

    # agent steps: set "who is calling" for every tool used inside
    for cls in _agent_classes():
        if "step" in cls.__dict__:
            orig = cls.__dict__["step"]

            def make(orig):
                def step(self, now):
                    if REC is None:
                        return orig(self, now)
                    outer, REC.agent = REC.agent, agent_of(self)
                    try:
                        return REC.run(("agent", REC.agent, "step"), orig, self, now)
                    finally:
                        REC.agent = outer
                return step
            setattr(cls, "step", make(orig))
            patches.append((cls, "step", orig))

    orig_load = Agent._load

    def load(self, filename):
        m = orig_load(self, filename)
        return ModelProxy(m, "model:" + filename.replace(".joblib", ""), agent_of(self)) if m is not None else None
    Agent._load = load
    patches.append((Agent, "_load", orig_load))

    tool = lambda t: (lambda self, a, kw: ("tool", REC.agent, t))
    for name, t in [("lane", "sensor.lanes"), ("edge_travel_times", "sensor.travel_times"),
                    ("vehicles_planning", "sensor.route_plans")]:
        patches.append(_wrap(Sensors, name, tool(t)))
    patches.append(_wrap(MessageBus, "post", lambda self, a, kw: ("tool", REC.agent, f"send:{a[0].kind}")))
    patches.append(_wrap(MessageBus, "publish", lambda self, a, kw: ("tool", REC.agent, f"publish:{a[0].kind}")))
    patches.append(_wrap(MessageBus, "unpublish", lambda self, a, kw: ("tool", REC.agent, f"publish:{a[0]}")))
    patches.append(_wrap(MessageBus, "inbox", tool("bus.inbox")))
    patches.append(_wrap(MessageBus, "published", tool("bus.facts")))
    patches.append(_wrap(DecisionLog, "log", tool("log")))

    comp = lambda c: (lambda self, a, kw: ("component", c, ""))
    for cls, name, c in [(Master, "step", "masters"), (Supermaster, "step", "supermaster"),
                         (Executor, "request", "executor"), (Executor, "step", "executor"),
                         (Sensors, "update", "sensor layer"), (World, "step", "world events"),
                         (TraffixSystem, "step", "system (other)")]:
        def make_comp(orig, c):
            def f(self, *a, **kw):
                if REC is None:
                    return orig(self, *a, **kw)
                outer, REC.agent = REC.agent, c
                try:
                    return REC.run(("component", c, ""), orig, self, *a, **kw)
                finally:
                    REC.agent = outer
            return f
        orig = getattr(cls, name)
        setattr(cls, name, make_comp(orig, c))
        patches.append((cls, name, orig))
    for name, f in inspect.getmembers(SafetyRules, inspect.isfunction):
        if not name.startswith("_") and not isinstance(inspect.getattr_static(SafetyRules, name), staticmethod):
            patches.append(_wrap(SafetyRules, name, comp("safety rules")))

    traci = backend.traci
    orig_step = traci.simulationStep
    traci.simulationStep = lambda *a, **kw: REC.run(("component", "SUMO", ""), orig_step, *a, **kw)
    try:
        yield REC
    finally:
        traci.simulationStep = orig_step
        for cls, name, orig in reversed(patches):
            setattr(cls, name, orig)
        REC = None


def _stats(rec, key):
    s = np.array(rec.samples[key]) * 1e6
    return {"calls": rec.calls[key], "total_s": round(rec.total[key], 3), "self_s": round(rec.self_time[key], 3),
            "mean_us": round(rec.total[key] / max(rec.calls[key], 1) * 1e6, 1),
            "p95_us": round(float(np.percentile(s, 95)), 1) if len(s) else 0.0, "failures": rec.fail[key]}


def overhead_us():
    """Cost of the measuring wrapper itself, per call (subtracted from tool times)."""
    rec, noop = Recorder(), (lambda: None)
    t = time.perf_counter()
    for _ in range(20000):
        rec.run(("x", "x", "x"), noop)
    raw = (time.perf_counter() - t) / 20000
    t = time.perf_counter()
    for _ in range(20000):
        noop()
    return max(raw - (time.perf_counter() - t) / 20000, 0) * 1e6


def run(quick=False):
    from .notebook_tools import short_run
    os.makedirs(OUT, exist_ok=True)
    reg = pd.DataFrame(registry.registry_table())
    reg.to_csv(os.path.join(OUT, "tools_registry.csv"), index=False)
    violations, _ = registry.check(config.path())
    print(f"Tool registry: {reg.agent.nunique()} agents, {reg.tool.nunique()} tools; "
          f"code check: {'OK' if not violations else violations}")
    usage, agents, comps, sim_minutes = [], [], [], 0.0
    for scenario, controller, minutes in RUNS:
        minutes = max(3, minutes // 3) if quick else minutes
        print(f"  measuring {scenario} with {controller} ({minutes} simulated min)...", flush=True)
        t0 = time.perf_counter()
        with instrument() as rec:
            short_run(scenario, controller=controller, minutes=minutes)
        wall = time.perf_counter() - t0
        sim_minutes += minutes
        for key in rec.calls:
            kind, who, what = key
            row = {"run": f"{scenario}/{controller}", "minutes": minutes, **_stats(rec, key)}
            if kind == "tool":
                usage.append({"agent": who, "tool": what, **row})
            elif kind == "agent":
                agents.append({"agent": who, **row})
            else:
                comps.append({"component": who, "wall_s": wall, **row})
    U = pd.DataFrame(usage).groupby(["agent", "tool"], as_index=False).agg(
        calls=("calls", "sum"), minutes=("minutes", "sum"), total_s=("total_s", "sum"),
        mean_us=("mean_us", "mean"), p95_us=("p95_us", "max"), failures=("failures", "sum"))
    oh = overhead_us()
    U["total_s"] = (U.total_s - U.calls * oh / 1e6).clip(lower=0).round(3)
    U["mean_us"] = (U.mean_us - oh).clip(lower=0).round(2)
    U["calls per sim min"] = (U.calls / U.minutes).round(1)
    U["category"] = U.tool.map(lambda t: registry.TOOLS.get(t, ("?", ""))[0])
    U["declared"] = [t in _declared_for(a) for a, t in zip(U.agent, U.tool)]
    U = U.sort_values(["agent", "calls per sim min"], ascending=[True, False])
    U.to_csv(os.path.join(OUT, "tools_usage.csv"), index=False)
    A = pd.DataFrame(agents).groupby("agent", as_index=False).agg(
        steps=("calls", "sum"), minutes=("minutes", "sum"), self_s=("self_s", "sum"),
        mean_us=("mean_us", "mean"), p95_us=("p95_us", "max"), failures=("failures", "sum"))
    A["ms per sim second"] = (A.self_s / (A.minutes * 60) * 1000).round(3)
    A.to_csv(os.path.join(OUT, "tools_agents.csv"), index=False)
    C = pd.DataFrame(comps).groupby("component", as_index=False).agg(self_s=("self_s", "sum"), calls=("calls", "sum"),
                                                                     wall_s=("wall_s", "max"))
    C = pd.concat([C, pd.DataFrame([{"component": "agents (own logic)", "self_s": A.self_s.sum()},
                                    {"component": "tools (models, sensors, bus, log)", "self_s": U.total_s.sum()}])],
                  ignore_index=True)
    C["share %"] = (C.self_s / C.self_s.sum() * 100).round(1)
    C["ms per sim second"] = (C.self_s / (sim_minutes * 60) * 1000).round(3)
    C = C.sort_values("self_s", ascending=False)
    C.to_csv(os.path.join(OUT, "tools_orchestration.csv"), index=False)
    charts(U, C, reg)
    print("\nTool calls per simulated minute (top 15):")
    print(U.sort_values("calls per sim min", ascending=False).head(15)[
        ["agent", "tool", "calls per sim min", "mean_us", "p95_us", "failures"]].to_string(index=False))
    print("\nWhere the time goes:")
    print(C[["component", "self_s", "share %", "ms per sim second"]].to_string(index=False))
    undeclared = U[~U.declared & ~U.agent.isin(["orchestration", "masters", "supermaster", "executor",
                                                 "sensor layer", "world events", "system (other)"])]
    print("\nUndeclared tool use at runtime:", "none" if undeclared.empty else undeclared[["agent", "tool"]].values.tolist())
    print(f"\nMeasuring overhead: about {oh:.2f} microseconds per wrapped call, subtracted from tool times. "
          f"Shares remain approximate for very frequent, very cheap calls (sensor reads).")
    print(f"\nSaved results/benchmark/tools_*.csv, tools_usage.png, tools_matrix.png")
    return U, A, C


NAME_TO_MODULE = None


def _declared_for(agent_name):
    global NAME_TO_MODULE
    if NAME_TO_MODULE is None:
        NAME_TO_MODULE = {}
        for cls in _agent_classes():
            path = cls.__module__.replace(".", "/") + ".py"
            if path in registry.AGENT_TOOLS:
                NAME_TO_MODULE[cls.name] = path
    m = NAME_TO_MODULE.get(agent_name)
    return registry.allowed(m) if m else set()


def charts(U, C, reg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"perceive": "#5c9bea", "read bus": "#8fb8f2", "model": "#1f6f6b", "request": "#e6a23c",
              "propose": "#c9b25a", "direct": "#a77cf2", "publish": "#c0504d", "notify": "#ff8fb1", "log": "#9e9e9e"}
    agents_only = U[U.agent.isin(set(_declared_names()))]
    cats = [c for c in colors if c in set(agents_only.category)]
    pivot = agents_only.pivot_table(index="agent", columns="category", values="calls per sim min",
                                    aggfunc="sum").reindex(columns=cats).fillna(0)
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.5), gridspec_kw={"width_ratios": [1.5, 1]})
    axes[0].imshow(np.log10(pivot.values + 1), cmap="YlGnBu", aspect="auto")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if v > 0:
                axes[0].text(j, i, f"{v:,.0f}" if v >= 10 else f"{v:.1f}", ha="center", va="center", fontsize=7.5,
                             color="white" if np.log10(v + 1) > 3 else "#12161e")
    axes[0].set_xticks(range(len(cats)))
    axes[0].set_xticklabels(cats, fontsize=9)
    axes[0].set_yticks(range(len(pivot)))
    axes[0].set_yticklabels(pivot.index, fontsize=9)
    axes[0].set_title("Tool calls per simulated minute, by agent and kind of tool")
    c = C
    axes[1].barh(c.component, c["share %"], color="#2bc4b5")
    for i, v in enumerate(c["share %"]):
        axes[1].text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=8)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("share of computing time (%)")
    axes[1].set_title("Where the time goes (self time)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "tools_usage.png"), dpi=120)

    agents = list(dict.fromkeys(reg[reg.level != "synapse"].agent))
    tools = sorted(set(reg.tool), key=lambda t: (list(registry.CATEGORIES).index(registry.TOOLS[t][0]), t))
    tools = [t for t in tools if not t.startswith("synapse.") and t != "llm"]
    M = np.zeros((len(agents), len(tools)))
    for _, r in reg[reg.level != "synapse"].iterrows():
        M[agents.index(r.agent), tools.index(r.tool)] = 1
    fig, ax = plt.subplots(figsize=(18, 6.5))
    ax.imshow(M, cmap="Greens", aspect="auto", vmin=0, vmax=1.4)
    ax.set_xticks(range(len(tools)))
    ax.set_xticklabels(tools, rotation=70, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(agents)))
    ax.set_yticklabels(agents, fontsize=8.5)
    ax.set_title("Tool permissions: which agent may use which tool (declared in traffix/core/tools.py, verified "
                 "by scripts/check_architecture.py)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "tools_matrix.png"), dpi=120)


def _declared_names():
    _declared_for("x")
    return NAME_TO_MODULE.keys()
