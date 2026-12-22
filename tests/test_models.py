"""Tests for the learned parts and the bugs they once hid:  python -m pytest tests"""
import os
import re
import sys
from datetime import datetime
from types import SimpleNamespace

import joblib
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from traffix.agents import base  # noqa: E402
from traffix.agents.junction.pedestrian import PedestrianAgent  # noqa: E402
from traffix.agents.network.incident_detection import IncidentDetectionAgent  # noqa: E402
from traffix.core import config  # noqa: E402
from traffix.core.decision_log import DecisionLog  # noqa: E402
from traffix.core.messages import Message, MessageBus  # noqa: E402
from traffix.training import dataset  # noqa: E402
from traffix.training.algorithms import algorithm_for, base_model, positive_weight  # noqa: E402
from traffix.training.train_models import TASKS  # noqa: E402

CLASS = {"xgboost": ("XGBClassifier", "XGBRegressor"), "linear": ("Pipeline",),
         "decision_tree": ("DecisionTreeClassifier", "DecisionTreeRegressor")}


def _saved(name):
    p = config.path("models", f"{name}.joblib")
    if not os.path.exists(p):
        pytest.skip(f"{name} is not trained yet")
    return joblib.load(p)


# ------------------------------------------------------------------ algorithms
def test_xgboost_everywhere_except_where_overkill():
    simple = {t for t in [*TASKS, "demand_forecast", "rl_q"] if algorithm_for(t) != "xgboost"}
    assert simple == {"rain_speed", "sensor_health"}


@pytest.mark.parametrize("name", [*TASKS, "rl_q"])
def test_saved_model_matches_config(name):
    assert type(_saved(name)).__name__ in CLASS[algorithm_for(name)]


def test_forecast_models_are_xgboost():
    assert {type(m).__name__ for m in _saved("demand_forecast").values()} == {"XGBRegressor"}


@pytest.mark.parametrize("name", [t for t in [*TASKS, "rl_q"] if algorithm_for(t) == "xgboost"])
def test_fast_predictor_gives_the_same_answers(name):
    model = _saved(name)
    X = np.random.default_rng(0).uniform(0, 60, (300, model.n_features_in_))
    slow = model.predict(X)
    slow_p = model.predict_proba(X) if hasattr(model, "predict_proba") else None
    fast = base.FastXGB(model)
    np.testing.assert_allclose(fast.predict(X), slow, rtol=1e-5, atol=1e-5)
    if slow_p is not None:
        np.testing.assert_allclose(fast.predict_proba(X), slow_p, rtol=1e-5, atol=1e-5)


def test_rare_class_weight():
    y = np.array([1] * 10 + [0] * 90)
    assert positive_weight(y, "incident") == 1.0
    assert positive_weight(y, "pedestrian") == pytest.approx(3.0)
    assert base_model("xgboost", "clf").get_params()["max_depth"]


# ------------------------------------------------------------------ evaluation without leakage
def test_folds_never_share_a_scenario():
    rng = np.random.default_rng(0)
    groups = np.repeat([f"s{i}" for i in range(8)], 50)
    X, y = rng.normal(size=(400, 3)), (rng.random(400) < 0.1).astype(int)
    for kind in ("clf", "reg"):
        splits = dataset.folds(X, y, groups, kind)
        assert splits
        for tr, te in splits:
            assert not set(groups[tr]) & set(groups[te])


def test_training_never_uses_the_test_scenarios_incident():
    from traffix.training.datagen import TRAINING_SCENARIOS
    ev = [s.get("events", {}) for s in TRAINING_SCENARIOS.values()]
    test = config.scenarios()["incident"]["events"]
    assert test["incident"]["edge"] not in {e["incident"]["edge"] for e in ev if "incident" in e}
    assert test["sensor_fault"]["tls"] not in {e["sensor_fault"]["tls"] for e in ev if "sensor_fault" in e}
    assert all(s["start"].startswith("2025") for s in TRAINING_SCENARIOS.values())


# ------------------------------------------------------------------ agents
class _Model:
    """Always gives the same probability."""

    def __init__(self, p):
        self.p = p

    def predict_proba(self, X):
        return np.tile([1 - self.p, self.p], (len(X), 1))


def _ctx(sensors, models=None):
    return SimpleNamespace(models=models or {}, sensors=sensors, bus=MessageBus(), log=DecisionLog(),
                           use_models=False, start=datetime(2026, 1, 1), clock=lambda now: datetime(2026, 1, 1))


def _pedestrian(p, wait):
    m = SimpleNamespace(crossings={"c": {}}, incoming_lanes=[])
    ctx = _ctx(SimpleNamespace(waiting_at={"c": (3, wait)}, on_crossing={}), {"B1": m})
    agent = PedestrianAgent(ctx, "B1", SimpleNamespace(signal_status=lambda: {"time_in_green": 20}))
    agent.model = _Model(p)
    agent.step(100)
    return bool(ctx.bus.inbox("B1", 100, "PED_SERVICE"))


def test_pedestrian_model_can_ask_early_but_never_removes_the_maximum_wait():
    limit = config.agents()["pedestrian"]["max_wait"]
    assert _pedestrian(0.9, 15)                 # the model asks early
    assert not _pedestrian(0.1, 15)
    assert _pedestrian(0.0, limit + 1)          # the model says no, the maximum wait still applies


def test_incident_alarm_clears_soon_after_a_long_blockage():
    r = SimpleNamespace(isolated_stops=1, halting=1, vehicles=1, speed=0.0, occupancy=0.1, age=lambda now: 0)
    s = SimpleNamespace(lanes=["A_B_0"], readings={"A_B_0": r}, lane=lambda l: r, edge_to_node={}, weather={})
    agent = IncidentDetectionAgent(_ctx(s))
    for t in range(900):
        agent.step(t)
    assert agent.bus.published("INCIDENT")
    r.isolated_stops = r.halting = 0
    for t in range(900, 900 + 2 * config.agents()["incident"]["persist"] + 65):
        agent.step(t)
    assert not agent.bus.published("INCIDENT")


# ------------------------------------------------------------------ infrastructure
def test_publications_expire():
    bus = MessageBus()
    bus.publish(Message("a", "ROUTE_B", "driver", 0, 10, "edge"))
    bus.prune(10)
    assert bus.published("ROUTE_B")
    bus.prune(11)
    assert not bus.published("ROUTE_B")


def test_rain_slows_every_vehicle_type():
    from traffix.demand.generator import VTYPES
    from traffix.simulation.world import VEHICLE_TYPES
    vehicles = {i for i, c in re.findall(r'<vType id="(\w+)" vClass="(\w+)"', VTYPES) if c != "pedestrian"}
    assert vehicles == set(VEHICLE_TYPES)


def test_live_stop_waits_for_the_simulation_to_close():
    import threading
    import time
    from traffix.api.live import LiveRun
    run = LiveRun.__new__(LiveRun)
    run.running, closed = True, []

    def loop():
        while run.running:
            time.sleep(0.01)
        time.sleep(0.1)
        closed.append(True)
    run.thread = threading.Thread(target=loop)
    run.thread.start()
    assert run.stop() and closed


def test_fast_sumo_backend_survives_pandas():
    """The live server imports pandas early: libsumo must still be the one that loads."""
    import subprocess
    pytest.importorskip("libsumo")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = "from traffix.api import server; from traffix.simulation.backend import traci; print(traci.__name__)"
    out = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
    assert out.stdout.split()[-1:] == ["libsumo"], out.stderr[-500:]


# ------------------------------------------------------------------ master: pedestrian service
def test_pedestrian_requests_cannot_flip_the_light_back_and_forth():
    """People blocked by cars on the crossing keep asking: B4 once flipped at minimum green for 8 minutes."""
    from traffix.orchestration.master import Master
    bus, switches = MessageBus(), []
    m = object.__new__(Master)
    m.tls, m.bus, m.min_green, m.ped_gap, m.ped_switch = "J", bus, 5, 30, float("-inf")
    m.m = SimpleNamespace(green_phases=["A", "B"], crossing_green=lambda phase, c: phase == c)
    m.light_agent = SimpleNamespace(pressure=lambda phase: 0)
    m._once = lambda *a, **k: None
    m._switch = lambda now, target: switches.append((now, target)) or True
    for c, wait in (("A", 50), ("B", 90)):
        bus.post(Message("pedestrian@J", "PED_SERVICE", "J", 0, 1e9, c, details={"wait": wait}))
    st = {"green": "none", "time_in_green": 10}
    for now in range(100, 140):
        if m._pedestrians(now, st):
            st = {"green": switches[-1][1], "time_in_green": 10}
    assert switches == [(100, "B"), (130, "A")]          # longest wait first, then at least 30 s apart


# ------------------------------------------------------------------ junction clear before green
def _junction(inside):
    """An executor for one junction that switches from road A (green "Gr") to road B ("rG"), with `inside`
    = [(vehicle, from road, to road, seconds stopped)] still in the junction. Returns the states it writes."""
    from traffix.orchestration.safety_rules import SafetyRules
    from traffix.simulation.executor import Executor
    from traffix.simulation.network_model import Link, TLSModel
    m = TLSModel("J", "J", [Link(0, "A_0", "Aout_0", "A", "Aout", False), Link(1, "B_0", "Bout_0", "B", "Bout", False)],
                 ["Gr", "rG"])
    log = DecisionLog()
    ex = Executor({"J": m}, SafetyRules({"J": m}, SimpleNamespace(inside=lambda tls: inside), MessageBus(), log), log)
    states = []
    ex._write = lambda tls, state: states.append(state)
    ex.start(0)
    assert ex.request("J", "rG", 10)
    return ex, states, log


def test_green_waits_for_vehicles_stuck_inside_the_junction():
    inside = [("car", "A", "Aout", 20)]
    ex, states, log = _junction(inside)
    for t in range(10, 17):
        ex.step(t)
    assert states[-1] == "rr" and "rG" not in states       # yellow is over, the junction is not empty
    inside.clear()
    ex.step(17)
    assert states[-1] == "rG" and not log.entries


def test_junction_hold_has_a_limit_and_is_logged():
    ex, states, log = _junction([("car", "A", "Aout", 20)])
    cap = config.agents()["safety"]["max_junction_hold"]
    for t in range(10, 14 + int(cap)):
        ex.step(t)
    assert states[-1] == "rG" and log.count("JUNCTION_HOLD_CAP_REACHED") == 1


@pytest.mark.parametrize("vehicle", [("moving", "A", "Aout", 0), ("has_green_next", "B", "Bout", 20)])
def test_junction_hold_ignores_vehicles_that_can_leave(vehicle):
    ex, states, _ = _junction([vehicle])
    for t in range(10, 14):
        ex.step(t)
    assert states[-1] == "rG" and "rr" not in states


def test_network_model_knows_the_lanes_inside_each_junction():
    from traffix.simulation.network_model import load_models
    for tls, m in load_models(config.network_files()[0]).items():
        assert m.inside_lanes and all(l.startswith(f":{tls}_") and "_c" not in l and "_w" not in l for l in m.inside_lanes)


def test_gridlock_labels_are_capped(tmp_path, monkeypatch):
    """A bus stuck for 40 minutes must not dominate training; ordinary rows stay as they are."""
    from traffix.training import dataset
    (tmp_path / "bus_eta.csv").write_text("run,distance,speed,lane_halting,seconds_to_pass\n"
                                          "a_seed1,50,5,0,12\na_seed1,50,0,9,2455\n")
    monkeypatch.setattr(dataset, "DATA", str(tmp_path))
    assert list(dataset.load("bus_eta")[1]) == [12, dataset.LABEL_CAP["bus_eta"]]
