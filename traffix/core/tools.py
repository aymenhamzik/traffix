"""
Tool registry: every tool an agent can use, which agent may use which tool, and the
orchestration components that coordinate them.

  TOOLS          id -> category and description
  AGENT_TOOLS    agent module -> the tools it is ALLOWED to use (its permissions)
  HELPERS        shared helper modules whose tools count for the agents that import them
  ORCHESTRATION  the components that schedule, arbitrate and execute

Enforcement: scripts/check_architecture.py scans every agent's source code
(traffix/core/tool_scan.py) and fails if an agent uses a tool not declared here.
Measurement: python scripts/benchmark.py tools counts and times every tool call.
"""
from .tool_scan import scan_file

CATEGORIES = {
    "perceive": "reads the simulated sensors",
    "read bus": "reads the shared message bus",
    "model": "calls a trained model",
    "request": "asks its master for something (junction level)",
    "propose": "proposes the next phase to its master",
    "direct": "sends a directive to masters (network level)",
    "publish": "publishes a fact for every agent (and retracts it)",
    "notify": "writes notifications for the persona pages",
    "log": "records a decision with a reason code",
    "external": "calls a service outside the program",
}

TOOLS = {
    # perception (traffix/simulation/sensors.py)
    "sensor.lanes": ("perceive", "lane detectors: queue, halting and moving vehicles, speed, occupancy, ids, freshness"),
    "sensor.vehicles": ("perceive", "priority vehicles approaching each junction: distance, speed, lane queue, route ahead"),
    "sensor.pedestrians": ("perceive", "people waiting at each crossing and people still on it"),
    "sensor.weather": ("perceive", "rain intensity and flooded roads (weather feed)"),
    "sensor.road_graph": ("perceive", "road network: lengths, connections, which junction each road leads to"),
    "sensor.travel_times": ("perceive", "current travel time of every road"),
    "sensor.route_plans": ("perceive", "planned routes of vehicles on a road (connected-vehicle data)"),
    "sensor.clock": ("perceive", "simulation time"),
    # message bus reads (traffix/core/messages.py)
    "bus.inbox": ("read bus", "unexpired messages addressed to this junction"),
    "bus.status": ("read bus", "each master's status: green, queues, mode, roads it feeds"),
    "bus.facts": ("read bus", "published facts: incidents, congestion, floods, stale data, late buses, ambulance routes"),
    "bus.forecast": ("read bus", "the current demand forecast"),
    # models (models/*.joblib, loaded by agents/base.py)
    "model:incident": ("model", "XGBoost classifier: is this lane blocked?"),
    "model:sensor_health": ("model", "decision tree: is this detector frozen?"),
    "model:pedestrian": ("model", "XGBoost classifier: will this group wait over 60 s?"),
    "model:ambulance_eta": ("model", "XGBoost regressor: seconds until the emergency vehicle crosses"),
    "model:bus_eta": ("model", "XGBoost regressor: seconds until the bus crosses"),
    "model:bus_lateness": ("model", "XGBoost regressor: gap to the previous bus at the junction"),
    "model:edge_travel_time": ("model", "XGBoost regressor: road travel time one minute later"),
    "model:arrivals": ("model", "XGBoost regressor: vehicles entering an approach in the next 30 s"),
    "model:rain_speed": ("model", "linear regression: how much rain slows traffic"),
    "model:demand_forecast": ("model", "two XGBoost regressors: traffic level and inbound share 30 min ahead"),
    "model:notification": ("model", "decision tree: is this event relevant to this persona?"),
    "model:rl_q": ("model", "XGBoost value function (Fitted Q-Iteration): keep or switch?"),
    # actions
    "send:EMERGENCY": ("request", "green for an approaching emergency vehicle, with predicted arrival"),
    "send:TRANSIT": ("request", "priority for a late bus"),
    "send:PED_SERVICE": ("request", "a walk signal after a long wait"),
    "send:CLEARANCE_HOLD": ("request", "hold the next green while someone is still crossing"),
    "send:PROPOSAL": ("propose", "the next phase (max-pressure, predictive or RL)"),
    "send:EMERGENCY_PREPARE": ("direct", "prepare: an emergency vehicle arrives in N seconds"),
    "send:CORRIDOR_BIAS": ("direct", "a platoon is coming from the neighbouring junction"),
    "send:WEATHER_TIMING": ("direct", "rain: lengthen yellow and clearance"),
    "publish:INCIDENT": ("publish", "suspected blocked lane (pattern and confidence, never a cause)"),
    "publish:CONGESTION": ("publish", "heavy traffic on a road"),
    "publish:FLOOD": ("publish", "flooded road"),
    "publish:WEATHER": ("publish", "rain report"),
    "publish:DATA_STALE": ("publish", "a detector stopped updating"),
    "publish:TRANSIT_STATUS": ("publish", "every bus: line, gap, next junction"),
    "publish:TRANSIT_LATE": ("publish", "a bus is late"),
    "publish:AMBULANCE_ROUTE": ("publish", "an emergency vehicle's route and arrival times"),
    "publish:ROUTE_B": ("publish", "detour advice (never applied)"),
    "publish:FORECAST": ("publish", "the demand forecast"),
    "notify": ("notify", "alerts for the seven persona pages (3 languages)"),
    "log": ("log", "decision log entry with a reason code"),
    "log.read": ("read bus", "reads the decision log"),
    # Synapse (read-only language layer)
    "llm": ("external", "language model API (Groq or Anthropic), optional"),
    "synapse.search_log": ("read bus", "Synapse tool: search the decision log"),
    "synapse.topic_summary": ("read bus", "Synapse tool: rule and run summary for a topic"),
    "synapse.list_vehicles": ("read bus", "Synapse tool: vehicles present in the log"),
    "synapse.live_state": ("read bus", "Synapse tool: current simulation state (read-only snapshot)"),
    "synapse.results": ("read bus", "Synapse tool: experiment results"),
}

# agent module -> (agent, level, allowed tools). Declared here, verified against the code.
AGENT_TOOLS = {
    "traffix/agents/junction/traffic_light.py": ("Traffic light (max-pressure)", "junction",
        {"sensor.lanes", "sensor.pedestrians", "sensor.clock", "bus.inbox", "bus.status", "send:PROPOSAL"}),
    "traffix/agents/junction/predictive_light.py": ("Traffic light (predictive / MPC)", "junction",
        {"sensor.lanes", "sensor.pedestrians", "sensor.road_graph", "sensor.weather", "bus.status", "bus.forecast",
         "model:arrivals", "send:PROPOSAL"}),
    "traffix/agents/junction/rl_light.py": ("Traffic light (reinforcement learning)", "junction",
        {"sensor.lanes", "sensor.pedestrians", "sensor.road_graph", "sensor.weather", "bus.status", "bus.forecast",
         "model:rl_q", "send:PROPOSAL"}),
    "traffix/agents/junction/pedestrian.py": ("Pedestrian", "junction",
        {"sensor.lanes", "sensor.pedestrians", "model:pedestrian", "send:PED_SERVICE", "send:CLEARANCE_HOLD", "log"}),
    "traffix/agents/junction/transit_priority.py": ("Transit priority", "junction",
        {"sensor.vehicles", "bus.facts", "model:bus_eta", "send:TRANSIT", "log"}),
    "traffix/agents/junction/emergency_priority.py": ("Emergency priority", "junction",
        {"sensor.vehicles", "model:ambulance_eta", "send:EMERGENCY", "log"}),
    "traffix/agents/junction/sensor_health.py": ("Sensor health", "junction",
        {"sensor.lanes", "bus.facts", "model:sensor_health", "publish:DATA_STALE", "log"}),
    "traffix/agents/network/demand_forecast.py": ("Demand forecast", "network",
        {"bus.forecast", "model:demand_forecast", "publish:FORECAST", "log"}),
    "traffix/agents/network/incident_detection.py": ("Incident detection", "network",
        {"sensor.lanes", "sensor.road_graph", "model:incident", "publish:INCIDENT", "publish:CONGESTION", "log"}),
    "traffix/agents/network/rerouting.py": ("Rerouting", "network",
        {"sensor.lanes", "sensor.road_graph", "sensor.route_plans", "sensor.travel_times", "sensor.weather",
         "bus.facts", "model:edge_travel_time", "publish:ROUTE_B", "log"}),
    "traffix/agents/network/emergency_route.py": ("Emergency route", "network",
        {"sensor.vehicles", "bus.facts", "model:ambulance_eta", "publish:AMBULANCE_ROUTE", "send:EMERGENCY_PREPARE", "log"}),
    "traffix/agents/network/corridor.py": ("Corridor", "network",
        {"sensor.lanes", "sensor.road_graph", "bus.status", "bus.forecast", "send:CORRIDOR_BIAS", "log"}),
    "traffix/agents/network/transit_monitor.py": ("Transit monitor", "network",
        {"sensor.vehicles", "model:bus_lateness", "publish:TRANSIT_STATUS", "publish:TRANSIT_LATE"}),
    "traffix/agents/network/weather.py": ("Weather", "network",
        {"sensor.weather", "model:rain_speed", "publish:WEATHER", "publish:FLOOD", "send:WEATHER_TIMING", "log"}),
    "traffix/agents/network/notification.py": ("Notification", "network",
        {"sensor.road_graph", "bus.facts", "bus.forecast", "log.read", "model:notification", "notify"}),
}

# Subclasses also use their parent's tools (inherited behaviour, e.g. falling back to max-pressure)
INHERITS = {"traffix/agents/junction/predictive_light.py": "traffix/agents/junction/traffic_light.py",
            "traffix/agents/junction/rl_light.py": "traffix/agents/junction/traffic_light.py"}

# Shared helpers: their tools count for the agents that use them
HELPERS = {"traffix/agents/junction/observation.py": {
    "used by": ["traffix/agents/junction/predictive_light.py", "traffix/agents/junction/rl_light.py"],
    "tools": {"sensor.lanes", "sensor.pedestrians", "sensor.road_graph", "sensor.weather", "bus.status", "bus.forecast"}}}

# Synapse is not scanned (it is not an Agent); its isolation is enforced by import rules instead
SYNAPSE = {
    "Explainer (traffix/agents/network/explainer.py)": {"log.read", "synapse.search_log", "synapse.topic_summary",
                                                        "synapse.list_vehicles", "synapse.live_state", "synapse.results", "llm"},
    "Alert writer (traffix/synapse/alert_writer.py)": {"bus.facts", "llm"},
    "Operator copilot (traffix/synapse/copilot.py)": {"log.read", "synapse.live_state", "llm", "log"},
}

ORCHESTRATION = [
    ("Message bus", "traffix/core/messages.py", "carries requests, proposals, directives, status and facts; messages expire"),
    ("Master (x7)", "traffix/orchestration/master.py", "collects its agents' messages every second; resolves them in the priority order"),
    ("Safety rules", "traffix/orchestration/safety_rules.py", "clearance, exit check, minimum green, stale-data fallback; never learned"),
    ("Executor", "traffix/simulation/executor.py", "the only code that changes a light: clearance, yellow, then green"),
    ("Supermaster", "traffix/orchestration/supermaster.py", "runs the network agents: every 5 s, incident/transit/emergency route every 1 s"),
    ("System", "traffix/orchestration/system.py", "builds the hierarchy and steps it once per simulated second"),
    ("Sensor layer", "traffix/simulation/sensors.py", "the only path from SUMO to the agents (read-only)"),
    ("World", "traffix/simulation/world.py", "scenario events (incidents, floods, faults), hidden from agents"),
    ("Decision log", "traffix/core/decision_log.py", "every decision with a reason code"),
    ("Runner / batch", "traffix/evaluation/runner.py, batch.py", "runs simulations, in parallel, with resume"),
    ("API + live run", "traffix/api/server.py, live.py", "FastAPI REST API and the live simulation thread for the frontend"),
]


def allowed(module):
    """Tools an agent may use: its own declaration plus its parent class's."""
    own = set(AGENT_TOOLS[module][2]) if module in AGENT_TOOLS else set()
    return own | (allowed(INHERITS[module]) if module in INHERITS else set())


def check(root="."):
    """Compare the tools each agent's code uses with the tools declared for it.
    Returns (violations, unused): used-but-undeclared (errors) and declared-but-unused (warnings)."""
    import os
    violations, unused = [], []
    helper_tools = {m: set() for m in AGENT_TOOLS}
    for helper, h in HELPERS.items():
        used = scan_file(os.path.join(root, helper))
        extra = used - h["tools"]
        if extra:
            violations.append((helper, sorted(extra)))
        for m in h["used by"]:
            helper_tools[m] |= used
    for module, (_, _, declared) in AGENT_TOOLS.items():
        used = scan_file(os.path.join(root, module)) | helper_tools[module]
        if used - declared:
            violations.append((module, sorted(used - declared)))
        if declared - used:
            unused.append((module, sorted(declared - used)))
    return violations, unused


def registry_table():
    """One row per (agent, tool), for reports."""
    rows = []
    for module, (agent, level, tools) in AGENT_TOOLS.items():
        inherited = allowed(module) - set(tools)
        for t in sorted(allowed(module), key=lambda x: (list(CATEGORIES).index(TOOLS[x][0]), x)):
            rows.append({"agent": agent, "level": level, "tool": t, "category": TOOLS[t][0],
                         "description": TOOLS[t][1], "module": module,
                         "enforced": "inherited from parent" if t in inherited else "code scan"})
    for agent, tools in SYNAPSE.items():
        for t in sorted(tools):
            rows.append({"agent": agent.split(" (")[0], "level": "synapse", "tool": t, "category": TOOLS[t][0],
                         "description": TOOLS[t][1], "module": agent.split("(")[1].rstrip(")"), "enforced": "import rules"})
    return rows
