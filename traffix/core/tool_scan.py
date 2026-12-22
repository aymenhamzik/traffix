"""
Reads an agent's source code (without running it) and lists the tools it uses:
  self.sensors.<x>            -> perception tools (sensor.*)
  self.bus.<x>                -> message-bus reads (bus.*)
  self.send("KIND", ...)      -> requests, proposals and directives to masters (send:KIND)
  self.bus.publish(Message(..., "KIND", ...)) / unpublish("KIND", ...) -> facts for everyone (publish:KIND)
  self.bus.forecast = ...     -> publish:FORECAST
  self.bus.notifications.append(...) -> notify
  self.log.log(...)           -> log          self.log.entries -> log.read
  ctx.sensors / ctx.bus (shared helpers such as observation.py) count like self.sensors / self.bus
  model_file = "x.joblib" / self._load("x.joblib") -> model:x
Simple aliases (s = self.sensors) are followed. Used by scripts/check_architecture.py
to verify each agent only uses the tools declared for it in traffix/core/tools.py.
"""
import ast

SENSOR_ATTR = {"lane": "sensor.lanes", "readings": "sensor.lanes", "lanes": "sensor.lanes",
               "approaching": "sensor.vehicles", "waiting_at": "sensor.pedestrians", "on_crossing": "sensor.pedestrians",
               "weather": "sensor.weather", "graph": "sensor.road_graph", "edge_length": "sensor.road_graph",
               "edge_to_node": "sensor.road_graph", "edge_from_node": "sensor.road_graph",
               "edge_travel_times": "sensor.travel_times", "vehicles_planning": "sensor.route_plans", "now": "sensor.clock"}
BUS_ATTR = {"inbox": "bus.inbox", "status": "bus.status", "published": "bus.facts", "publications": "bus.facts",
            "is_published": "bus.facts", "forecast": "bus.forecast", "notifications": "bus.notifications"}


def _is_self_attr(node, name):
    """self.<name>, or ctx.<name> / self.ctx.<name> (shared helpers receive the agent's context)."""
    if not (isinstance(node, ast.Attribute) and node.attr == name):
        return False
    v = node.value
    return (isinstance(v, ast.Name) and v.id in ("self", "ctx")) or _is_self_attr(v, "ctx")


def _const(node):
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def scan_source(src):
    tree = ast.parse(src)
    used, aliases = set(), {}
    for node in ast.walk(tree):                      # aliases: s = self.sensors, bus = ctx.bus, a, b = x, y
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1):
            continue
        t, v = node.targets[0], node.value
        pairs = list(zip(t.elts, v.elts)) if isinstance(t, ast.Tuple) and isinstance(v, ast.Tuple) else [(t, v)]
        for name, value in pairs:
            if isinstance(name, ast.Name):
                for target in ("sensors", "bus"):
                    if _is_self_attr(value, target):
                        aliases[name.id] = target

    def owner(value):
        for name in ("sensors", "bus", "log"):
            if _is_self_attr(value, name):
                return name
        if isinstance(value, ast.Name) and value.id in aliases:
            return aliases[value.id]
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            o = owner(node.value)
            if o == "sensors" and node.attr in SENSOR_ATTR:
                used.add(SENSOR_ATTR[node.attr])
            elif o == "bus" and node.attr in BUS_ATTR:
                if node.attr == "forecast" and isinstance(node.ctx, ast.Store):
                    used.add("publish:FORECAST")
                else:
                    used.add(BUS_ATTR[node.attr])
            elif o == "log" and node.attr == "log":
                used.add("log")
            elif o == "log" and node.attr == "entries":
                used.add("log.read")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            f = node.func
            if _is_self_attr(f, "send") and node.args and _const(node.args[0]):
                used.add(f"send:{_const(node.args[0])}")
            if owner(f.value) == "bus" and f.attr == "publish" and node.args and isinstance(node.args[0], ast.Call):
                inner = node.args[0]
                if len(inner.args) > 1 and _const(inner.args[1]):
                    used.add(f"publish:{_const(inner.args[1])}")
            if owner(f.value) == "bus" and f.attr == "unpublish" and node.args and _const(node.args[0]):
                used.add(f"publish:{_const(node.args[0])}")
            if f.attr == "append" and isinstance(f.value, ast.Attribute) and f.value.attr == "notifications" \
                    and owner(f.value.value) == "bus":
                used.add("notify")
            if _is_self_attr(f, "_load") and node.args and _const(node.args[0]):
                used.add("model:" + _const(node.args[0]).replace(".joblib", ""))
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id == "model_file" and _const(node.value):
            used.add("model:" + _const(node.value).replace(".joblib", ""))
    used.discard("bus.notifications") if "notify" in used else None
    return used


def scan_file(path):
    return scan_source(open(path, encoding="utf-8").read())
