"""BeamNGpy backend, for BeamNG.tech ONLY.

Steam BeamNG.drive ships without lua/ge/extensions/tech/techCore.lua, which
BeamNGpy's -tcom needs, so it cannot connect there. NEVER RUN AGAINST A GAME.

    bridge = connect(home)   # then read_state / send / step, see INTERFACE.md
    python beamng_bridge.py probe|calibrate|roads|export --home DIR ...
"""

import sys
import time

from beamngpy import BeamNGpy, Scenario, Vehicle
from beamngpy.sensors import Electrics

import bridge_core
from bridge_core import STEPS_PER_SECOND, find_rwd_config

# Vehicle-Lua snippet: axle vector and hub position of each wheel, relative to the
# vehicle origin in world axes. UNVERIFIED: written without access to the game.
WHEEL_LUA = """
local out = {}
for _, w in pairs(wheels.wheels) do
  local a, b = obj:getNodePosition(w.node1), obj:getNodePosition(w.node2)
  out[#out + 1] = {name = w.name,
    axle = {b.x - a.x, b.y - a.y, b.z - a.z},
    mid = {(a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2}}
end
return out
"""


class Bridge(bridge_core.BaseBridge):
    def __init__(self, bng, level="smallgrid", model="etk800", config=None):
        super().__init__()
        self.bng, self.vehicle = bng, None
        self.level, self.model, self.config = level, model, config

    def describe(self):
        return f"connected, tech_enabled={self.bng.tech_enabled()}"

    def spawn_car(self):
        """Load the level with one stock RWD car (automatic preferred)."""
        picked = self.config is None
        if picked:
            key = find_rwd_config(self.bng.vehicles.get_available(), self.model)
            if key is None:
                raise RuntimeError(f"No RWD config found for {self.model}; "
                                   f"pass config='vehicles/{self.model}/NAME.pc'")
            self.config = f"vehicles/{self.model}/{key}.pc"
        self.vehicle = Vehicle("ego", model=self.model, part_config=self.config)
        self.vehicle.sensors.attach("electrics", Electrics())
        scenario = Scenario(self.level, "ai_bridge")
        scenario.add_vehicle(self.vehicle, pos=(0.0, 0.0, 0.2))
        scenario.make(self.bng)
        self.bng.scenario.load(scenario)
        self.bng.scenario.start()
        if picked:
            return "PASS", f"{self.config} (RWD according to the game's metadata)"
        return "UNKNOWN", f"{self.config} was given by hand; drivetrain not checked"

    def start_stepping(self):
        try:
            self.bng.settings.set_deterministic(STEPS_PER_SECOND)
            self.bng.control.pause()
            self.bng.control.step(1)
            return True
        except Exception:
            self.bng.control.resume()
            return False

    def advance(self, dt):
        if self.deterministic:
            self.bng.control.step(max(1, round(dt * STEPS_PER_SECOND)))
        else:
            time.sleep(dt)

    def sample(self):
        self.vehicle.sensors.poll("state", "electrics")
        s, e = self.vehicle.sensors["state"], self.vehicle.sensors["electrics"]
        return {"time": s["time"], "pos": s["pos"], "dir": s["dir"], "up": s["up"],
                "vel": s["vel"], "gear": e.get("gear", ""),
                "steering_input": e.get("steering_input"),
                "assists": {k: e.get(k) for k in ("abs", "esc", "tcs")}}

    def apply(self, **inputs):
        self.vehicle.control(**inputs)

    def set_shift_mode(self, mode):
        self.vehicle.set_shift_mode(mode)

    def wheel_data(self):
        reply = self.vehicle.queue_lua_command(WHEEL_LUA, response=True)
        items = reply.values() if isinstance(reply, dict) else reply
        return {w["name"]: w for w in items}

    def cg_world(self):
        return self.vehicle.get_center_of_gravity()

    def mass_properties(self):
        return self.vehicle.get_mass_properties()

    def teleport_to_start(self):
        self.bng.vehicles.teleport(self.vehicle, (0.0, 0.0, 0.2), reset=True)

    def road_network(self):
        return self.bng.scenario.get_road_network(include_edges=True, drivable_only=False)

    def close(self):
        self.bng.disconnect()  # leaves the game running


def _open(home, user=None, port=25252):
    bng = BeamNGpy("localhost", port, home=home, user=user, quit_on_close=False,
                   socket_timeout=300.0)
    bng.open()  # attaches to a game already listening on the port, else launches one
    return bng


def add_arguments(ap):
    ap.add_argument("--home", help="BeamNG.tech install folder (or set BNG_HOME)")
    ap.add_argument("--user", help="BeamNG user folder (no spaces)")
    ap.add_argument("--port", type=int, default=25252)
    ap.add_argument("--level", default="smallgrid")
    ap.add_argument("--model", default="etk800")
    ap.add_argument("--config", help="vehicles/<model>/<name>.pc")


def open_bridge(a):
    return Bridge(_open(a.home, a.user, a.port), a.level, a.model, a.config)


def connect(home, user=None, level="smallgrid", model="etk800", config=None, port=25252):
    """Launch or attach, load `level`, spawn one stock RWD car, return a ready Bridge."""
    bridge = Bridge(_open(home, user, port), level, model, config)
    bridge.spawn_car()
    return bridge_core.prepare(bridge)


if __name__ == "__main__":
    bridge_core.main(backend=sys.modules[__name__])
