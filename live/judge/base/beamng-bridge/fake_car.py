"""A kinematic stand-in car and a backend for it. No game needed."""

import math

import bridge_core
import conventions as cv

UP = (0, 0, 1)


class FakeSensors(dict):
    def __init__(self, car):
        super().__init__(state={}, electrics={})
        self.car = car

    def poll(self, *names):
        c = self.car
        d = (math.cos(c.psi), math.sin(c.psi), 0.0)
        self["state"] = {"time": c.t, "dir": d, "up": UP, "pos": (c.x, c.y, 0.2),
                         "vel": (c.v * d[0], c.v * d[1], 0.0)}
        self["electrics"] = {"gear": "D" if c.gear == 2 else "N",
                             "steering_input": c.steering}


class FakeCar:
    """Kinematic stand-in with BeamNG's assumed signs (steering +1 = right)."""

    def __init__(self):
        self.x = self.y = self.psi = self.v = self.t = 0.0
        self.steering = self.throttle = self.brake = self.pb = 0.0
        self.gear = 0
        self.sensors = FakeSensors(self)

    def control(self, steering=None, throttle=None, brake=None, parkingbrake=None, gear=None):
        for name, val in (("steering", steering), ("throttle", throttle),
                          ("brake", brake), ("pb", parkingbrake), ("gear", gear)):
            if val is not None:
                setattr(self, name, val)

    def set_shift_mode(self, mode):
        pass

    def advance(self, dt):
        a = 4 * self.throttle - 9 * (self.brake + self.pb) - 0.0015 * self.v**2
        self.v = max(0.0, self.v + a * dt)
        self.psi = cv.wrap_angle(self.psi + self.v * math.tan(-0.6 * self.steering) / 2.8 * dt)
        self.x += self.v * math.cos(self.psi) * dt
        self.y += self.v * math.sin(self.psi) * dt
        self.t += dt

    def queue_lua_command(self, chunk, response=False):
        d = -0.6 * self.steering
        out = []
        for name, fx, ly, turn in (("FL", 1.4, 0.8, d), ("FR", 1.4, -0.8, d),
                                   ("RL", -1.4, 0.8, 0), ("RR", -1.4, -0.8, 0)):
            c, s = math.cos(self.psi), math.sin(self.psi)
            out.append({"name": name,
                        "axle": [-math.sin(self.psi + turn), math.cos(self.psi + turn), 0],
                        "mid": [fx * c - ly * s, fx * s + ly * c, 0]})
        return out

    def get_center_of_gravity(self):
        return (self.x + 0.2 * math.cos(self.psi), self.y + 0.2 * math.sin(self.psi), 0.5)

    def get_mass_properties(self):
        return {"total_mass": 1500}


class FakeBridge(bridge_core.BaseBridge):
    """Reference backend: the smallest thing that satisfies INTERFACE.md."""

    def __init__(self, car=None):
        super().__init__()
        self.car = car or FakeCar()
        self.model, self.config = "fake", "fake.pc"
        self.closed = False

    def spawn_car(self):
        return "PASS", self.config

    def start_stepping(self):
        return True

    def advance(self, dt):
        for _ in range(max(1, round(dt / 0.05))):
            self.car.advance(0.05)

    def sample(self):
        self.car.sensors.poll()
        s, e = self.car.sensors["state"], self.car.sensors["electrics"]
        return dict(s, gear=e["gear"], steering_input=e["steering_input"],
                    assists={"abs": 1, "esc": 0, "tcs": 0})

    def apply(self, **inputs):
        self.car.control(**inputs)

    def set_shift_mode(self, mode):
        self.car.set_shift_mode(mode)

    def wheel_data(self):
        return {w["name"]: w for w in self.car.queue_lua_command("", response=True)}

    def cg_world(self):
        return self.car.get_center_of_gravity()

    def mass_properties(self):
        return self.car.get_mass_properties()

    def teleport_to_start(self):
        c = self.car
        c.x = c.y = c.psi = c.v = 0.0

    def road_network(self):
        ring = []
        for i in range(101):
            a = 2 * math.pi * i / 100
            ring.append({k: (r * math.cos(a), r * math.sin(a), 0.0)
                         for k, r in (("left", 46), ("middle", 50), ("right", 54))})
        return {"ring": {"edges": ring}, "half": {"edges": ring[:50]}}

    def close(self):
        self.closed = True
