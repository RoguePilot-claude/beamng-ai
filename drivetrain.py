"""Engine, torque converter and automatic gearbox for VehicleBatch, vectorised over cars.

General code: every number about a particular car comes from its settings (the "drivetrain"
section of a car file, see REQUIRED below). All cars in a batch share one set of tables;
each car can have its own torque, turbo lag and shift points through "spread".

  engine      torque from rpm and throttle, with engine braking, idle control and a rev limit
  turbo       a rotor that exhaust flow spins up; boost follows its speed
  converter   pump torque = capacity(speed ratio) * engine speed^2, multiplied at low ratios,
              plus a lock-up clutch that acts like a spring with a torque limit
  gearbox     shift points that move up with the driver's demand, and a gradual ratio change

force() moves it on by h seconds and returns the drive force at the wheels (N).
"""
import numpy as np

RPM = 30 / np.pi  # rad/s -> rpm

# section: {name: length} (0 = one number, None = a list whose length must match its partner)
REQUIRED = {
    "engine": {"rpm": None, "torque": None, "torque_no_boost": None,  # full throttle, before friction (Nm)
               "drag": None,                 # friction at each rpm (Nm)
               "closed_throttle_drag": 0,    # extra engine braking with the throttle shut (Nm)
               "throttle": None, "load": None,  # load[i][j]: share of full torque at rpm[i], throttle[j]
               "inertia": 0,                 # everything that turns with the engine (kg m^2)
               "idle_rpm": 0, "idle_gain": 0, "idle_load_max": 0,  # load per rad/s below idle, and its limit
               "max_rpm": 0, "throttle_rate": 2},  # how fast the throttle opens and closes (1/s)
    "turbo": {"rotor": None, "boost": None,  # boost 0..1 (between the two torque curves) at rotor speed 0..1
              "flow_rpm": None, "spin_up": None,  # rotor acceleration at full load (1/s) at each engine rpm
              "flow_min": 0, "flow_rate": 0,  # share of that flow at zero load; how fast flow follows load (1/s)
              "friction": 0, "back_pressure": 0},  # rotor losses: constant, and at full speed (1/s)
    "converter": {"speed_ratio": None, "capacity": None, "torque_ratio": None,  # capacity in Nm/(rad/s)^2
                  "lock_torque": 0, "lock_stiffness": 0,  # Nm, Nm/rad
                  "lock_rpm": 2,             # gearbox input rpm where lock-up starts and is complete
                  "lock_throttle": None, "lock_share": None,  # how much of it is used at each throttle
                  "lock_shifting": 0, "lock_brake": 0,  # share during a shift; brake pedal that opens it
                  "lock_rate": 2},           # how fast it closes and opens (1/s)
    "gearbox": {"ratios": None, "final_drive": 0, "wheel_radius": 0,
                "efficiency": 0, "input_drag": 2, "output_drag": 2,  # Nm, Nm per rad/s
                "wheel_inertia": 0,          # all wheels and shafts, at the wheels (kg m^2)
                "up_rpm": None, "up_rpm_max": None, "down_rpm": None, "down_rpm_max": None,  # per gear, demand 0 and 1
                "shift_time": 2,             # s, relaxed and at full demand
                "shift_efficiency": 0, "shift_throttle": 0,  # torque kept while shifting; throttle limit in upshifts
                "shift_pause": 0, "min_rpm": 0},  # s between shifts; never shift up to below this
    "demand": {"gain": 0, "low": 0,          # target = gain * throttle; below `low` it moves no shift point
               "rise": 0, "fall": 0,         # 1/s
               "tip_in": 0, "tip_in_step": 0,  # jump for a full press; throttle step that counts as one
               "hold_time": 0, "hold_brake": 0,  # s it is kept after lifting off; brake pedal that keeps it
               "steady_rate": 0, "steady_band": 0},  # shifts wait until the pedal has settled
}
SPREAD = ("torque", "turbo_lag", "shift_rpm")
RISING = {"engine": ("rpm", "throttle"), "turbo": ("rotor", "flow_rpm"),
          "converter": ("speed_ratio", "lock_throttle"), "gearbox": ()}
SAME_LENGTH = {"engine": [("rpm", "torque", "torque_no_boost", "drag", "load")],
               "turbo": [("rotor", "boost"), ("flow_rpm", "spin_up")],
               "converter": [("speed_ratio", "capacity", "torque_ratio"), ("lock_throttle", "lock_share")],
               "gearbox": [("ratios", "up_rpm", "up_rpm_max", "down_rpm", "down_rpm_max")]}
POSITIVE = {"engine": ("inertia", "idle_rpm", "max_rpm", "throttle_rate"), "turbo": ("flow_rate",),
            "converter": ("lock_rate",), "demand": ("tip_in_step", "steady_rate", "steady_band"),
            "gearbox": ("ratios", "final_drive", "wheel_radius", "efficiency", "shift_time")}


def problems(cfg):
    """Everything wrong with a settings table, as readable lines (empty = fine)."""
    if not isinstance(cfg, dict):
        return ["drivetrain: not a table"]
    bad = [f"drivetrain: unknown section {k}" for k in cfg if k not in REQUIRED and k not in ("spread", "source")]
    for sec, items in REQUIRED.items():
        got = cfg.get(sec)
        if not isinstance(got, dict):
            bad.append(f"drivetrain.{sec} is missing")
            continue
        bad += [f"drivetrain.{sec}: unknown value {k}" for k in got if k not in items]
        ok = {}
        for k, size in items.items():
            try:
                a = np.array(got[k], dtype=float) if not isinstance(got[k], (bool, str)) else None
            except KeyError:
                bad.append(f"drivetrain.{sec}.{k} is missing")
                continue
            except (TypeError, ValueError):
                a = None
            shape_ok = a is not None and a.ndim == (2 if k == "load" else 0 if size == 0 else 1)
            if not shape_ok or not np.isfinite(a).all() or (size and a.size != size):
                bad.append(f"drivetrain.{sec}.{k}: expected " + (
                    "a finite number" if size == 0 else f"{size} finite numbers" if size else "a list of finite numbers"))
                continue
            ok[k] = a
        for group in SAME_LENGTH.get(sec, ()):
            if all(k in ok for k in group) and len({len(ok[k]) for k in group}) != 1:
                bad.append(f"drivetrain.{sec}: {', '.join(group)} need the same length")
        for k in RISING.get(sec, ()):
            if k in ok and (len(ok[k]) < 2 or (np.diff(ok[k]) <= 0).any()):
                bad.append(f"drivetrain.{sec}.{k}: values must rise")
        for k in POSITIVE.get(sec, ()):
            if k in ok and (ok[k] <= 0).any():
                bad.append(f"drivetrain.{sec}.{k}: must be above 0")
        if sec == "engine" and {"load", "throttle"} <= ok.keys() and ok["load"].shape[1] != len(ok["throttle"]):
            bad.append("drivetrain.engine.load: one column per throttle value is needed")
        if sec == "gearbox" and "ratios" in ok and (np.diff(ok["ratios"]) >= 0).any():
            bad.append("drivetrain.gearbox.ratios: must fall from first gear up")
    spread = cfg.get("spread", {})
    if not isinstance(spread, dict) or any(k not in SPREAD for k in spread) or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v < 0.9 for v in spread.values()):
        bad.append(f"drivetrain.spread: only {', '.join(SPREAD)}, each from 0 to 0.9")
    return bad


def _clip(x, lo, hi):
    return np.minimum(np.maximum(x, lo), hi)  # several times faster than np.clip on small arrays


class _Table:
    """Straight-line lookup, resampled to an even grid so that one index gives value and slope."""

    def __init__(self, x, *ys, points=257, lo=None, hi=None):
        x = np.asarray(x, float)
        self.lo, hi = x[0] if lo is None else lo, x[-1] if hi is None else hi
        grid = np.linspace(self.lo, hi, points)
        self.per = (points - 1) / (hi - self.lo)
        self.last = points - 2
        y = np.stack([np.interp(grid, x, np.asarray(y, float)) for y in ys], 1)
        self.k = len(ys)
        self.rows = np.hstack([y[:-1], np.diff(y, axis=0)])  # one row per interval: values, then rises

    def at(self, x):
        """-> [value of each table], [slope of each table]"""
        u = (x - self.lo) * self.per
        i = _clip(u, 0, self.last).astype(np.intp)
        f = _clip(u - i, 0.0, 1.0)
        row = self.rows.take(i, axis=0).T
        return row[:self.k] + row[self.k:] * f, row[self.k:]


class Drivetrain:
    STATE = ("engine", "throttle", "flow", "rotor", "lock", "lock_nm", "ratio", "demand", "calm", "since_gas", "pause")
    STEP = 0.025  # s, longest time one force() call should cover (0.01 is no more accurate)
    DECIDE = 0.05  # s between looks at the shift rules (0.01 is no more accurate)

    def __init__(self, n, cfg, mass):
        bad = problems(cfg)
        if bad:
            raise ValueError("\n".join(bad))
        self.n, self.cfg = n, cfg
        e, t, c, g = (cfg[k] for k in ("engine", "turbo", "converter", "gearbox"))
        self.e, self.c, self.g, self.d, self.t = e, c, g, cfg["demand"], t
        flow = np.interp(e["rpm"], t["flow_rpm"], t["spin_up"])
        self.eng = _Table(e["rpm"], e["torque_no_boost"], np.subtract(e["torque"], e["torque_no_boost"]), e["drag"], flow)
        self.thr_grid = np.linspace(0, 1, 65)
        rpm = np.linspace(e["rpm"][0], e["rpm"][-1], 65)
        rows = np.stack([np.interp(self.thr_grid, e["throttle"], row) for row in np.asarray(e["load"], float)])
        z = np.stack([np.interp(rpm, e["rpm"], col) for col in rows.T], 1)  # 65 x 65
        a, b, c2, d2 = z[:-1, :-1], z[1:, :-1], z[:-1, 1:], z[1:, 1:]
        self.load = np.stack([a, b - a, c2 - a, d2 - b - c2 + a], 2).reshape(-1, 4)  # a + b*f + c*q + d*f*q per cell
        self.load_lo, self.load_per = rpm[0], 64 / (rpm[-1] - rpm[0])
        self.boost = _Table(t["rotor"], t["boost"], points=65, lo=0.0, hi=1.0)
        self.conv = _Table(c["speed_ratio"], c["capacity"], c["torque_ratio"], points=513)
        self.gears = np.asarray(g["ratios"], float)
        self.up = np.asarray([g["up_rpm"], g["up_rpm_max"]], float)
        self.down = np.asarray([g["down_rpm"], g["down_rpm_max"]], float)
        self.down[:, 0] = 0.0  # nothing below first
        self.per_speed = g["final_drive"] / g["wheel_radius"]  # m/s -> rad/s at the gearbox output
        self.gear = np.zeros(n, dtype=np.intp)  # 0 = first
        self.shifting = np.zeros(n, dtype=bool)
        self.ratio_rate, self.last_pedal = np.zeros(n), np.zeros(n)
        for k in self.STATE:
            setattr(self, k, np.zeros(n))
        self.k = {k: np.ones(n) for k in SPREAD}
        self.clock = 0.0
        self.set_mass(mass)
        self.reset(np.ones(n, bool), np.zeros(n))

    def set_mass(self, mass):
        """The wheels' own inertia takes a share of the drive force."""
        self.to_car = 1 / (1 + self.g["wheel_inertia"] / (mass * self.g["wheel_radius"] ** 2))

    @property
    def rpm(self):
        return self.engine * RPM

    # ---------- episode start ----------
    def reset(self, mask, vx, rng=None, scale=1.0):
        """Put cars in a sensible gear for their speed, off boost. rng: draw new random cars."""
        m = int(mask.sum())
        if rng is not None:
            spread = self.cfg.get("spread", {})
            for k in SPREAD:
                self.k[k][mask] = np.maximum(1 + scale * spread.get(k, 0.0) * rng.uniform(-1, 1, m), 0.1)
        for k in self.STATE:
            getattr(self, k)[mask] = 0.0
        self.last_pedal[mask], self.shifting[mask] = 0.0, False
        self.demand[mask] = rng.uniform(0, 1, m) if rng is not None else 0.0
        out = np.maximum(vx[mask], 0.0) * self.per_speed
        gear = self._fit_gear(np.full(m, len(self.gears) - 1), out, self._eager(self.demand[mask]), 1.1 * self.k["shift_rpm"][mask])
        self.gear[mask], self.ratio[mask] = gear, self.gears[gear]
        self.engine[mask] = np.maximum(out * self.gears[gear], self.e["idle_rpm"] / RPM)

    # ---------- shift rules ----------
    def _eager(self, demand):
        """How far the shift points have moved, 0 (relaxed) to 1."""
        return _clip((demand - self.d["low"]) / (1 - self.d["low"]), 0, 1) ** 2

    def _fit_gear(self, gear, out, eager, k):
        """Highest gear, not above `gear`, that keeps the engine above its downshift speed."""
        ok = out * RPM * self.gears[:, None] >= k * (self.down[0][:, None] + (self.down[1] - self.down[0])[:, None] * eager)
        ok[0] = True  # first gear always will do
        ok &= np.arange(len(self.gears))[:, None] <= gear
        return len(self.gears) - 1 - np.argmax(ok[::-1], axis=0)

    def _decide(self, pedal, brake, vx, dt):
        d, g = self.d, self.g
        # demand follows the pedal: quickly up, slowly down, with a jump when it is stabbed
        press = _clip((pedal - self.last_pedal) / d["tip_in_step"], 0, 1)
        self.last_pedal = pedal.copy()
        self.since_gas = np.where(pedal > 0, 0.0, self.since_gas + dt)
        moving = vx > 1.0
        keep = moving & ((brake > d["hold_brake"]) | ((pedal <= 0) & (self.since_gas < d["hold_time"])))
        goal = np.where(moving, d["gain"] * pedal, 0.0)
        rate = np.where(goal > self.demand, d["rise"], d["fall"])
        moved = self.demand + (goal - self.demand) * (1 - np.exp(-rate * dt)) + d["tip_in"] * press * pedal * moving
        self.demand = np.where(keep, self.demand, np.minimum(moved, 1.0))
        self.calm += _clip(pedal - self.calm, -d["steady_rate"] * dt, d["steady_rate"] * dt)
        self.pause = np.maximum(self.pause - dt, 0.0)

        ready = ~self.shifting & (self.pause <= 0) & (np.abs(pedal - self.calm) < d["steady_band"])
        if not ready.any():
            return
        out, eager, k = np.maximum(vx, 0.0) * self.per_speed, self._eager(self.demand), self.k["shift_rpm"]
        gear, top = self.gear, len(self.gears) - 1
        new = self._fit_gear(gear, out, eager, k)
        rpm = out * RPM * self.gears[gear]
        after = out * RPM * self.gears[np.minimum(gear + 1, top)]
        up = (new == gear) & (gear < top) & (brake <= 0) & (after > g["min_rpm"]) & (
            rpm >= k * (self.up[0][gear] + (self.up[1] - self.up[0])[gear] * eager))
        new = np.where(ready, new + up, gear)
        go = new != gear
        slow, fast = g["shift_time"]
        time = slow + (fast - slow) * _clip(2 * self.demand - 1, 0, 1)
        self.ratio_rate = np.where(go, np.abs(self.gears[new] - self.ratio) / time, self.ratio_rate)
        self.pause = np.where(go, g["shift_pause"], self.pause)
        self.gear, self.shifting = new, self.shifting | go

    # ---------- engine to wheels ----------
    def force(self, pedal, brake, vx, h):
        """Drive force at the wheels (N) over the next h seconds; pedals 0..1, forward speed vx."""
        self.clock += h
        if self.clock >= self.DECIDE - 1e-9:
            self._decide(pedal, brake, vx, self.clock)
            self.clock = 0.0
        e, t, c, g = self.e, self.t, self.c, self.g
        shifting, target = self.shifting, self.gears[self.gear]
        upshift = shifting & (self.ratio > target)
        gap, most = target - self.ratio, self.ratio_rate * h
        self.ratio = np.where(shifting, self.ratio + _clip(gap, -most, most), target)
        self.shifting = shifting & (np.abs(gap) > most)

        # engine
        w, rpm = self.engine, self.engine * RPM
        want = np.where(upshift, np.minimum(pedal, g["shift_throttle"]), pedal)
        idle = _clip((e["idle_rpm"] / RPM - w) * e["idle_gain"], 0.0, e["idle_load_max"])
        goal = np.where(rpm < e["max_rpm"], np.maximum(want, idle), 0.0)
        opens, closes = e["throttle_rate"]
        self.throttle += _clip(goal - self.throttle, -closes * h, opens * h)
        (base, extra, drag, spin_up), _ = self.eng.at(rpm)
        load = self._load(rpm, self.throttle)
        boost = self.boost.at(self.rotor)[0][0]
        engine_nm = (load * (base + extra * boost) * self.k["torque"] - drag - (1 - load) * e["closed_throttle_drag"])

        # turbo: exhaust flow follows the load with a lag; speed 1 is where the wastegate opens
        self.flow += _clip(load - self.flow, -t["flow_rate"] * h, t["flow_rate"] * h)
        gas = (t["flow_min"] + (1 - t["flow_min"]) * self.flow) * want * want
        accel = spin_up * gas - t["friction"] - t["back_pressure"] * self.rotor ** 2
        self.rotor = _clip(self.rotor + accel * h / self.k["turbo_lag"], 0.0, 1.0)

        # converter and lock-up clutch, solved together with the engine speed (stable at any h)
        turbine = np.maximum(vx, 0.0) * self.per_speed * self.ratio
        (cap, multiply), (rise, _) = self.conv.at(turbine / w)
        pump = cap * w * w
        slope = np.maximum(2 * cap * w - rise * self.conv.per * turbine, 0.0)
        r0, r1 = c["lock_rpm"]
        share = np.where(shifting, c["lock_shifting"] * (self.gear > 0), np.interp(pedal, c["lock_throttle"], c["lock_share"]))
        close = _clip((turbine * RPM - r0) / (r1 - r0), 0.0, 1.0) * share * (brake < c["lock_brake"])
        on, off = c["lock_rate"]
        self.lock += _clip(close - self.lock, -off * h, on * h)
        limit, k = c["lock_torque"] * self.lock, c["lock_stiffness"]
        new = w + h * (engine_nm - pump - self.lock_nm - k * h * (w - turbine)) / (e["inertia"] + h * slope + k * h * h)
        held = self.lock_nm + k * h * (new - turbine)
        self.lock_nm = _clip(held, -limit, limit)
        # where the clutch slips it only passes its limit: give the engine the difference back
        new = new + h * (held - self.lock_nm) / (e["inertia"] + h * slope)
        self.engine = np.maximum(new, 0.5 * e["idle_rpm"] / RPM)

        # gearbox and final drive
        a, b = g["input_drag"]
        inp = ((pump + slope * (new - w)) * multiply + self.lock_nm) * np.where(shifting, g["shift_efficiency"], 1.0)
        out = (inp - a * np.minimum(turbine, 1.0) - b * turbine) * self.ratio * g["final_drive"]
        wheel = vx / g["wheel_radius"]
        a, b = g["output_drag"]
        out = out - (1 - g["efficiency"]) * np.abs(out) - a * _clip(wheel, -1, 1) - b * wheel
        return out / g["wheel_radius"] * self.to_car

    def _load(self, rpm, throttle):
        """Share of full torque at this rpm and throttle, from the 64 x 64 cells of the load map."""
        u = _clip((rpm - self.load_lo) * self.load_per, 0.0, 63.999)
        v = _clip(throttle * 64, 0.0, 63.999)
        i, j = u.astype(np.intp), v.astype(np.intp)
        f, q = u - i, v - j
        a, b, c, d = self.load.take(i * 64 + j, axis=0).T
        return a + b * f + (c + d * f) * q
