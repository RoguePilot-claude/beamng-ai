"""Game-independent bridge logic. Needs numpy only; see INTERFACE.md for backends.

    python bridge_core.py --backend NAME probe|calibrate|roads|export [options]
"""

import abc
import argparse
import csv
import importlib
import json
import math
import sys
import time
import warnings

import numpy as np

import conventions as cv

STEPS_PER_SECOND = 60
CALIBRATE_RUNS = 24
PROBE_MAX_SPEED = 30.0  # km/h
CALIBRATE_MAX_SPEED = 80.0  # km/h
CALIBRATE_MAX_DISTANCE = 300.0  # m from the start of each run
DEFAULT_MAX_WHEEL_ANGLE = 0.6  # rad, only used if wheel angle cannot be measured
CSV_FIELDS = [
    "time", "x", "y", "psi", "vx", "vy", "r", "delta", "steer", "pedal",
    "manoeuvre", "run", "ax", "ay",
]

def find_rwd_config(available, model):
    """Find a stock RWD config of `model` in get_available()'s nested reply.

    The reply's exact shape is undocumented, so walk it looking for config entries.
    Prefers automatics. Returns the config key, or None.
    """
    found = []

    def walk(node, name=None, in_model=False):
        if isinstance(node, dict):
            here = in_model or name == model or node.get("model_key") == model
            if here and str(node.get("Drivetrain", "")).upper() == "RWD":
                if "official" in str(node.get("Source", "official")).lower():
                    auto = "auto" in str(node.get("Transmission", "")).lower()
                    found.append((not auto, str(node.get("key") or name)))
            for k, v in node.items():
                walk(v, k, here)
        elif isinstance(node, list):
            for v in node:
                walk(v, name, in_model)

    walk(available)
    return min(found)[1] if found else None


class PlainError(RuntimeError):
    """Its message is all the user needs: the command line prints it without a traceback."""


class BaseBridge(abc.ABC):
    """The bridge every consumer uses. Backends implement only the abstract methods."""

    def __init__(self):
        self.model = self.config = None
        self.deterministic = False
        self.steer_sign = -1  # expected: game +1 = right. Measured by probe_wheels().
        self.max_wheel_angle = DEFAULT_MAX_WHEEL_ANGLE
        self.delta_source = "estimated"
        self.arcade = False
        self.offset = (0.0, 0.0, 0.0)
        self.steer = self.pedal = 0.0
        self.last = None
        # Limits (m/s, m from the last teleport). A backend that can enforce them itself does.
        self.max_speed = self.max_distance = None
        self._prev = None  # (psi, t, r, world_v_cg)

    # ---- backend primitives (INTERFACE.md) -----------------------------------
    @abc.abstractmethod
    def spawn_car(self): ...
    @abc.abstractmethod
    def start_stepping(self): ...
    @abc.abstractmethod
    def advance(self, dt): ...
    @abc.abstractmethod
    def sample(self): ...
    @abc.abstractmethod
    def apply(self, **inputs): ...
    @abc.abstractmethod
    def set_shift_mode(self, mode): ...
    @abc.abstractmethod
    def wheel_data(self): ...
    @abc.abstractmethod
    def cg_world(self): ...
    @abc.abstractmethod
    def teleport_to_start(self): ...
    @abc.abstractmethod
    def road_network(self): ...
    @abc.abstractmethod
    def close(self): ...

    def mass_properties(self):
        raise NotImplementedError("backend does not report mass")

    def describe(self):
        return "connected"

    def check_start(self):
        """Called by reset() once the car has settled: raise if it is not back at its start,
        facing the same way. Does nothing in a backend that cannot tell."""

    # ---- driving API ---------------------------------------------------------
    def applied(self):
        """The pedal the car really got, where the backend changed the one sent; else None."""
        return None

    def step(self, dt=0.05):
        """Advance the simulation by dt seconds."""
        self.advance(dt)

    def read_state(self):
        """x, y [m], psi [rad], vx, vy [m/s, left +], r [rad/s], delta [rad, left +].

        x, y, vx, vy are at the centre of gravity. Also returns time [s, sim],
        ax, ay [m/s^2] and z [m]. r is a backward difference, so call this at a
        steady rate. delta is measured from the front axles when delta_source is
        'measured'; otherwise it is ONLY AN ESTIMATE from the steering input.
        """
        s = self.sample()
        t = float(s["time"])
        psi = cv.heading(s["dir"])
        p_psi, p_t, p_r, p_v = self._prev or (None, None, 0.0, None)
        if p_t is not None and t - p_t <= 1e-9:
            return dict(self.last)  # no advance since the last read: same sample
        r = cv.yaw_rate(psi, t, p_psi, p_t, p_r)
        out = cv.state_at_cg(s["pos"], s["vel"], s["dir"], s["up"], r, self.offset)
        world_v = cv.world_velocity(psi, out["vx"], out["vy"])
        ax, ay = cv.body_accel(world_v, p_v, t - p_t if p_t is not None else 0.0,
                               s["dir"], s["up"])
        if self.delta_source == "measured":
            delta = self._front_angle(s)
        else:
            raw = s.get("steering_input")
            raw = self.steer * self.steer_sign if raw is None else float(raw)
            delta = self.steer_sign * raw * self.max_wheel_angle
        out.update(time=t, psi=psi, r=r, delta=delta, ax=ax, ay=ay, z=float(s["pos"][2]))
        self._prev = (psi, t, r, world_v)
        self.last = out
        return out

    def send(self, steer, pedal):
        """steer +1 = full left; pedal >0 throttle, <0 brake. Clipped to [-1, 1]."""
        self.steer, self.pedal = cv.clip(steer), cv.clip(pedal)
        vx = self.last["vx"] if self.last else 0.0
        self.apply(steering=cv.steer_to_beamng(self.steer, self.steer_sign),
                   **cv.pedal_to_inputs(self.pedal, vx, guard_reverse=self.arcade))

    def park(self):
        """Hold a stopped car: zero throttle and steering, parking brake on, no foot brake
        (a held brake can select reverse in arcade mode). Call only at standstill; the
        next send() releases it. Advances one 0.05 s step so the inputs are delivered."""
        self.steer = self.pedal = 0.0
        self.apply(steering=0.0, throttle=0.0, brake=0.0, parkingbrake=1.0)
        self.step(0.05)

    def reset(self):
        """Put the car back at the start, stationary, in Drive."""
        self.teleport_to_start()
        self._prev = self.last = None
        self.step(2.0)
        self.check_start()
        self.select_drive()
        self.send(0.0, 0.0)
        self.step(0.5)
        self._prev = None

    def export_track(self, road_id, path, name=None, reverse=False):
        return export_track(self, road_id, path, name, reverse)

    # ---- set-up ----------------------------------------------------------------
    def _front_angle(self, state):
        wheels = self.wheel_data()
        angles = [cv.wheel_angle(wheels[n]["axle"], state["dir"], state["up"])
                  for n in ("FL", "FR")]
        return sum(angles) / 2  # averaging cancels toe

    def select_drive(self):
        """Stop the gearbox choosing reverse under braking."""
        self.arcade = False
        self.set_shift_mode("realistic_automatic")
        # Which gear number means D is undocumented, so try and read it back.
        for gear in (2, 3, 1):
            self.apply(gear=gear, brake=1.0, throttle=0.0)
            self.step(1.0)
            if str(self.sample().get("gear", "")).upper().startswith("D"):
                return
        warnings.warn("Could not confirm Drive; using arcade mode with a standstill brake guard")
        self.set_shift_mode("arcade")
        self.arcade = True

    def probe_wheels(self):
        """At standstill, measure the game's steering sign and full road-wheel angle."""
        try:
            self.apply(steering=0.0, throttle=0.0, brake=1.0)
            self.step(1.0)
            zero = self._front_angle(self.sample())
            self.apply(steering=1.0)
            self.step(2.0)
            full = self._front_angle(self.sample())
            if abs(zero) > 0.05 or not 0.2 < abs(full) < 1.2:
                raise ValueError(f"implausible wheel angles: {zero:.3f}, {full:.3f} rad")
            self.steer_sign = 1 if full > 0 else -1
            self.max_wheel_angle = abs(full)
            self.delta_source = "measured"
        except Exception as e:  # game API differences surface as many exception types
            warnings.warn(f"Wheel angle cannot be measured ({e!r}); delta is an estimate "
                          "and the steering sign is assumed (game +1 = right)")
        finally:
            self.apply(steering=0.0)
            self.step(1.0)

    def measure_cg(self):
        s = self.sample()
        try:
            off = cv.cg_offset(self.cg_world(), s["pos"], s["dir"], s["up"])
            if math.hypot(*off) > 5.0:
                raise ValueError(f"offset {off} too large")
            self.offset = off
        except Exception as e:
            warnings.warn(f"No CG ({e!r}); x, y, vx, vy are at the reference node")

    def metadata(self):
        meta = {"model": self.model, "config": self.config, "steer_sign": self.steer_sign,
                "max_wheel_angle": self.max_wheel_angle, "delta_source": self.delta_source,
                "deterministic": self.deterministic, "arcade_fallback": self.arcade,
                "cg_offset_forward_left_up": self.offset}
        assists = self.sample().get("assists") or {}
        meta["assists"] = {k: assists.get(k) for k in ("abs", "esc", "tcs")}
        try:
            props = self.mass_properties()
            meta["mass"] = props.get("total_mass", props.get("mass"))
            meta["mass_properties"] = props
        except Exception as e:
            meta["mass_error"] = repr(e)
        if self.delta_source == "measured":
            s, w = self.sample(), self.wheel_data()
            f, left = cv.body_axes(s["dir"], s["up"])
            mid = {n: np.asarray(w[n]["mid"], float) for n in ("FL", "FR", "RL", "RR")}
            front, rear = (mid["FL"] + mid["FR"]) / 2, (mid["RL"] + mid["RR"]) / 2
            meta["wheelbase"] = float((front - rear) @ f)
            meta["track"] = float(abs((mid["FL"] - mid["FR"]) @ left))
            # wheel positions are relative to the reference node, like the CG offset
            meta["lf"] = float(front @ f) - self.offset[0]
        return meta


def prepare(bridge):
    """Set up a bridge whose car is spawned. Returns it, ready to drive."""
    bridge.deterministic = bool(bridge.start_stepping())
    if not bridge.deterministic:
        warnings.warn("Deterministic stepping unavailable; running in real time")
    bridge.step(2.0)
    bridge.select_drive()
    bridge.probe_wheels()
    bridge.measure_cg()
    bridge.send(0.0, 0.0)
    return bridge


# ---- track export ----------------------------------------------------------------
def export_track(bridge, road_id, path, name=None, reverse=False):
    """Write {"name", "half_width", "points"} for one road id or a list of them."""
    ids = [road_id] if isinstance(road_id, str) else list(road_id)
    network = bridge.road_network()
    by_id = {str(k): v for k, v in network.items()}
    missing = [i for i in ids if str(i) not in by_id]
    if missing:
        raise KeyError(f"road ids not on this level: {missing}")
    segments, widths = [], []
    for i in ids:
        mid, width = cv.road_edges_to_track(by_id[str(i)]["edges"])
        segments.append(mid)
        widths.extend(width)
    half = float(np.median(widths)) / 2
    points, gaps = cv.chain_roads(segments, reverse)
    points, end_gap, closed = cv.close_loop(points, half)
    for n, g in enumerate(gaps):
        if g > 2 * half:
            warnings.warn(f"Gap of {g:.1f} m between roads {n} and {n + 1}; check the order")
    if not closed:
        warnings.warn(f"Track ends do not meet ({end_gap:.1f} m apart) "
                      "but the loader will treat it as a closed loop")
    if min(widths) < 1.6 * half:
        warnings.warn(f"Road narrows to {min(widths):.1f} m; half_width {half:.2f} is the median")
    track = {"name": name or "_".join(map(str, ids)), "half_width": round(half, 3),
             "points": np.round(points, 3).tolist()}
    with open(path, "w") as f:
        json.dump(track, f)
    return track


# ---- calibration ---------------------------------------------------------------
class Recorder:
    """Drive at 20 Hz; each row holds the state and the command applied from then on."""

    def __init__(self, bridge, writer, dt=0.05):
        self.b, self.w, self.dt, self.run = bridge, writer, dt, 0
        self.max_speed = self.max_distance = None  # m/s, m
        self.cuts, self.cut, self.origin = [], False, None
        self.stopping = False  # braking at a limit: limits are not checked again

    def capped(self, speed):
        """A speed target lowered to just under the limit, clear of where the cap tapers."""
        return min(speed, max(self.max_speed - 0.8, 0.5 * self.max_speed)) if self.max_speed else speed

    def new_run(self, manoeuvre):
        self.b.reset()
        self.run += 1
        self.manoeuvre, self.t = manoeuvre, 0.0
        self.z0 = None
        self.pending = None
        self.cut, self.origin = False, None
        print(f"run {self.run}: {manoeuvre}")

    def limit_reached(self, s):
        """"distance", "speed" (only if holding the speed failed) or None."""
        if self.stopping:
            return None
        if self.max_distance:
            self.origin = self.origin or (s["x"], s["y"])
            if math.dist(self.origin, (s["x"], s["y"])) >= self.max_distance:
                return "distance"
        if self.max_speed and math.hypot(s["vx"], s["vy"]) >= self.max_speed + 1.0:
            return "speed"
        return None

    def cut_short(self, s, reason):
        """Brake to a stop, recording it, and skip the rest of the run."""
        self.pending = s
        self.cuts.append({"run": self.run, "manoeuvre": self.manoeuvre, "reason": reason,
                          "speed_ms": round(math.hypot(s["vx"], s["vy"]), 2)})
        print(f"  cut short: {reason} limit reached")
        self.stopping = True
        try:
            self.drive(until_stop_or_spin((0.0, -1.0), spin_seconds=30), 30)
        finally:
            self.stopping = False
        s, self.pending = self.pending, None
        self.cut = True
        if s is None or math.hypot(s["vx"], s["vy"]) >= 0.5:
            raise RuntimeError("the car did not stop after a limit")

    def drive(self, policy, seconds):
        """policy(state, elapsed) -> (steer, pedal), or None to finish."""
        if self.cut:
            return  # the rest of a cut run is skipped
        start = time.monotonic()
        for i in range(round(seconds / self.dt)):
            # A state the previous phase read but did not act on is used here, so a
            # phase change never reads twice without stepping (that would zero ax, ay).
            s, self.pending = self.pending or self.b.read_state(), None
            if not all(math.isfinite(s[k]) for k in ("x", "y", "z", "psi", "vx", "vy", "r")):
                self.b.send(0.0, -1.0)
                self.b.step(self.dt)
                raise RuntimeError("unreadable car state: braking and stopping")
            self.z0 = s["z"] if self.z0 is None else self.z0
            if s["z"] < self.z0 - 2.0:
                raise RuntimeError("car fell off the map")
            reason = self.limit_reached(s)
            if reason:
                return self.cut_short(s, reason)
            cmd = policy(s, i * self.dt)
            if cmd is None:
                self.pending = s
                return
            self.b.send(*cmd)
            row = dict(s, steer=self.b.steer, pedal=self.b.pedal,
                       manoeuvre=self.manoeuvre, run=self.run)
            try:
                if self.b.deterministic:
                    self.b.step(self.dt)
                else:
                    time.sleep(max(0.0, start + (i + 1) * self.dt - time.monotonic()))
                got = self.b.applied()
                if got is not None:  # the row says what the car got, not what was asked
                    row["pedal"] = got
            finally:
                self.w.writerow({k: row[k] for k in CSV_FIELDS})


def hold_speed(target, vx):
    if not math.isfinite(vx):
        return -1.0  # unreadable speed: brake, never throttle
    return cv.clip(0.3 * (target - vx))


def straight_to(speed):
    def policy(s, t):
        return None if s["vx"] >= speed else (0.0, 1.0)

    return policy


def until_top_speed(pedal, cap=math.inf):
    history = []

    def policy(s, t):
        if s["vx"] >= cap:
            return None
        history.append(s["vx"])
        if len(history) > 60 and s["vx"] - history[-61] < 0.2:  # 3 s without gain
            return None
        return 0.0, pedal

    return policy


def circle(steer, cap=math.inf):
    """Constant steer, speed target rising 0.5 m/s^2 until the car slides or stops gaining,
    or has been at `cap` for 3 s."""
    lag, at_cap = [0], [None]

    def policy(s, t):
        target = min(3.0 + 0.5 * t, 40.0, cap)
        if at_cap[0] is None and s["vx"] >= cap - 1.5:  # holding settles just under it
            at_cap[0] = t
        if at_cap[0] is not None and t - at_cap[0] >= 3.0:
            return None
        lag[0] = lag[0] + 1 if target - s["vx"] > 5.0 else 0
        slip = math.atan2(abs(s["vy"]), max(abs(s["vx"]), 1.0))
        if t > 5 and (slip > 0.35 or lag[0] > 60):
            return None
        return steer, hold_speed(target, s["vx"])

    return policy


def until_stop_or_spin(command, spin_seconds=1.0):
    """Hold command until standstill, or for spin_seconds after the car starts to spin."""
    spun_at = [None]

    def policy(s, t):
        speed = math.hypot(s["vx"], s["vy"])
        if spun_at[0] is None and speed > 3.0 and math.atan2(abs(s["vy"]), s["vx"]) > 0.6:
            spun_at[0] = t
        if speed < 0.5 or (spun_at[0] is not None and t - spun_at[0] >= spin_seconds):
            return None
        return command

    return policy


def brake_turn(rec, v0, steer, pedal):
    """Settle into the turn first, then brake with the steer held."""
    rec.new_run("brake_turn")
    rec.drive(straight_to(rec.capped(v0)), 60)
    rec.drive(lambda s, t: (0.0, 0.1), 0.5)
    rec.drive(lambda s, t: (steer, 0.1), 1.0)
    rec.drive(until_stop_or_spin((steer, pedal)), 30)


def power_turn(rec, v0, steer, pedal):
    """Turn in on light throttle, then open the throttle with the steer held."""
    rec.new_run("power_turn")
    rec.drive(straight_to(rec.capped(v0)), 60)
    rec.drive(lambda s, t: (steer, 0.1), 1.0)
    rec.drive(until_stop_or_spin((steer, pedal)), 3.0)


def steer_flick(rec, steer):
    """Swing the wheel hard one way, across to the other and back, at 20 km/h. The changes are
    big and quick enough to show how fast the wheels turn; smaller ones only show a delay."""
    rec.new_run("steer_flick")
    target = rec.capped(20 / 3.6)
    rec.drive(straight_to(target), 60)
    for angle in (0.0, steer, -steer, 0.0):
        rec.drive(lambda s, t: (angle, hold_speed(target, s["vx"])), 1.0)
    rec.drive(until_stop_or_spin((0.0, -1.0)), 30)


def run_up(rec, target):
    """Hold `target` straight for 20 s, ending sooner where the distance limit needs it, so
    that there is room left for 5 s of steering and the braking."""
    room = rec.max_distance and rec.max_distance - (5 * target + target * target / 10)
    start = []

    def policy(s, t):
        start.append((s["x"], s["y"]))
        if room and t > 0 and s["vx"] >= target - 1.0 and math.dist(start[0], start[-1]) >= room:
            return None
        return 0.0, hold_speed(target, s["vx"])

    rec.drive(policy, 20)


def check_turn_direction(rec):
    """Positive steer must give positive yaw rate, or every sign downstream is wrong."""
    rec.new_run("circle")
    rec.drive(lambda s, t: (0.2, hold_speed(5.0, s["vx"])), 6.0)
    r = rec.b.last["r"]
    if r <= 0.02:
        raise RuntimeError(f"steer +0.2 gave yaw rate {r:.3f} rad/s; flip Bridge.steer_sign "
                           f"(now {rec.b.steer_sign}) after checking the car turns left")


def calibrate(bridge, out, max_speed=None, max_distance=None):
    """max_speed in m/s, max_distance in m from each run's start. None: the bridge's own
    limit if it has one. (The command line passes 80 km/h and 300 m.)

    Speed targets are lowered to the limit; at the distance limit the run brakes (recorded).
    """
    max_speed = max_speed or bridge.max_speed
    max_distance = max_distance or bridge.max_distance
    bridge.max_speed = max_speed  # the backend holds it too, where it can
    bridge.max_distance = max_distance + 5.0 if max_distance else None  # backstop
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, CSV_FIELDS)
        writer.writeheader()
        rec = Recorder(bridge, writer)
        rec.max_speed, rec.max_distance = max_speed, max_distance
        check_turn_direction(rec)

        for pedal in (1.0, 0.5):
            rec.new_run("accel")
            rec.drive(until_top_speed(pedal, rec.capped(math.inf)), 60)
            if pedal == 1.0:
                rec.drive(lambda s, t: (0.0, 0.0), 30)  # coast-down

        for pedal in (-1.0, -0.4):
            rec.new_run("brake")
            rec.drive(straight_to(rec.capped(100 / 3.6)), 60)
            rec.drive(lambda s, t: None if s["vx"] < 0.5 else (0.0, pedal), 30)

        for steer in (0.15, -0.15, 0.3, -0.3, 0.6, -0.6):
            rec.new_run("circle")
            rec.drive(circle(steer, rec.capped(math.inf)), 80)

        v = 60 / 3.6
        target = rec.capped(v + 0.5)
        for steer in (0.1, -0.1, 0.25, -0.25):
            rec.new_run("step_steer")
            run_up(rec, target)
            rec.drive(lambda s, t: (steer, hold_speed(target, s["vx"])), 5)

        # Appended after the original runs so their run numbers do not change.
        brake_turn(rec, 24.0, 0.08, -0.25)
        brake_turn(rec, 22.0, -0.12, -0.50)
        brake_turn(rec, 18.0, 0.15, -0.35)
        power_turn(rec, 12.0, 0.12, 0.8)
        power_turn(rec, 12.0, -0.12, 0.5)
        rec.new_run("accel")  # repeats, so no value rests on a single run
        rec.drive(until_top_speed(1.0, rec.capped(math.inf)), 60)
        rec.new_run("brake")
        rec.drive(straight_to(rec.capped(20.0)), 60)
        rec.drive(until_stop_or_spin((0.0, -1.0)), 30)
        steer_flick(rec, 0.6)
        steer_flick(rec, -0.6)

    bridge.send(0.0, -1.0)
    with open(out + ".meta.json", "w") as f:
        meta = bridge.metadata()
        meta["limits"] = {"max_speed_ms": max_speed, "max_distance_m": max_distance}
        meta["cut_short"] = rec.cuts
        json.dump(meta, f, indent=2, default=str)


def probe_exit_code(results):
    """0 if nothing failed. Only check 6 (drivetrain) may be UNKNOWN: a backend that
    adopts the player's car cannot inspect it."""
    bad = any(status == "FAIL" or (status != "PASS" and n != 6)
              for n, (status, _) in results.items())
    return 1 if bad else 0


def list_roads(bridge):
    for rid, road in bridge.road_network().items():
        mid, width = cv.road_edges_to_track(road["edges"]) if road["edges"] else ((), ())
        if len(mid) < 2:
            continue
        length = np.linalg.norm(np.diff(mid, axis=0), axis=1).sum()
        loop = np.linalg.norm(mid[0] - mid[-1]) < np.median(width)
        print(f"{rid}\t{length:8.0f} m  width {np.median(width):5.1f}  "
              f"{'LOOP' if loop else '':4}  start {np.round(mid[0])}")


CHECKS = {
    1: "backend connects to the game",
    2: "deterministic stepping",
    3: "road-wheel angle measured",
    4: "steer +1 side turns LEFT",
    5: "gearbox confirmed in Drive",
    6: "stock RWD config",
    7: "centre of gravity plausible",
}


def probe(open_bridge):
    """Run README checks 1-7, print PASS/FAIL/UNKNOWN for each. Writes no files.

    open_bridge() returns a connected bridge with nothing spawned. The car is
    driven gently for a few seconds (check 4). Returns {number: (status, detail)}.
    """
    results = {n: ("UNKNOWN", "not reached") for n in CHECKS}

    def note(n, status, detail):
        results[n] = (status, detail)
        print(f"  ... check {n}: {status}", flush=True)

    def attempt(n, fn):
        """Run one check; fn returns (status, detail). A crash is a FAIL."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                status, detail = fn()
            except Exception as e:
                status, detail = "FAIL", repr(e)
        said = "; ".join(str(w.message) for w in caught if issubclass(w.category, UserWarning))
        note(n, status, f"{detail} [{said}]" if said and status != "PASS" else detail)

    bridge = None
    try:
        try:
            bridge = open_bridge()
        except Exception as e:
            note(1, "FAIL", repr(e))
            return results
        note(1, "PASS", bridge.describe())

        try:
            status, detail = bridge.spawn_car()
        except Exception as e:
            note(6, "FAIL", f"could not spawn the car: {e!r}")
            return results
        note(6, status, detail)

        def stepping():
            bridge.deterministic = bool(bridge.start_stepping())
            if not bridge.deterministic:
                return "FAIL", "running in real time"
            before = float(bridge.sample()["time"])
            bridge.step(1.0)
            passed = float(bridge.sample()["time"]) - before
            if abs(passed - 1.0) > 0.1:
                return "FAIL", f"asked for 1.00 s of simulation, got {passed:.2f} s"
            return "PASS", f"1.00 s requested, {passed:.2f} s simulated"

        def drive_gear():
            bridge.step(2.0)
            bridge.select_drive()
            if bridge.arcade:
                return "FAIL", "Drive not confirmed; arcade fallback in use"
            return "PASS", f"gear shows {bridge.sample().get('gear')}"

        def wheel():
            bridge.probe_wheels()
            if bridge.delta_source != "measured":
                return "FAIL", "delta will only be an estimate"
            return "PASS", (f"full lock {bridge.max_wheel_angle:.3f} rad, "
                            f"game steering sign for left = {bridge.steer_sign:+d}")

        def cg():
            bridge.measure_cg()
            off = bridge.offset
            text = "forward {:.2f}, left {:.2f}, up {:.2f} m".format(*off)
            if not any(off):
                return "UNKNOWN", "no offset obtained; using the reference node"
            return ("PASS" if math.hypot(*off) < 2.0 else "FAIL"), text

        def turns_left():
            bridge._prev = None
            for _ in range(80):  # 4 s
                state = bridge.read_state()
                bridge.send(0.2, 0.3)
                bridge.step(0.05)
            state = bridge.read_state()
            text = f"vx {state['vx']:.1f} m/s, yaw rate {state['r']:+.3f} rad/s"
            if state["vx"] < 1.0:
                return "UNKNOWN", f"car barely moved forward ({text})"
            if abs(state["r"]) < 0.02:
                return "UNKNOWN", f"no clear turn ({text})"
            return ("PASS" if state["r"] > 0 else "FAIL"), text

        for n, fn in ((2, stepping), (5, drive_gear), (3, wheel), (7, cg), (4, turns_left)):
            attempt(n, fn)
        try:
            bridge.send(0.0, -1.0)
            bridge.step(2.0)
        except Exception:
            pass  # only tidying up
        return results
    finally:
        print("\nProbe results")
        for n, name in CHECKS.items():
            print(f"{n}. {results[n][0]:7}  {name}: {results[n][1]}")
        if bridge is not None:
            bridge.close()


def main(argv=None, backend=None):
    """backend: a module with add_arguments(parser) and open_bridge(args)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    if backend is None:
        first = argparse.ArgumentParser(add_help=False)
        first.add_argument("--backend")
        name = first.parse_known_args(argv)[0].backend
        ap.add_argument("--backend", required=True, help="backend module, e.g. beamng_bridge")
        if name:
            backend = importlib.import_module(name)
    if backend:
        backend.add_arguments(ap)
    ap.add_argument("mode", choices=["probe", "calibrate", "roads", "export"])
    ap.add_argument("--roads", nargs="+", help="road ids in driving order")
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--name")
    ap.add_argument("--out")
    ap.add_argument("--max-speed", type=float,
                    help=f"km/h (probe {PROBE_MAX_SPEED:g}, calibrate {CALIBRATE_MAX_SPEED:g})")
    ap.add_argument("--max-distance", type=float, default=CALIBRATE_MAX_DISTANCE,
                    help="calibrate: m from each run's start before it is cut short")
    a = ap.parse_args(argv)
    if a.max_speed is None:
        a.max_speed = CALIBRATE_MAX_SPEED if a.mode == "calibrate" else PROBE_MAX_SPEED
    for flag, value in (("--max-speed", a.max_speed), ("--max-distance", a.max_distance)):
        if not (math.isfinite(value) and value > 0):
            ap.error(f"{flag} must be a positive number")
    if a.mode in ("calibrate", "export") and not a.out:
        ap.error("--out is required")
    if a.mode == "export" and not a.roads:
        ap.error("--roads is required")

    if a.mode == "probe":
        def open_limited():
            bridge = backend.open_bridge(a)
            bridge.max_speed = a.max_speed / 3.6
            return bridge

        results = probe(open_limited)
        raise SystemExit(probe_exit_code(results))

    if a.mode == "calibrate":
        v = a.max_speed / 3.6
        space = a.max_distance + v + v * v / 10  # 1 s to react, then braking at 5 m/s^2
        input(f"Calibration: {CALIBRATE_RUNS} runs, each from the start, top speed "
              f"{a.max_speed:g} km/h.\nClear space needed: {space:.0f} m in every direction from "
              f"the car ({a.max_distance:g} m per run plus braking).\nPress Enter to start...")
    bridge = backend.open_bridge(a)
    try:
        bridge.spawn_car()
        if a.mode == "calibrate":
            bridge.max_speed = a.max_speed / 3.6  # covers the set-up too
            calibrate(prepare(bridge), a.out, a.max_speed / 3.6, a.max_distance)
        elif a.mode == "export":
            t = bridge.export_track(a.roads, a.out, a.name, a.reverse)
            print(f"{len(t['points'])} points, half_width {t['half_width']} m -> {a.out}")
        else:
            list_roads(bridge)
    finally:
        bridge.close()


def cli(argv=None, backend=None):
    """main() for the command line: Ctrl+C and a PlainError end with one line, after main() has
    stopped the car."""
    try:
        main(argv, backend)
    except (KeyboardInterrupt, EOFError):
        raise SystemExit("Stopped by you.")
    except PlainError as e:
        raise SystemExit(str(e))


if __name__ == "__main__":
    cli()
