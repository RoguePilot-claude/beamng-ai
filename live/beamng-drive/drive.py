"""Run the trained policy in BeamNG (or in a fake BeamNG with --dry-run).

NOT YET RUN AGAINST THE GAME. See README.md.

    python drive.py --dry-run --baseline --random-track 1
    python drive.py --backend MODULE --policy final.zip --random-track 1 --place-at-car
    python drive.py --backend MODULE --policy final.zip --track track.json --manual-start

--backend is a module following beamng-bridge/INTERFACE.md (add_arguments and
open_bridge); its own options are accepted here too. Only the public Bridge
interface is used, so this file and --dry-run do not need beamngpy.

The beamng-ai project and beamng-bridge are looked for next to this file's
folder; override with --project / --bridge or BEAMNG_AI / BEAMNG_BRIDGE.
"""
import argparse
import copy
import csv
import importlib
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _add_path(flag, env_var, default_name, marker):
    """Put a sibling code folder on sys.path (needed before the imports below)."""
    value = os.environ.get(env_var)
    for i, a in enumerate(sys.argv):
        if a == flag and i + 1 < len(sys.argv):
            value = sys.argv[i + 1]
        elif a.startswith(flag + "="):
            value = a.split("=", 1)[1]
    path = Path(value) if value else HERE.parent / default_name
    if not (path / marker).is_file():
        raise SystemExit(f"{marker} not found in {path}; pass {flag} DIR or set {env_var}")
    sys.path.append(str(path.resolve()))


_add_path("--project", "BEAMNG_AI", "beamng-ai", "env.py")
_add_path("--bridge", "BEAMNG_BRIDGE", "beamng-bridge", "bridge_core.py")

import bridge_core                                        # noqa: E402  (bridge)
import conventions as cv                                  # noqa: E402
from baseline import Baseline                             # noqa: E402  (project)
from env import RaceVecEnv, OBS_DIM, DT                   # noqa: E402
from track import Track, SPACING                          # noqa: E402
from vehicle import VehicleBatch, PARAMS, sample_params   # noqa: E402

SIM_STEER_MAX = PARAMS["steer_max"][0]
DEFAULT_CAP_KMH = 50.0


# ---------------------------------------------------------------- observations
class ObsBuilder:
    """bridge.read_state() dict + Track -> exactly RaceVecEnv._obs(), no noise.

    A one-car RaceVecEnv does the work: its car is overwritten with the measured
    state, then its own _project() and _obs() run. Nothing is copied from env.py.
    """

    def __init__(self, track):
        self.track = track
        self.env = RaceVecEnv(n_envs=1, tracks=[track], randomize=False, random_start=False)
        self.located = False

    def locate(self, state):
        """Global search for the starting index (afterwards _project only looks nearby)."""
        t = self.track
        d2 = ((t.points - [state["x"], state["y"]]) ** 2).sum(1)
        near = np.flatnonzero(np.sqrt(d2) <= math.sqrt(d2.min()) + 2 * t.half_width)
        # where the track passes close to itself, take the part the car is facing along
        facing = near[np.cos(t.heading[near] - state["psi"]) > 0]
        pick = facing if len(facing) else near
        self.env.idx[0] = int(pick[np.argmin(d2[pick])])
        self.located = True

    def __call__(self, state, prev_act):
        if not self.located:
            self.locate(state)
        car = self.env.car
        for key in ("x", "y", "psi", "vx", "vy", "r", "delta"):
            getattr(car, key)[0] = state[key]
        self.env.prev_act[0] = prev_act
        self.env._project()
        return self.env._obs()[0]

    # values of the last call, for the safety checks and the log
    @property
    def e(self):
        return float(self.env.e[0])

    @property
    def s(self):
        return float(self.env.s[0])

    @property
    def heading_error(self):
        gi = self.env.bank.idx(0, self.env.idx[0])
        return cv.wrap_angle(float(self.env.car.psi[0] - self.env.bank.heading[gi]))


# ---------------------------------------------------------------------- tracks
def load_track(path):
    """Track.from_json, refusing roads that do not close (the loader would join the ends)."""
    with open(path) as f:
        raw = json.load(f)
    pts = np.asarray(raw["points"], float)[:, :2]
    _, gap, closed = cv.close_loop(pts, raw.get("half_width", 5.0))
    if not closed:
        raise SystemExit(f"{path}: ends are {gap:.0f} m apart. Only closed loops are supported.")
    return Track.from_json(path)


def place_track(track, x, y, psi):
    """Rigidly move a track so that its first point and heading are at (x, y, psi)."""
    a = psi - track.heading[0]
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    out = copy.copy(track)
    out.points = (track.points - track.points[0]) @ rot.T + [x, y]
    out.heading = np.angle(np.exp(1j * (track.heading + a)))
    return out


# ----------------------------------------------------------------- fake bridge
class FakeBridge(bridge_core.BaseBridge):
    """A backend whose "game" is our own VehicleBatch with the nominal car.

    Only the primitives are implemented, so read_state, send, the set-up steps and
    every unit and sign conversion are the bridge's own code.
    """

    def __init__(self, x=0.0, y=0.0, psi=0.0, vx=0.0, offset=(0.0, 0.0, 0.0)):
        super().__init__()
        self.car = VehicleBatch(1, sample_params(1, randomize=False))
        self.start = (x, y, psi)
        self.teleport_to_start()
        self.car.vx[0] = vx
        self.cg = offset  # CG from the reference node: forward, left, up
        self.offset = offset
        self.model, self.config = "simulator", "nominal"
        self.deterministic, self.delta_source = True, "measured"
        self.max_wheel_angle = SIM_STEER_MAX
        self.time = 0.0
        self.inputs = {"steering": 0.0, "throttle": 0.0, "brake": 0.0, "parkingbrake": 0.0, "gear": 2}
        self.closed = False

    def spawn_car(self):
        return "PASS", self.config

    def start_stepping(self):
        return True

    def advance(self, dt):
        i = self.inputs
        brake = max(i["brake"], i["parkingbrake"])
        pedal = -brake if brake else i["throttle"]
        for _ in range(max(1, round(dt / DT))):
            self.car.step(np.array([self.steer_sign * i["steering"]]), np.array([pedal]), DT)
            self.time += DT

    def _axes(self):
        psi = float(self.car.psi[0])
        f = np.array([math.cos(psi), math.sin(psi), 0.0])
        return f, np.array([-f[1], f[0], 0.0])

    def cg_world(self):
        return (float(self.car.x[0]), float(self.car.y[0]), 0.5)

    def sample(self):
        c = self.car
        f, left = self._axes()
        lx, ly, lz = self.cg
        vx, vy, r = float(c.vx[0]), float(c.vy[0]), float(c.r[0])
        pos = np.array(self.cg_world()) - lx * f - ly * left - [0, 0, lz]
        vel = (vx + r * ly) * f + (vy - r * lx) * left
        return {"time": self.time, "pos": tuple(pos), "dir": tuple(f), "up": (0.0, 0.0, 1.0),
                "vel": tuple(vel), "gear": "D", "steering_input": self.inputs["steering"],
                "assists": {}}

    def apply(self, **inputs):
        self.inputs.update(inputs)

    def set_shift_mode(self, mode):
        pass

    def wheel_data(self):
        a = float(self.car.psi[0] + self.car.delta[0])
        return {n: {"axle": (-math.sin(a), math.cos(a), 0.0), "mid": (0.0, 0.0, 0.0)}
                for n in ("FL", "FR", "RL", "RR")}

    def teleport_to_start(self):
        for name in VehicleBatch.STATE:
            getattr(self.car, name)[0] = 0.0
        self.car.x[0], self.car.y[0], self.car.psi[0] = self.start

    def road_network(self):
        return {}

    def close(self):
        self.closed = True


# ---------------------------------------------------------------------- safety
class Safety:
    """Returns a stop reason (str) or None. Call state() each tick, then road()."""

    SPIN_SLIP = 0.5        # rad of body slip above 3 m/s
    SPIN_YAW = 2.0         # rad/s
    BACKWARDS = 1.75       # rad of heading error, as in env.py
    MAX_STALE = 3          # reads in a row without simulation time advancing
    MAX_GAP = 0.5          # s of simulation time between reads
    MAX_READ_WALL = 1.0    # s of wall time for one read
    STALL_SECONDS = 10.0

    def __init__(self, off_margin=0.0, jump_slack=0.5):
        self.off_margin = off_margin
        self.jump_slack = jump_slack  # m; larger in real time, see drive()
        self.prev = None
        self.stale = 0
        self.slow_since = None

    def state(self, s, read_wall=0.0):
        keys = ("time", "x", "y", "psi", "vx", "vy", "r", "delta")
        if not all(math.isfinite(s[k]) for k in keys):
            return "nan_state"
        if read_wall > self.MAX_READ_WALL:
            return "state_lost: slow read"
        prev, self.prev = self.prev, s
        if prev is not None:
            dt = s["time"] - prev["time"]
            self.stale = self.stale + 1 if dt <= 1e-6 else 0
            if self.stale >= self.MAX_STALE:
                return "state_lost: simulation time stopped"
            if dt < -1e-6 or dt > self.MAX_GAP:
                return "state_lost: time jumped"
            moved = math.hypot(s["x"] - prev["x"], s["y"] - prev["y"])
            fastest = max(math.hypot(prev["vx"], prev["vy"]), math.hypot(s["vx"], s["vy"]))
            if moved > fastest * max(dt, 0.0) * 1.1 + self.jump_slack:
                return "state_lost: position jumped"
        speed = math.hypot(s["vx"], s["vy"])
        if speed > 3.0 and math.atan2(abs(s["vy"]), abs(s["vx"])) > self.SPIN_SLIP:
            return "spin"
        if abs(s["r"]) > self.SPIN_YAW:
            return "spin"
        if s["vx"] < -1.0:
            return "backwards"
        if speed >= 1.0:
            self.slow_since = None
        elif self.slow_since is None:
            self.slow_since = s["time"]
        elif s["time"] - self.slow_since > self.STALL_SECONDS:
            return "stalled"
        return None

    def road(self, e, half_width, heading_error):
        if abs(e) > half_width + self.off_margin:
            return "off_road"
        if abs(heading_error) > self.BACKWARDS:
            return "backwards"
        return None


def cap_pedal(pedal, speed, cap_ms):
    """Lower the pedal as speed nears the cap; brake above it. cap_ms <= 0 disables."""
    if cap_ms <= 0:
        return pedal
    return max(-1.0, min(pedal, 0.3 * (cap_ms - speed)))


# ------------------------------------------------------------------------ loop
LOG_STATE = ("time", "x", "y", "psi", "vx", "vy", "r", "delta")
LOG_FIELDS = (["step", *LOG_STATE, "lateral_offset", "half_width", "heading_error", "progress_m",
               "act_steer", "act_pedal", "sent_steer", "sent_pedal", "wall_time", "overruns", "stop_reason"]
              + [f"obs{i}" for i in range(OBS_DIM)])


def full_stop(bridge, on_row=None):
    """Full brake until standstill, then the parking brake. Never raises.

    If a standstill cannot be confirmed the foot brake is left applied instead.
    Returns True if the car was read back as stopped.
    """
    failures = 0
    for _ in range(int(15.0 / DT)):
        try:
            bridge.send(0.0, -1.0)
            bridge.step(DT)
            s = bridge.read_state()
            failures = 0
            if on_row:
                on_row(s)
            if math.hypot(s["vx"], s["vy"]) < 0.5:
                try:
                    bridge.park()
                except BaseException as e:  # the foot brake is the fallback
                    print(f"parking brake failed: {e!r}", file=sys.stderr)
                    bridge.send(0.0, -1.0)
                return True
        except BaseException as e:  # a second Ctrl+C must not skip the braking
            failures += 1
            print(f"while stopping: {e!r}", file=sys.stderr)
            if failures >= 5:
                break
    return False


def drive(bridge, builder, policy, log_path, cap_kmh=50.0, laps=1, max_time=300.0,
          off_margin=0.0, steer_scale=1.0, realtime=False, stop_requested=lambda: False):
    """Run the 20 Hz loop until a stop reason, then stop the car. Returns a summary dict.

    policy(obs) -> [steer, pedal]. realtime paces the loop to the wall clock.
    """
    # In real time the pose is read after the timestamp, by however late the reply was.
    safety = Safety(off_margin, 0.5 if bridge.deterministic else 3.0)
    hw = builder.track.half_width
    prev_act = np.zeros(2)
    out = {"reason": None, "distance_m": 0.0, "progress_m": 0.0, "lap_times_s": [],
           "max_offset_m": 0.0, "max_speed_kmh": 0.0, "steps": 0, "stopped": False,
           "overruns": 0}
    start_s = start_t = lap_t = last_pos = None
    step = 0

    with open(log_path, "w", newline="") as f:
        log = csv.DictWriter(f, LOG_FIELDS)
        log.writeheader()

        def write(row):
            log.writerow(row)
            f.flush()

        reason = "error"
        try:
            deadline = time.monotonic()
            while True:
                t0 = time.monotonic()
                row = {"step": step, "half_width": hw, "wall_time": round(t0, 4),
                       "overruns": out["overruns"]}
                try:
                    s = bridge.read_state()
                    read_wall = time.monotonic() - t0
                    row.update({k: s[k] for k in LOG_STATE})
                except Exception as e:
                    reason = f"state_lost: {e!r}"
                    write(dict(row, stop_reason=reason))
                    break
                reason = safety.state(s, read_wall)

                if reason is None:
                    obs = builder(s, prev_act)
                    if start_s is None:
                        start_s, start_t, lap_t = builder.s, s["time"], s["time"]
                    progress = builder.s - start_s
                    row.update(lateral_offset=builder.e, heading_error=builder.heading_error,
                               progress_m=progress,
                               **{f"obs{i}": float(v) for i, v in enumerate(obs)})
                    out["progress_m"] = progress
                    out["max_offset_m"] = max(out["max_offset_m"], abs(builder.e))
                    speed = math.hypot(s["vx"], s["vy"])
                    out["max_speed_kmh"] = max(out["max_speed_kmh"], speed * 3.6)
                    if last_pos is not None:
                        out["distance_m"] += math.dist(last_pos, (s["x"], s["y"]))
                    last_pos = (s["x"], s["y"])
                    reason = safety.road(builder.e, hw, builder.heading_error)
                    if not np.isfinite(obs).all():
                        reason = "nan_observation"
                    if progress >= builder.track.length * (len(out["lap_times_s"]) + 1):
                        out["lap_times_s"].append(round(s["time"] - lap_t, 2))
                        lap_t = s["time"]

                if reason is None and stop_requested():
                    reason = "interrupted"
                if reason is None and laps and len(out["lap_times_s"]) >= laps:
                    reason = "laps_done"
                if reason is None and s["time"] - start_t > max_time:
                    reason = "max_time"

                if reason is None:
                    act = np.asarray(policy(obs), float).reshape(-1)
                    if act.shape != (2,) or not np.isfinite(act).all():
                        reason = "nan_action"
                    else:
                        act = np.clip(act, -1.0, 1.0)
                        steer = cv.clip(act[0] * steer_scale)
                        pedal = cap_pedal(float(act[1]), speed, cap_kmh / 3.6)
                        row.update(act_steer=act[0], act_pedal=act[1],
                                   sent_steer=steer, sent_pedal=pedal)
                        bridge.send(steer, pedal)
                        prev_act = act  # the policy's command, not the capped one

                if reason is not None:
                    write(dict(row, stop_reason=reason))
                    break
                write(row)

                step += 1
                deadline += DT
                wait = deadline - time.monotonic() if realtime else 0.0
                if bridge.deterministic:
                    bridge.step(DT)  # advances the paused game, then pace to the clock
                    wait = deadline - time.monotonic() if realtime else 0.0
                    if wait > 0:
                        time.sleep(wait)
                else:  # a free-running game: step() is the wait for the next tick
                    bridge.step(max(0.0, wait) if realtime else DT)
                if realtime and wait < 0:
                    out["overruns"] += 1
                    deadline = time.monotonic()
        except KeyboardInterrupt:
            reason = "interrupted"
        except Exception as e:
            reason = f"error: {e!r}"
        finally:
            out["reason"], out["steps"] = reason, step

            def stop_row(s):
                write({"step": "stop", "stop_reason": reason, **{k: s[k] for k in LOG_STATE}})

            out["stopped"] = full_stop(bridge, stop_row)
    return out


NOT_STOPPED = ("WARNING: could not confirm the car stopped. Check the game. If it is frozen, press J to "
               "unpause: the car then brakes by itself.")


def print_summary(r, log_path):
    laps = ", ".join(f"{t:.2f} s" for t in r["lap_times_s"]) or "none completed"
    print(f"stopped because: {r['reason']}")
    print(f"distance {r['distance_m']:.0f} m in {r['steps'] * DT:.1f} s; lap time(s): {laps}")
    print(f"max offset {r['max_offset_m']:.2f} m; max speed {r['max_speed_kmh']:.1f} km/h")
    if r["overruns"]:
        print(f"WARNING: {r['overruns']} ticks took longer than {DT * 1000:.0f} ms")
    if not r["stopped"]:
        print(NOT_STOPPED)
    print(f"log: {log_path}")


# --------------------------------------------------------------- command line
def fresh_state(bridge):
    """Second of two reads one step apart, so r is not from stale history."""
    bridge.read_state()
    bridge.step(DT)
    return bridge.read_state()


def steering_scale(bridge, train_steer_max, match=True):
    """Factor from policy steer to bridge steer that keeps the trained road-wheel angle."""
    if not match:
        return 1.0
    if bridge.delta_source != "measured":
        raise SystemExit("The car's full-lock angle was not measured, so steering cannot be "
                         "matched. Fix the measurement or pass --no-match-steer-angle.")
    scale = train_steer_max / bridge.max_wheel_angle
    if not 0.5 <= scale <= 2.0:  # also rejects NaN
        raise SystemExit(f"steering scale {scale:.3f} is not usable (0.5 to 2.0); check the car, "
                         "the measurement and --train-steer-max")
    print(f"steering scale {scale:.3f} (trained full lock {train_steer_max:.3f} rad, "
          f"car {bridge.max_wheel_angle:.3f} rad)")
    if not 0.7 <= scale <= 1.4:
        print("WARNING: steering scale is outside 0.7-1.4; check the car and the measurement")
    return scale


def trained_steer_max(policy_path, flag=None, live=False):
    """Full-lock angle of the training car: --train-steer-max, else training.json, else 0.55."""
    recorded, path = None, None
    if policy_path:
        path = Path(policy_path).resolve().parent / "training.json"
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8-sig"))
                recorded = data.get("steer_max")
                if recorded is not None:
                    recorded = float(recorded)
                    if not 0.1 <= recorded <= 1.5:
                        raise ValueError(f"steer_max {recorded} rad is not plausible")
            except (OSError, ValueError, TypeError, AttributeError) as e:
                raise SystemExit(f"{path}: cannot use it ({e})")
    if flag is not None:
        if not 0.1 <= flag <= 1.5:  # also rejects NaN
            raise SystemExit(f"--train-steer-max {flag:g} is not plausible (0.1 to 1.5 rad)")
        value, source = flag, "--train-steer-max"
        if recorded is not None and abs(flag - recorded) > 1e-3:
            print(f"WARNING: --train-steer-max {flag:g} differs from {recorded:g} in {path}; "
                  "using the flag")
    elif recorded is not None:
        value, source = recorded, str(path)
    elif live:
        raise SystemExit("Not starting a live run: the steering limit is unknown. Put training.json "
                         "beside the policy or pass --train-steer-max (0.55 for the project's car).")
    else:
        value, source = float(SIM_STEER_MAX), "built-in default, no steer_max in a training.json"
        print("WARNING: using the built-in steering limit; a live run would be refused")
    print(f"trained full lock {value:.3f} rad (from {source})")
    return value


def warn_cap(cap_kmh):
    if not math.isfinite(cap_kmh):
        raise SystemExit("--speed-cap must be a number")
    if 0 < cap_kmh <= DEFAULT_CAP_KMH:
        return
    what = "DISABLED" if cap_kmh <= 0 else f"RAISED to {cap_kmh:g} km/h"
    print("!" * 72 + f"\nWARNING: speed cap {what}. First live drives are meant to run at "
          f"{DEFAULT_CAP_KMH:g} km/h:\nin the simulator the cap is what stops run3a spinning "
          "with 100-125 ms of delay.\n" + "!" * 72)


def finite(text):
    value = float(text)
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"{text} is not a finite number")
    return value


def positive(text):
    value = finite(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"{text} must be above 0")
    return value


def parse_args(argv=None):
    """Returns (args, backend module or None). The backend adds its own options."""
    argv = list(sys.argv[1:] if argv is None else argv)
    first = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    first.add_argument("--backend")
    first.add_argument("--backend-dir")
    first.add_argument("--dry-run", action="store_true")
    known = first.parse_known_args(argv)[0]
    backend = None
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    if known.backend_dir:
        sys.path.append(os.path.abspath(known.backend_dir))
    if known.backend and not known.dry_run:
        backend = importlib.import_module(known.backend)
        backend.add_arguments(ap)
    who = ap.add_mutually_exclusive_group(required=True)
    who.add_argument("--policy", help="trained PPO .zip (only load files you trust)")
    who.add_argument("--baseline", action="store_true", help="drive with the project's Baseline")
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--track", help="Track JSON (closed loop)")
    what.add_argument("--random-track", type=int, metavar="SEED")
    ap.add_argument("--dry-run", action="store_true", help="fake bridge, no game")
    ap.add_argument("--backend", help="backend module, e.g. beamng_bridge")
    ap.add_argument("--backend-dir", help="folder holding the backend, if not beamng-bridge")
    ap.add_argument("--place-at-car", action="store_true",
                    help="move the track so its start is where the car is (flat maps only)")
    ap.add_argument("--manual-start", action="store_true",
                    help="after the car spawns, drive it to the track, then press Enter")
    ap.add_argument("--speed-cap", type=finite, default=DEFAULT_CAP_KMH, help="km/h; 0 disables")
    ap.add_argument("--laps", type=int, default=1, help="0 = until another stop reason")
    ap.add_argument("--max-time", type=positive, default=300.0, help="simulation seconds")
    ap.add_argument("--off-margin", type=finite, default=0.0,
                    help="metres the car's centre may pass the road edge")
    ap.add_argument("--match-steer-angle", action=argparse.BooleanOptionalAction, default=True,
                    help="scale steering to the trained road-wheel angle (default: on)")
    ap.add_argument("--train-steer-max", type=finite,
                    help="full-lock angle (rad) of the training car (default: training.json "
                         "beside the policy, else 0.55)")
    ap.add_argument("--lat-g", type=positive, default=0.5, help="--baseline cornering limit")
    ap.add_argument("--brake-g", type=positive, default=0.3, help="--baseline braking limit")
    ap.add_argument("--log", default="drive_log.csv")
    ap.add_argument("--project")
    ap.add_argument("--bridge")
    a = ap.parse_args(argv)
    if not a.dry_run and not a.backend:
        ap.error("--backend is required without --dry-run")
    return a, backend


def main(argv=None):
    a, backend = parse_args(argv)
    warn_cap(a.speed_cap)
    train_steer_max = trained_steer_max(a.policy, a.train_steer_max, live=not a.dry_run)
    track = (load_track(a.track) if a.track
             else Track.random(np.random.default_rng(a.random_track)))

    model = None
    if a.policy:  # load before touching the game, so a bad file costs nothing
        from stable_baselines3 import PPO
        model = PPO.load(a.policy, device="cpu")
        if model.observation_space.shape != (OBS_DIM,):
            raise SystemExit(f"model expects {model.observation_space.shape}, env.py gives "
                             f"({OBS_DIM},): model and project do not match")

    interrupted = []

    def on_signal(signum, frame):
        if interrupted:
            raise KeyboardInterrupt  # second time: stop waiting on whatever is stuck
        interrupted.append(signum)
        print("\nstopping...")

    bridge = (FakeBridge(*track.points[0], track.heading[0]) if a.dry_run
              else backend.open_bridge(a))
    started = False
    try:
        status, detail = bridge.spawn_car()
        print(f"car: {status} {detail}")
        if a.manual_start and not a.dry_run:  # before prepare(), so the game is not paused yet
            input("Drive to the track, face along it, STOP, then press Enter here...")
        bridge_core.prepare(bridge)
        s = fresh_state(bridge)
        if a.place_at_car:
            track = place_track(track, s["x"], s["y"], s["psi"])
        builder = ObsBuilder(track)
        builder(s, np.zeros(2))
        if abs(builder.e) > track.half_width or abs(builder.heading_error) > 0.8:
            raise SystemExit(f"Car is not on the track start: offset {builder.e:.1f} m "
                             f"(half width {track.half_width:.1f}), heading error "
                             f"{math.degrees(builder.heading_error):.0f} deg. "
                             "Use --manual-start or --place-at-car.")
        builder.located = False

        if model:
            def policy(obs):
                return model.predict(obs, deterministic=True)[0]
        else:
            baseline = Baseline(builder.env, a.lat_g, a.brake_g)

            def policy(obs):
                return baseline.act()[0]

        steer_scale = steering_scale(bridge, train_steer_max, a.match_steer_angle)
        print(f"track {track.length:.0f} m, half width {track.half_width:.2f} m, "
              f"speed cap {a.speed_cap:g} km/h\n"
              f"stepping: {'deterministic' if bridge.deterministic else 'REAL TIME'}; "
              f"wheel angle: {bridge.delta_source} (max {bridge.max_wheel_angle:.3f} rad)")
        if not a.dry_run:
            input("Press Enter to start (Ctrl+C brakes and stops)...")

        for sig in ("SIGINT", "SIGTERM", "SIGBREAK"):
            if hasattr(signal, sig):
                signal.signal(getattr(signal, sig), on_signal)
        started = True
        result = drive(bridge, builder, policy, a.log, a.speed_cap, a.laps, a.max_time,
                       a.off_margin, steer_scale, realtime=not a.dry_run,
                       stop_requested=lambda: bool(interrupted))
        print_summary(result, a.log)
        return result
    finally:
        if not started and not a.dry_run:  # drive() does its own stop
            if not full_stop(bridge):
                print(NOT_STOPPED)
        try:
            bridge.close()  # the game keeps running
        except Exception as e:
            print(f"close: {e!r}", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        raise SystemExit("Stopped by you.")
