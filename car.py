"""Fitted cars (calibrate.py's output JSON) and the record saved next to each model.

A car is {"name", "sha256", "params": {name: (centre, fraction)}, "cmd_delay": {channel:
(centre, spread) in s}, "drivetrain", ...}, with params laid out like vehicle.PARAMS. car=None
everywhere means the built-in car with its 0 or 50 ms control lag. "drivetrain" is optional
in the file: settings for drivetrain.py, or None for the simple power limit.
"""
import datetime
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys

from drivetrain import problems as drivetrain_problems
from vehicle import LIMITS, PARAMS, tyre_holds

RECORD = "training.json"
CHANNELS = ("steer", "brake", "throttle")
MAX_DELAY = 0.5  # s; calibrate.py never gives more

# Sane limits for the whole range, centre * (1 +/- fraction). Deliberately wide: they
# catch wrong units and broken fits, not unusual cars.
SANE = {
    "mass": (400, 15000), "yaw_k2": (0.3, 10), "lf": (0.4, 5), "lr": (0.4, 5), "track": (0.8, 3),
    "cg_h": (0.1, 2), "mu": (0.2, 3), "B": (2, 40), "C": (1, 2.8), "load_sens": (0, 0.8),
    "power": (1e4, 2e6), "f_drive_max": (500, 1e5), "brake_g": (0.2, 4), "brake_bias": (0.2, 1),
    "cda": (0.1, 10), "crr": (0.001, 0.1), "roll_split": (0.05, 0.95), "susp_tau": (0.01, 1),
    "steer_max": (0.15, 1.3), "steer_rate": (0.1, 15), "E": (-3, 1), "fx_cap": (0.4, 0.99),
    "drive_front": (0, 1), "steer_curve": (-0.45, 0.9), "steer_flex": (0, 0.01),
}
NEWER = ("steer_curve", "steer_flex")  # files from before these existed get the built-in value


class CarError(ValueError):
    pass


def _number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _check(suggested):
    """Every problem with a PARAMS_suggested table, as readable lines."""
    if not isinstance(suggested, dict):
        return ["PARAMS_suggested is missing or not a table: is this calibrate.py's output?"]
    bad = [f"unknown parameter {k}" for k in suggested if k not in PARAMS]
    bad += [f"missing parameter {k}" for k in PARAMS if k not in suggested and k not in NEWER]
    good = {}
    for k in PARAMS:
        if k not in suggested:
            continue
        v = suggested[k]
        if not (isinstance(v, (list, tuple)) and len(v) == 2 and all(map(_number, v))):
            bad.append(f"{k}: expected [centre, fraction] as two finite numbers, got {v!r}")
            continue
        centre, frac = v
        if not 0 <= frac < 1:
            bad.append(f"{k}: fraction {frac:g} is outside 0 to 1")
            continue
        lo, hi = sorted((centre * (1 - frac), centre * (1 + frac)))
        if k in LIMITS and centre <= LIMITS[k]:
            hi = min(hi, LIMITS[k])  # sampling clips here
        a, b = SANE[k]
        if lo < a - 1e-9 or hi > b + 1e-9:
            bad.append(f"{k}: range {lo:.4g} to {hi:.4g} is outside the sane limits {a:g} to {b:g}")
        else:
            good[k] = centre
    if {"B", "C", "E"} <= good.keys():
        # centre values only: sample_params() redraws random cars that fail this
        if not tyre_holds(good["B"], good["C"], good["E"]):
            bad.append("B, C and E together give a tyre whose side force reverses in a big slide")
    return bad


def _command_delay(d):
    """{channel: (centre, spread)}, {channel: status} and problems, from calibrate.py's command_delay."""
    q = d.get("command_delay")
    used = q.get("used_s") if isinstance(q, dict) else None
    if not isinstance(used, dict):
        return {}, {}, ["command_delay.used_s is missing: refit with the current calibrate.py"]
    bad = [f"command_delay: unknown channel {k}" for k in used if k not in CHANNELS]
    by = q.get("by_channel") if isinstance(q.get("by_channel"), dict) else {}
    given = CHANNELS if q.get("status") == "given" else tuple(q.get("given_s") or ())
    delay, status = {}, {}
    for k in CHANNELS:
        v = used.get(k)
        if not (_number(v) and 0 <= v <= MAX_DELAY):
            bad.append(f"command_delay.used_s: {k} should be 0 to {MAX_DELAY:g} seconds, got {v!r}")
            continue
        o = by.get(k) if isinstance(by.get(k), dict) else {}
        status[k] = "given" if k in given else o.get("status", "cannot_tell")
        two_sd = 2 * o["sd"] if _number(o.get("sd")) else 0.0
        # how far off it may be: at least one 10 ms physics step, and more the less the log could tell
        spread = {"given": 0.010, "measured": min(max(0.010, two_sd), 0.025),
                  "rough": min(max(0.025, two_sd), 0.050)}.get(status[k], 0.060)
        delay[k] = (float(v), spread)
    return delay, status, bad


def load_car(path, allow_poor_fit=False, allow_synthetic=False):
    """allow_synthetic is for the tests only: it has no command-line option on purpose."""
    try:
        with open(path, "rb") as f:
            raw = f.read()
        d = json.loads(raw)
    except (OSError, ValueError) as err:
        raise CarError(f"cannot read car file {path}: {err}") from None
    if not isinstance(d, dict):
        raise CarError(f"car file {path}: not a calibrate.py result")
    if "SYNTHETIC" in d and not allow_synthetic:
        raise CarError(f"car file {path} is SYNTHETIC, made from a fake car for tests: {d['SYNTHETIC']}")
    bad = _check(d.get("PARAMS_suggested"))
    delay, delay_status, delay_bad = _command_delay(d)
    bad += delay_bad
    drivetrain = d.get("drivetrain")
    if drivetrain is not None:
        bad += drivetrain_problems(drivetrain)
    if bad:
        raise CarError(f"car file {path} cannot be used:\n  " + "\n  ".join(bad))
    notes = d.get("notes")
    if not isinstance(notes, list):
        raise CarError(f"car file {path}: no notes list, so a POOR FIT could go unseen")
    notes = [str(n) for n in notes]
    poor = [n for n in notes if "POOR FIT" in n.upper()]
    if poor and not allow_poor_fit:
        raise CarError(f"car file {path}: {poor[0]}\n  Use --allow-poor-fit only if you accept a car "
                       "that does not match the log.")
    details = d.get("parameters") if isinstance(d.get("parameters"), dict) else {}
    guessed = [k for k, o in details.items() if isinstance(o, dict) and o.get("status") == "not_identified"]
    return {"name": os.path.basename(path), "sha256": hashlib.sha256(raw).hexdigest(), "poor_fit": bool(poor),
            "notes": notes, "not_measured": guessed, "cmd_delay": delay, "cmd_delay_status": delay_status,
            "drivetrain": drivetrain,
            "params": {k: tuple(map(float, d["PARAMS_suggested"].get(k, PARAMS[k]))) for k in PARAMS}}


def add_car_arguments(ap):
    ap.add_argument("--car", metavar="FILE", help="use a fitted car: calibrate.py's output JSON")
    ap.add_argument("--allow-poor-fit", action="store_true", help="accept a car file marked POOR FIT")
    ap.add_argument("--obs-delay-ms", type=float, default=0.0,
                    help="measurement delay, on top of the command delay (from --car, or the built-in 0 or 50 ms)")
    ap.add_argument("--obs-delay-spread-ms", type=float, default=0.0,
                    help="each episode draws obs-delay +/- this (never below 0)")


def env_options(car=None, args=None):
    """RaceVecEnv keywords for a car and the delay options."""
    kw = {"car_params": car["params"], "cmd_delay": car["cmd_delay"], "drivetrain": car.get("drivetrain")} if car else {}
    if args:
        kw.update(obs_delay=args.obs_delay_ms / 1000, obs_delay_spread=args.obs_delay_spread_ms / 1000)
    return kw


def describe_delays(car, args):
    """Both delays and their sum, so that nobody counts one twice. Empty if neither is set."""
    c, s = args.obs_delay_ms, args.obs_delay_spread_ms
    if not car and c + s <= 0:
        return ""
    cmd = {k: (1e3 * a, 1e3 * b) for k, (a, b) in car["cmd_delay"].items()} if car else {"commands": (25, 25)}
    text = ", ".join(f"{k} {a:.0f} +/- {b:.0f} ms" for k, (a, b) in cmd.items())
    src = ("from the car file; replaces the built-in 0 or 50 ms; " + ", ".join(
        f"{k} {v}" for k, v in car["cmd_delay_status"].items())) if car else "built-in: 0 or 50 ms, nothing between"
    total = ", ".join(f"{k} {a + c:.0f} ms ({max(a - b, 0) + max(c - s, 0):.0f} to {a + b + c + s:.0f})"
                      for k, (a, b) in cmd.items())
    return (f"command delay:     {text} ({src})\n"
            f"measurement delay: {c:g} +/- {s:g} ms (--obs-delay-ms)\n"
            f"total:             {total}\n"
            "Spreads on the command delay apply only when cars are randomised.")


def car_from_args(args):
    """The car asked for on the command line, or None. Stops the program on a bad file."""
    if not args.car:
        if text := describe_delays(None, args):
            print(text)
        return None
    try:
        car = load_car(args.car, args.allow_poor_fit)
    except CarError as err:
        raise SystemExit(f"error: {err}") from None
    print(f"car: {car['name']} (sha256 {car['sha256'][:12]})")
    for n in car["notes"]:
        print("  note from the fit:", n)
    if car["not_measured"]:
        print("  not measured, held at the built-in value:", ", ".join(car["not_measured"]))
    print("  drive:", f"engine and {len(car['drivetrain']['gearbox']['ratios'])} gears from the car file"
          if car["drivetrain"] else "simple power limit, no gears")
    print(describe_delays(car, args))
    return car


# ---------- what a model was trained on ----------
def params_of(car):
    return car["params"] if car else PARAMS


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=os.path.dirname(os.path.abspath(__file__)), text=True,
                              capture_output=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _delays(car, obs_delay):
    return {"command_s": {k: list(v) for k, v in car["cmd_delay"].items()} if car else "0 or 0.05",
            "measurement_s": [float(v) for v in obs_delay]}


def save_record(folder, options, car=None, car_path=None, resume=None, obs_delay=(0.0, 0.0)):
    """Write training.json (and a copy of the car file) into a model's folder."""
    changed = _git("status", "--porcelain", "--untracked-files=no")
    params = params_of(car)
    record = {
        "started": datetime.datetime.now().isoformat(timespec="seconds"),
        "options": options,
        # drive.py's --train-steer-max: road-wheel angle (rad) that steer = 1 meant in training
        "steer_max": params["steer_max"][0],
        "car": {"name": car["name"], "sha256": car["sha256"], "poor_fit": car["poor_fit"],
                "notes": car["notes"], "not_measured": car["not_measured"],
                "cmd_delay_status": car["cmd_delay_status"]} if car else {"name": "built-in"},
        "params": {k: list(v) for k, v in params.items()},
        "drivetrain": car.get("drivetrain") if car else None,
        # (centre, spread); a measurement delay comes on top of the command delay
        "delays": _delays(car, obs_delay),
        "code": {"commit": _git("rev-parse", "HEAD"), "uncommitted_changes": None if changed is None else bool(changed)},
        "python": sys.version.split()[0],
    }
    if resume:
        record["resumed_from"] = {"model": resume, "record": read_record(resume)}
    os.makedirs(folder, exist_ok=True)
    copy = os.path.join(folder, "car.json")
    if car:
        if os.path.abspath(car_path) != os.path.abspath(copy):
            shutil.copyfile(car_path, copy)
    elif os.path.exists(copy):
        os.remove(copy)  # left by an earlier run of the same name, which this one replaces
    with open(os.path.join(folder, RECORD), "w", encoding="utf-8") as f:
        json.dump(record, f, indent=1)
    return record


def read_record(model_path):
    """The training record beside a model file, or None (older models have none)."""
    try:
        with open(os.path.join(os.path.dirname(model_path), RECORD), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def mismatch(model_path, car=None, obs_delay=(0.0, 0.0)):
    """A warning if the model was trained on another car or with other delays, else None."""
    found = [w for w in (_car_mismatch(model_path, car), _delay_mismatch(model_path, car, obs_delay)) if w]
    return "\n".join(found) or None


def _delay_mismatch(model_path, car, obs_delay):
    record = read_record(model_path)
    trained = (record or {}).get("delays") or _delays(None, (0.0, 0.0))
    now = _delays(car, obs_delay)
    if trained == now:
        return None

    def text(d):
        c = d["command_s"]
        c = "0 or 50 ms" if isinstance(c, str) else ", ".join(f"{k} {1e3*a:.0f} +/- {1e3*b:.0f}" for k, (a, b) in c.items()) + " ms"
        return f"commands {c}; measurements {1e3*d['measurement_s'][0]:.0f} +/- {1e3*d['measurement_s'][1]:.0f} ms"
    return (f"warning: delays differ from training{'' if record else ' (assumed: this model has no record)'}.\n"
            f"  trained: {text(trained)}\n  now:     {text(now)}")


def _car_mismatch(model_path, car=None):
    record = read_record(model_path)
    if record is None:
        # models from before training.json existed were all trained on the built-in car
        if car is None:
            return None
        return (f"warning: {model_path} has no {RECORD}, so it was probably trained on the built-in car, "
                f"not {car['name']}")
    trained, now = record.get("params", {}), params_of(car)
    trained = {**{k: PARAMS[k] for k in NEWER}, **trained}  # older records: these did not exist, so were off
    diff = [k for k in {**trained, **now}
            if k not in trained or k not in now
            or any(not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) for a, b in zip(trained[k], now[k]))]
    if record.get("drivetrain") != (car.get("drivetrain") if car else None):
        diff.append("drivetrain")
    if not diff:
        return None
    show = [f"{k} {trained[k][0]:.4g} -> {now[k][0]:.4g}" if k in trained and k in now else f"{k} (engine and gears)" if k == "drivetrain" else f"{k} (only in one)" for k in diff]
    return (f"warning: this model was trained on car '{record.get('car', {}).get('name', '?')}' but is running on "
            f"'{car['name'] if car else 'built-in'}'. {len(diff)} parameters differ: "
            + ", ".join(show[:6]) + (", ..." if len(show) > 6 else ""))
