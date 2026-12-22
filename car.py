"""Fitted cars (calibrate.py's output JSON) and the record saved next to each model.

A car is {"name", "sha256", "params": {name: (centre, fraction)}}, with params laid
out like vehicle.PARAMS. car=None everywhere means the built-in car.
"""
import datetime
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys

from vehicle import LIMITS, PARAMS

RECORD = "training.json"

# Sane limits for the whole range, centre * (1 +/- fraction). Deliberately wide: they
# catch wrong units and broken fits, not unusual cars.
SANE = {
    "mass": (400, 15000), "yaw_k2": (0.3, 10), "lf": (0.4, 5), "lr": (0.4, 5), "track": (0.8, 3),
    "cg_h": (0.1, 2), "mu": (0.2, 3), "B": (2, 40), "C": (1, 2.8), "load_sens": (0, 0.8),
    "power": (1e4, 2e6), "f_drive_max": (500, 1e5), "brake_g": (0.2, 4), "brake_bias": (0.2, 1),
    "cda": (0.1, 10), "crr": (0.001, 0.1), "roll_split": (0.05, 0.95), "susp_tau": (0.01, 1),
    "steer_max": (0.15, 1.3), "steer_rate": (0.1, 15), "E": (-3, 1), "fx_cap": (0.4, 0.99),
    "drive_front": (0, 1),
}


class CarError(ValueError):
    pass


def _number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _check(suggested):
    """Every problem with a PARAMS_suggested table, as readable lines."""
    if not isinstance(suggested, dict):
        return ["PARAMS_suggested is missing or not a table: is this calibrate.py's output?"]
    bad = [f"unknown parameter {k}" for k in suggested if k not in PARAMS]
    bad += [f"missing parameter {k}" for k in PARAMS if k not in suggested]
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
            good[k] = (lo, hi)
    if {"B", "C", "E"} <= good.keys():
        # at 90 degrees of slip the tyre must still push the right way
        ba = good["B"][1] * math.pi / 2
        ba -= good["E"][0] * (ba - math.atan(ba))
        if good["C"][1] * math.atan(ba) >= math.pi:
            bad.append("B, C and E together give a tyre whose side force reverses in a big slide")
    return bad


def load_car(path, allow_poor_fit=False):
    try:
        with open(path, "rb") as f:
            raw = f.read()
        d = json.loads(raw)
    except (OSError, ValueError) as err:
        raise CarError(f"cannot read car file {path}: {err}") from None
    if not isinstance(d, dict):
        raise CarError(f"car file {path}: not a calibrate.py result")
    bad = _check(d.get("PARAMS_suggested"))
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
            "notes": notes, "not_measured": guessed,
            "params": {k: tuple(map(float, d["PARAMS_suggested"][k])) for k in PARAMS}}


def add_car_arguments(ap):
    ap.add_argument("--car", metavar="FILE", help="use a fitted car: calibrate.py's output JSON")
    ap.add_argument("--allow-poor-fit", action="store_true", help="accept a car file marked POOR FIT")


def car_from_args(args):
    """The car asked for on the command line, or None. Stops the program on a bad file."""
    if not args.car:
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


def save_record(folder, options, car=None, car_path=None, resume=None):
    """Write training.json (and a copy of the car file) into a model's folder."""
    changed = _git("status", "--porcelain", "--untracked-files=no")
    params = params_of(car)
    record = {
        "started": datetime.datetime.now().isoformat(timespec="seconds"),
        "options": options,
        # drive.py's --train-steer-max: road-wheel angle (rad) that steer = 1 meant in training
        "steer_max": params["steer_max"][0],
        "car": {"name": car["name"], "sha256": car["sha256"], "poor_fit": car["poor_fit"],
                "notes": car["notes"], "not_measured": car["not_measured"]} if car else {"name": "built-in"},
        "params": {k: list(v) for k, v in params.items()},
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


def car_mismatch(model_path, car=None):
    """A warning if the model was trained on another car than this one, else None."""
    record = read_record(model_path)
    if record is None:
        # models from before training.json existed were all trained on the built-in car
        if car is None:
            return None
        return (f"warning: {model_path} has no {RECORD}, so it was probably trained on the built-in car, "
                f"not {car['name']}")
    trained, now = record.get("params", {}), params_of(car)
    diff = [k for k in {**trained, **now}
            if k not in trained or k not in now
            or any(not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) for a, b in zip(trained[k], now[k]))]
    if not diff:
        return None
    show = [f"{k} {trained[k][0]:.4g} -> {now[k][0]:.4g}" if k in trained and k in now else f"{k} (only in one)" for k in diff]
    return (f"warning: this model was trained on car '{record.get('car', {}).get('name', '?')}' but is running on "
            f"'{car['name'] if car else 'built-in'}'. {len(diff)} parameters differ: "
            + ", ".join(show[:6]) + (", ..." if len(show) > 6 else ""))
