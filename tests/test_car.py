"""Fitted cars. data/synthetic_fit.json is real calibrate.py output from its synthetic log."""
import copy
import json
import os
import subprocess
import sys

import numpy as np
import pytest

import car as C
import evaluate
from env import RaceVecEnv
from helpers import circle
from vehicle import PARAMS, sample_params

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIT = os.path.join(ROOT, "tests", "data", "synthetic_fit.json")


@pytest.fixture
def fit():
    with open(FIT) as f:
        return json.load(f)


def save(tmp_path, d):
    p = tmp_path / "fit.json"
    p.write_text(json.dumps(d))
    return str(p)


def python(*args, cwd=ROOT):
    return subprocess.run([sys.executable, *args], cwd=cwd, capture_output=True, text=True, timeout=100)


def test_every_parameter_has_sane_limits_and_the_built_in_car_passes():
    assert C.SANE.keys() == PARAMS.keys()
    assert C._check({k: list(v) for k, v in PARAMS.items()}) == []


def test_real_fit_loads(fit):
    car = C.load_car(FIT)
    assert car["params"] == {k: tuple(v) for k, v in fit["PARAMS_suggested"].items()}
    assert list(car["params"]) == list(PARAMS) and not car["poor_fit"]


def test_fitted_car_reaches_the_simulator():
    car = C.load_car(FIT)
    env = RaceVecEnv(n_envs=500, tracks=[circle()], seed=1, car_params=car["params"])
    env.reset()
    for k, (centre, frac) in car["params"].items():
        v = env.car.p[k]
        assert v.min() >= centre * (1 - frac) - 1e-9 and v.max() <= centre * (1 + frac) + 1e-9, k
        assert np.ptp(v) > centre * frac or frac == 0, k
    env = RaceVecEnv(n_envs=1, tracks=[circle()], randomize=False, car_params=car["params"])
    assert env.car.p["mass"][0] == car["params"]["mass"][0]


def test_built_in_values_as_a_car_change_nothing():
    a, b = (sample_params(50, np.random.default_rng(1), params=p) for p in (None, dict(reversed(PARAMS.items()))))
    for k in PARAMS:
        np.testing.assert_array_equal(a[k], b[k])


def broken(change):
    def f(d):
        change(d["PARAMS_suggested"])
    return f


@pytest.mark.parametrize("change, message", [
    (broken(lambda p: p.pop("mu")), "missing parameter mu"),
    (broken(lambda p: p.update(grip=[1, 0.1])), "unknown parameter grip"),
    (broken(lambda p: p.update(mass=[1.45, 0.05])), "mass: range"),          # tonnes, not kg
    (broken(lambda p: p.update(steer_max=[31.5, 0.1])), "steer_max: range"),  # degrees, not radians
    (broken(lambda p: p.update(mu=[0.3, 0.9])), "mu: range"),                # only the far end is silly
    (broken(lambda p: p.update(E=[1.2, 0.0])), "E: range"),
    (broken(lambda p: p.update(mu=[float("nan"), 0.1])), "two finite numbers"),
    (broken(lambda p: p.update(mu=["1", 0.1])), "two finite numbers"),
    (broken(lambda p: p.update(mu=1.0)), "two finite numbers"),
    (broken(lambda p: p.update(mu=[1.0, True])), "two finite numbers"),
    (broken(lambda p: p.update(mu=[1.0, 1.0])), "fraction 1"),
    (broken(lambda p: p.update(mu=[1.0, -0.1])), "fraction -0.1"),
    (broken(lambda p: p.update(C=[2.7, 0.0], E=[-2.0, 0.0])), "side force reverses"),
    (lambda d: d.pop("PARAMS_suggested"), "PARAMS_suggested is missing"),
    (lambda d: d.pop("notes"), "no notes list"),
])
def test_bad_files_are_refused_even_with_the_override(tmp_path, fit, change, message):
    change(fit)
    path = save(tmp_path, fit)
    for allow in (False, True):
        with pytest.raises(C.CarError, match=message):
            C.load_car(path, allow_poor_fit=allow)


def test_all_problems_are_listed_at_once(tmp_path, fit):
    fit["PARAMS_suggested"].pop("mu")
    fit["PARAMS_suggested"]["mass"] = [1.45, 0.05]
    with pytest.raises(C.CarError, match="(?s)missing parameter mu.*mass: range"):
        C.load_car(save(tmp_path, fit))


def test_unreadable_files(tmp_path):
    (tmp_path / "x.json").write_text("{not json")
    (tmp_path / "list.json").write_text("[]")
    for name in ("x.json", "missing.json", "list.json"):
        with pytest.raises(C.CarError):
            C.load_car(str(tmp_path / name))


def test_poor_fit_needs_the_override(tmp_path, fit):
    fit["notes"].insert(0, "POOR FIT: the model cannot reproduce this log (vx off by 1.20 RMS)")
    path = save(tmp_path, fit)
    with pytest.raises(C.CarError, match="POOR FIT.*vx off by"):
        C.load_car(path)
    assert C.load_car(path, allow_poor_fit=True)["poor_fit"]


def test_record_and_mismatch_warning(tmp_path, fit):
    car, model = C.load_car(FIT), str(tmp_path / "m" / "final.zip")
    assert C.car_mismatch(model) is None  # old model without a record, built-in car: silent
    assert "no training.json" in C.car_mismatch(model, car)
    C.save_record(str(tmp_path / "m"), {"steps": 1}, car, FIT)
    r = C.read_record(model)
    assert r["steer_max"] == fit["PARAMS_suggested"]["steer_max"][0] and r["car"]["sha256"] == car["sha256"]
    assert C.load_car(str(tmp_path / "m" / "car.json"))["sha256"] == car["sha256"]
    assert C.car_mismatch(model, car) is None
    assert "trained on car 'synthetic_fit.json' but is running on 'built-in'" in C.car_mismatch(model)
    other = copy.deepcopy(car)
    other["params"]["mu"] = (0.9, 0.03)
    assert "1 parameters differ: mu" in C.car_mismatch(model, other)
    C.save_record(str(tmp_path / "n"), {}, resume=model)  # resumed on another car: history is kept
    n = C.read_record(str(tmp_path / "n" / "final.zip"))
    assert n["car"]["name"] == "built-in" and n["resumed_from"]["record"]["steer_max"] == r["steer_max"]


def test_evaluate_run_uses_the_car():
    slow = copy.deepcopy(C.load_car(FIT))
    slow["params"]["power"] = (2e4, 0.0)
    a, b = (evaluate.run([circle(150)], None, False, baseline="steady", car=c)[0] for c in (None, slow))
    assert np.isfinite([a, b]).all() and b > a + 1


def test_train_and_evaluate_command_lines(tmp_path, fit):
    """1,024 steps: enough to see that the files land next to the model."""
    r = python(os.path.join(ROOT, "train.py"), "--steps", "1", "--envs", "8", "--tracks", "4", "--name", "t",
               "--car", FIT, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    folder = tmp_path / "models" / "t"
    assert {"final.zip", "training.json", "car.json"} <= {p.name for p in folder.iterdir()}
    rec = json.loads((folder / "training.json").read_text())
    assert rec["options"]["envs"] == 8 and rec["options"]["narrow_tight"] == 0 and rec["code"]["commit"]
    ev = [os.path.join(ROOT, "evaluate.py"), "--model", str(folder / "final.zip"), "--tracks", "1"]
    assert "warning: this model was trained on car" in python(*ev).stdout
    assert "warning" not in python(*ev, "--car", FIT).stdout
    fit["notes"] = ["POOR FIT: test"]
    r = python(*ev, "--car", save(tmp_path, fit))
    assert r.returncode == 1 and "POOR FIT" in r.stderr and "Traceback" not in r.stderr
