"""Fitted cars. data/example_SYNTHETIC_*.json are real calibrate.py output from fake cars."""
import copy
import json
import os
import subprocess
import sys

import numpy as np
import pytest

import car as C
import evaluate
from env import DT, SUBSTEPS, RaceVecEnv
from helpers import circle, make_env
from vehicle import PARAMS, VehicleBatch, sample_params, tyre_holds

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIT = os.path.join(ROOT, "tests", "data", "example_SYNTHETIC_with_delay.json")
POOR = os.path.join(ROOT, "tests", "data", "example_SYNTHETIC_poor_fit.json")


def load():
    return C.load_car(FIT, allow_synthetic=True)


@pytest.fixture
def fit():
    """The good example as if it came from a real car."""
    with open(FIT) as f:
        d = json.load(f)
    del d["SYNTHETIC"]
    return d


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
    car = load()
    newer = {k: PARAMS[k] for k in C.NEWER}  # not in files from before these existed
    assert car["params"] == {**newer, **{k: tuple(v) for k, v in fit["PARAMS_suggested"].items()}}
    assert list(car["params"]) == list(PARAMS) and not car["poor_fit"]


def test_fitted_car_reaches_the_simulator():
    car = load()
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
    (broken(lambda p: p.update(brake_bias=[1.1, 0.1])), "brake_bias: range"),
    (broken(lambda p: p.update(roll_split=[0.97, 0.0])), "roll_split: range"),
    (lambda d: d.pop("PARAMS_suggested"), "PARAMS_suggested is missing"),
    (lambda d: d.pop("notes"), "no notes list"),
    (lambda d: d.pop("command_delay"), "used_s is missing"),
    (lambda d: d["command_delay"].pop("used_s"), "used_s is missing"),
    (lambda d: d["command_delay"]["used_s"].pop("brake"), "brake should be"),
    (lambda d: d["command_delay"]["used_s"].update(steer=30), "steer should be"),  # ms, not s
    (lambda d: d["command_delay"]["used_s"].update(steer=-0.01), "steer should be"),
    (lambda d: d["command_delay"]["used_s"].update(clutch=0.01), "unknown channel clutch"),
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


def test_poor_fit_needs_the_override(tmp_path):
    with open(POOR) as f:
        d = json.load(f)
    del d["SYNTHETIC"]
    path = save(tmp_path, d)
    with pytest.raises(C.CarError, match="POOR FIT.*vx off by"):
        C.load_car(path)
    assert C.load_car(path, allow_poor_fit=True)["poor_fit"]
    with pytest.raises(C.CarError, match="POOR FIT"):
        C.load_car(POOR, allow_synthetic=True)


@pytest.mark.parametrize("path", [FIT, POOR])
def test_synthetic_files_are_refused(path):
    with pytest.raises(C.CarError, match="SYNTHETIC"):
        C.load_car(path, allow_poor_fit=True)
    r = python("evaluate.py", "--car", path, "--allow-poor-fit")
    assert r.returncode == 1 and "SYNTHETIC" in r.stderr and "Traceback" not in r.stderr


# ---------- command delay ----------
def test_delay_spread_follows_how_well_it_was_measured(fit):
    assert load()["cmd_delay"] == {"steer": (0.03, pytest.approx(0.0102)), "brake": (0.03, pytest.approx(0.0228)),
                                   "throttle": (0.08, pytest.approx(0.011))}
    q = fit["command_delay"]
    q["by_channel"]["steer"].update(status="rough", sd=0.02)
    q["by_channel"]["brake"].update(status="cannot_tell", sd=0.1)
    q.update(status="partly_given", given_s={"throttle": 0.08})
    delay, status, bad = C._command_delay(fit)
    assert not bad and status == {"steer": "rough", "brake": "cannot_tell", "throttle": "given"}
    assert [delay[k][1] for k in C.CHANNELS] == pytest.approx([0.04, 0.06, 0.01])
    del q["by_channel"]  # absent when the log had too few command changes
    q.update(status="cannot_tell", given_s=None)
    assert set(C._command_delay(fit)[1].values()) == {"cannot_tell"}


def calibrate_rule(times, steer, pedal, lag):
    """delayed_commands() from calibrate.py (sha256 cc1a4d33f0f1...), for one evenly timed log."""
    side = np.where(pedal != 0, pedal, np.r_[pedal[0], pedal[:-1]])
    at = times[:, None] + (np.arange(SUBSTEPS) + 0.5) * DT / SUBSTEPS
    out = []
    for cmd, wait in ((steer, lag["steer"]), (pedal, np.where(side > 0, lag["throttle"], lag["brake"]))):
        te = np.maximum.accumulate(times + wait)
        out.append(cmd[np.clip(np.searchsorted(te, at + 1e-9, side="right") - 1, 0, len(te) - 1)])
    return np.stack(out, 2)  # step, substep, channel


@pytest.mark.parametrize("lag", [(0, 0, 0), (0.03, 0.03, 0.08), (0.05, 0.12, 0.02), (0.017, 0.2, 0.063), (0.31, 0.0, 0.3)])
def test_commands_reach_the_car_as_the_fitter_assumes(lag):
    lag = dict(zip(C.CHANNELS, lag))
    env = make_env([circle()], n=4, cmd_delay={k: (v, 0.0) for k, v in lag.items()})
    rng, n = np.random.default_rng(6), 120
    steer = rng.uniform(-1, 1, n)
    pedal = np.where(rng.random(n) < 0.7, rng.uniform(-1, 1, n), 0.0)  # with releases
    got = []
    for a in zip(steer, pedal):
        got.append(env._commands_in_force(np.tile(a, (4, 1)))[:, :, 2])
        env.steps += 1
    want = calibrate_rule(np.arange(n) * DT, steer, pedal, lag)
    np.testing.assert_array_equal(np.array(got)[8:], want[8:])  # before that, the start-up differs


def test_steering_starts_to_move_after_its_delay():
    env = make_env([circle()], n=1, cmd_delay={"steer": (0.07, 0), "brake": (0, 0), "throttle": (0, 0)})
    rate = env.car.p["steer_rate"][0]
    moved = []
    for _ in range(3):
        env.step_async(np.array([[1.0, 0.0]]))
        env.step_wait()
        moved.append(env.car.delta[0])
    assert moved[0] == 0 and moved[1] == pytest.approx(0.03 * rate) and moved[2] == pytest.approx(0.08 * rate)


def test_file_delay_replaces_the_built_in_lag():
    car = load()
    env = RaceVecEnv(n_envs=3000, tracks=[circle()], seed=1, **C.env_options(car))
    env.reset()
    assert not env.delay.any()
    for k, (centre, spread) in car["cmd_delay"].items():
        assert env.cmd_lag[k].min() == pytest.approx(centre - spread, abs=1e-3)
        assert env.cmd_lag[k].max() == pytest.approx(centre + spread, abs=1e-3)
    env = RaceVecEnv(n_envs=5, tracks=[circle()], seed=1, randomize=False, **C.env_options(car))
    env.reset()
    assert (env.cmd_lag["throttle"] == 0.08).all()


def test_reset_forgets_old_commands():
    env = make_env([circle()], n=2, cmd_delay={k: (0.1, 0) for k in C.CHANNELS})
    for _ in range(4):
        env.step_async(np.ones((2, 2)))
        env.step_wait()
    env._reset_envs(np.array([True, False]))
    out = env._commands_in_force(np.zeros((2, 2)))
    assert (out[:, :, 0] == 0).all() and (out[:, :, 1] == 1).all()


def test_constant_commands_per_substep_change_nothing():
    a, b = (VehicleBatch(50, sample_params(50, np.random.default_rng(1))) for _ in range(2))
    rng = np.random.default_rng(2)
    for _ in range(50):
        s, q = rng.uniform(-1, 1, (2, 50))
        a.step(s, q, DT)
        b.step(np.tile(s, (5, 1)), np.tile(q, (5, 1)), DT)
    for k in a.STATE:
        np.testing.assert_array_equal(getattr(a, k), getattr(b, k))


def test_startup_text_shows_both_delays_and_the_total():
    class Args:
        obs_delay_ms, obs_delay_spread_ms = 25.0, 25.0
    text = C.describe_delays(load(), Args)
    assert "throttle 80 +/- 11 ms" in text and "measurement delay: 25 +/- 25 ms" in text
    assert "throttle 105 ms (69 to 141)" in text
    Args.obs_delay_ms = Args.obs_delay_spread_ms = 0.0
    assert C.describe_delays(None, Args) == ""


def test_delay_mismatch_warning(tmp_path):
    car, model = load(), str(tmp_path / "final.zip")
    assert C.mismatch(model) is None
    assert "delays differ" in C.mismatch(model, None, (0.025, 0.0))  # older model, never saw a delay
    C.save_record(str(tmp_path), {}, car, FIT, obs_delay=(0.025, 0.025))
    assert C.mismatch(model, car, (0.025, 0.025)) is None
    assert "measurements 0 +/- 0 ms" in C.mismatch(model, car)
    other = copy.deepcopy(car)
    other["cmd_delay"]["steer"] = (0.06, 0.01)
    w = C.mismatch(model, other, (0.025, 0.025))
    assert "steer 60 +/- 10" in w and "parameters differ" not in w


def test_record_and_mismatch_warning(tmp_path, fit):
    car, model = load(), str(tmp_path / "m" / "final.zip")
    assert C._car_mismatch(model) is None  # old model without a record, built-in car: silent
    assert "no training.json" in C._car_mismatch(model, car)
    C.save_record(str(tmp_path / "m"), {"steps": 1}, car, FIT)
    r = C.read_record(model)
    assert r["steer_max"] == fit["PARAMS_suggested"]["steer_max"][0] and r["car"]["sha256"] == car["sha256"]
    assert C.load_car(str(tmp_path / "m" / "car.json"), allow_synthetic=True)["sha256"] == car["sha256"]
    assert C._car_mismatch(model, car) is None
    assert "trained on car 'example_SYNTHETIC_with_delay.json' but is running on 'built-in'" in C._car_mismatch(model)
    other = copy.deepcopy(car)
    other["params"]["mu"] = (0.9, 0.03)
    assert "1 parameters differ: mu" in C._car_mismatch(model, other)
    C.save_record(str(tmp_path / "n"), {}, resume=model)  # resumed on another car: history is kept
    n = C.read_record(str(tmp_path / "n" / "final.zip"))
    assert n["car"]["name"] == "built-in" and n["resumed_from"]["record"]["steer_max"] == r["steer_max"]


def test_evaluate_run_uses_the_car():
    slow = copy.deepcopy(load())
    slow["params"]["power"] = (2e4, 0.0)
    a, b = (evaluate.run([circle(150)], None, False, baseline="steady", options=C.env_options(c))[0] for c in (None, slow))
    assert np.isfinite([a, b]).all() and b > a + 1


def test_train_and_evaluate_command_lines(tmp_path, fit):
    """1,024 steps: enough to see that the files land next to the model."""
    good = save(tmp_path, fit)
    r = python(os.path.join(ROOT, "train.py"), "--steps", "1", "--envs", "8", "--tracks", "4", "--name", "t",
               "--car", good, "--obs-delay-ms", "25", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    folder = tmp_path / "models" / "t"
    assert {"final.zip", "training.json", "car.json"} <= {p.name for p in folder.iterdir()}
    rec = json.loads((folder / "training.json").read_text())
    assert rec["options"]["envs"] == 8 and rec["delays"]["measurement_s"] == [0.025, 0] and rec["code"]["commit"]
    ev = [os.path.join(ROOT, "evaluate.py"), "--model", str(folder / "final.zip"), "--tracks", "1"]
    out = python(*ev).stdout
    assert "trained on car" in out and "delays differ" in out
    assert "warning" not in python(*ev, "--car", good, "--obs-delay-ms", "25").stdout
    fit["notes"] = ["POOR FIT: test"]
    r = python(*ev, "--car", save(tmp_path, fit))
    assert r.returncode == 1 and "POOR FIT" in r.stderr and "Traceback" not in r.stderr


def test_wide_brake_and_roll_splits_are_clipped_not_refused(tmp_path, fit):
    fit["PARAMS_suggested"].update(brake_bias=[0.75, 0.36], roll_split=[0.75, 0.36])
    car = C.load_car(save(tmp_path, fit))
    p = sample_params(5000, np.random.default_rng(0), params=car["params"])
    assert p["brake_bias"].max() == 1.0 and p["roll_split"].max() == 0.95
    assert p["brake_bias"].min() == pytest.approx(0.48, abs=0.01)


def test_random_tyres_that_reverse_are_redrawn(tmp_path, fit):
    fit["PARAMS_suggested"].update(B=[12.0, 0.2], C=[2.0, 0.2], E=[0.8, 0.2])
    car = C.load_car(save(tmp_path, fit))  # the centre is fine, some corners are not
    p, raw = (sample_params(20000, np.random.default_rng(0), params=car["params"]) for _ in range(2))
    n, u = 20000, np.random.default_rng(0).uniform(-1, 1, (20000, 64))
    for k in ("B", "C", "E"):
        base, frac = car["params"][k]
        raw[k] = base * (1 + frac * u[:, list(PARAMS).index(k)])
    ok = tyre_holds(raw["B"], raw["C"], raw["E"])
    assert 0 < (~ok).sum() < n / 2 and tyre_holds(p["B"], p["C"], p["E"]).all()
    for k in ("B", "C", "E"):  # good cars are untouched, new ones stay within the range
        base, frac = car["params"][k]
        np.testing.assert_array_equal(p[k][ok], raw[k][ok])
        assert p[k].min() >= base * (1 - frac) and p[k].max() <= base * (1 + frac)
