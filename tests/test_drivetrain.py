"""Engine and gears, and steering that is not proportional. The car here is invented."""
import copy
import json

import numpy as np
import pytest

import car as C
from drivetrain import SPREAD, Drivetrain, problems
from env import RaceVecEnv
from helpers import circle
from test_car import FIT, fit, save  # noqa: F401 (fit is a fixture)
from vehicle import PARAMS, VehicleBatch, sample_params, steer_for

DT = 0.05
RPMS = [0, 1000, 2000, 4000, 6000, 7000]
RATIO = [0, 0.5, 0.8, 0.95, 1.0, 1.05, 1.5, 3]
MADE_UP = {
    "engine": {"rpm": RPMS, "torque": [0, 180, 300, 300, 240, 100], "torque_no_boost": [0, 120, 160, 180, 150, 60],
               "drag": [10, 12, 15, 20, 30, 35], "closed_throttle_drag": 20, "throttle": [0, 0.5, 1],
               "load": [[0, 0.7, 1]] * 6, "inertia": 0.2, "idle_rpm": 800, "idle_gain": 0.03, "idle_load_max": 0.5,
               "max_rpm": 6500, "throttle_rate": [15, 30]},
    "turbo": {"rotor": [0, 1], "boost": [0, 1], "flow_rpm": [0, 6000], "spin_up": [0, 6], "flow_min": 0.1,
              "flow_rate": 2, "friction": 0.2, "back_pressure": 0.1},
    "converter": {"speed_ratio": RATIO, "capacity": [0.0035, 0.003, 0.0025, 0.0015, 0, -0.0015, -0.003, -0.0035],
                  "torque_ratio": [2, 1.5, 1.1, 1, 1, 1, 1, 1], "lock_torque": 500, "lock_stiffness": 15,
                  "lock_rpm": [1400, 1700], "lock_throttle": [0, 1], "lock_share": [1, 0.8], "lock_shifting": 0.5,
                  "lock_brake": 0.2, "lock_rate": [5, 10]},
    "gearbox": {"ratios": [4, 2.5, 1.6, 1.1, 0.8], "final_drive": 3.5, "wheel_radius": 0.32, "efficiency": 0.95,
                "input_drag": [1.5, 0.001], "output_drag": [12, 0.04], "wheel_inertia": 3,
                "up_rpm": [2000] * 5, "up_rpm_max": [6000] * 5, "down_rpm": [0] + [1200] * 4,
                "down_rpm_max": [0, 2800, 3200, 3600, 3800], "shift_time": [0.5, 0.25], "shift_efficiency": 0.8,
                "shift_throttle": 0.5, "shift_pause": 0.5, "min_rpm": 900},
    "demand": {"gain": 1.3, "low": 0.2, "rise": 2, "fall": 0.2, "tip_in": 0.4, "tip_in_step": 0.2, "hold_time": 2,
               "hold_brake": 0.25, "steady_rate": 2, "steady_band": 0.05},
    "spread": {"torque": 0.05, "turbo_lag": 0.2, "shift_rpm": 0.05},
}


def make(n=1, vx=0.0, seed=None):
    rng = None if seed is None else np.random.default_rng(seed)
    c = VehicleBatch(n, sample_params(n, rng, seed is not None), copy.deepcopy(MADE_UP))
    c.vx[:] = vx
    c.drive.reset(np.ones(n, bool), c.vx, rng)
    return c


def drive(c, steer, pedal, steps, **kw):
    for _ in range(steps):
        c.step(np.full(c.n, float(steer)), np.full(c.n, float(pedal)), DT, **kw)
    return c


# ---------- engine and gears ----------
def test_pulls_away_and_shifts_up_one_gear_at_a_time():
    c, gears, rpm = make(), [], []
    for _ in range(500):
        drive(c, 0, 1, 1)
        gears.append(c.drive.gear[0])
        rpm.append(c.drive.rpm[0])
    assert c.vx[0] > 30 and gears[-1] >= 3
    assert set(np.diff(gears)) == {0, 1}
    assert 800 < min(rpm) and max(rpm) < 6700


def test_shifts_earlier_when_driven_gently():
    def speed_of_first_upshift(pedal):
        c = make()
        for _ in range(400):
            if c.drive.gear[0] > 0:
                return c.vx[0]
            drive(c, 0, pedal, 1)
        pytest.fail(f"no upshift within 20 s at {pedal:.0%} throttle")
    assert speed_of_first_upshift(0.4) < 0.6 * speed_of_first_upshift(1.0)


def test_stands_still_on_the_brake_with_the_engine_idling():
    c = drive(make(), 0, -1, 100)
    assert abs(c.vx[0]) < 0.05 and c.drive.rpm[0] == pytest.approx(800, abs=150) and c.drive.gear[0] == 0


def test_creeps_at_idle_but_stays_slow():
    assert 0.3 < drive(make(), 0, 0, 400).vx[0] < 4


def test_lifting_off_brakes_with_the_engine():
    geared, simple = make(vx=20), VehicleBatch(1, sample_params(1))
    simple.vx[:] = 20
    drive(geared, 0, 0, 20)
    drive(simple, 0, 0, 20)
    assert geared.vx[0] < simple.vx[0] - 0.1 and geared.drive.lock_nm[0] < 0


def test_flooring_it_shifts_down():
    c = drive(make(vx=17), 0, 0.12, 100)
    before = c.drive.gear[0]
    drive(c, 0, 1, 30)
    assert before >= 3 and c.drive.gear[0] < before


def test_turbo_takes_time_to_build_up():
    d = Drivetrain(1, MADE_UP, np.array([1500.0]))
    v, one, off = np.full(1, 6.0), np.ones(1), np.zeros(1)
    d.reset(np.ones(1, bool), v)
    f = [d.force(one, off, v, 0.025)[0] for _ in range(120)]
    assert d.rotor[0] == 1 and f[-1] > 1.3 * f[15] > 0


def test_step_size_hardly_matters():
    a, b = drive(make(), 0, 1, 160), drive(make(), 0, 1, 160, substeps=50)
    assert a.x[0] == pytest.approx(b.x[0], rel=0.01) and a.drive.gear[0] == b.drive.gear[0]


def test_cars_do_not_affect_each_other():
    n, rng = 6, np.random.default_rng(5)
    acts = rng.uniform(-1, 1, (80, n, 2))
    batch = make(n, vx=np.linspace(0, 30, n), seed=6)
    parts = []
    for i in range(n):
        one = VehicleBatch(1, {k: v[i:i + 1].copy() for k, v in batch.p.items()}, MADE_UP)
        one.vx[:] = batch.vx[i]
        for k in Drivetrain.STATE + ("gear",):
            getattr(one.drive, k)[:] = getattr(batch.drive, k)[i]
        for k in SPREAD:
            one.drive.k[k][:] = batch.drive.k[k][i]
        parts.append(one)
    for a in acts:
        batch.step(a[:, 0], a[:, 1], DT)
        for i, one in enumerate(parts):
            one.step(a[i:i + 1, 0], a[i:i + 1, 1], DT)
    np.testing.assert_allclose([o.x[0] for o in parts], batch.x, atol=1e-8)


def test_extreme_states_and_inputs_stay_finite():
    n, rng = 1000, np.random.default_rng(7)
    c = make(n, vx=rng.uniform(0, 80, n), seed=8)
    c.vy[:], c.r[:] = rng.uniform(-30, 30, n), rng.uniform(-10, 10, n)
    for _ in range(300):
        c.step(rng.choice([-1e6, -1, 0, 1, 1e6], n), rng.choice([-1e6, -1, 0, 1, 1e6], n), DT)
    for k in c.STATE:
        assert np.isfinite(getattr(c, k)).all(), k
    for k in Drivetrain.STATE:
        assert np.isfinite(getattr(c.drive, k)).all(), k
    assert np.hypot(c.vx, c.vy).max() < 150 and c.drive.rpm.max() < 40000


def test_commands_per_substep():
    a, b, c = make(vx=8), make(vx=8), make(vx=8)
    for i in range(60):
        p = np.full(1, 0.3 + 0.7 * (i % 7 > 3))
        a.step(np.zeros(1), p, DT)
        b.step(np.zeros((5, 1)), np.tile(p, (5, 1)), DT)
        c.step(np.zeros((5, 1)), np.array([0, 0, 0, 1, 1.0])[:, None] * p, DT)  # arrives late in each step
    assert a.x[0] == pytest.approx(b.x[0], abs=1e-9)
    assert c.vx[0] < b.vx[0]


# ---------- in the training environment ----------
def test_environment_resets_gears_and_draws_random_cars():
    env = RaceVecEnv(n_envs=2000, tracks=[circle()], seed=1, drivetrain=MADE_UP)
    env.reset()
    d = env.car.drive
    for k, s in MADE_UP["spread"].items():
        assert 1 - s <= d.k[k].min() < 1 - 0.9 * s and 1 + 0.9 * s < d.k[k].max() <= 1 + s
    fast, slow = env.car.vx > 20, env.car.vx < 2
    assert (d.gear[fast] > 0).all() and (d.gear[slow] == 0).all() and d.rpm.max() < 6500
    d.gear[:], d.rotor[:] = 4, 1.0
    first = np.arange(2000) < 10
    env.car.vx[:] = 0
    d.reset(first, env.car.vx)
    assert (d.gear[first] == 0).all() and (d.rotor[first] == 0).all() and (d.gear[~first] == 4).all()


def test_same_seed_same_run_with_gears():
    def go():
        env = RaceVecEnv(n_envs=16, n_tracks=4, seed=3, drivetrain=MADE_UP)
        env.reset()
        rng = np.random.default_rng(0)
        for _ in range(150):
            env.step_async(rng.uniform(-1, 1, (16, 2)))
            obs = env.step_wait()[0]
        return obs
    np.testing.assert_array_equal(go(), go())


# ---------- settings ----------
def test_the_made_up_settings_are_fine():
    assert problems(MADE_UP) == []


@pytest.mark.parametrize("change, message", [
    (lambda d: d.pop("turbo"), "turbo is missing"),
    (lambda d: d.update(clutch={}), "unknown section clutch"),
    (lambda d: d["engine"].pop("drag"), "engine.drag is missing"),
    (lambda d: d["engine"].update(color=1), "unknown value color"),
    (lambda d: d["engine"].update(inertia=0), "inertia: must be above 0"),
    (lambda d: d["engine"].update(torque=[1, 2]), "same length"),
    (lambda d: d["engine"].update(rpm=[0, 1000, 1000, 4000, 6000, 7000]), "rpm: values must rise"),
    (lambda d: d["engine"].update(load=[[0, 1]] * 6), "one column per throttle"),
    (lambda d: d["engine"].update(max_rpm=float("nan")), "a finite number"),
    (lambda d: d["converter"].update(lock_rpm=[1400]), "2 finite numbers"),
    (lambda d: d["gearbox"].update(ratios=[1, 2, 3, 4, 5]), "must fall"),
    (lambda d: d["gearbox"].update(ratios="4321"), "a list of finite numbers"),
    (lambda d: d["gearbox"].update(up_rpm=[2000] * 4), "same length"),
    (lambda d: d.update(spread={"torque": 1.5}), "spread"),
    (lambda d: d.update(spread={"grip": 0.1}), "spread"),
])
def test_bad_settings_are_refused(tmp_path, fit, change, message):  # noqa: F811
    fit["drivetrain"] = copy.deepcopy(MADE_UP)
    change(fit["drivetrain"])
    with pytest.raises(C.CarError, match=message):
        C.load_car(save(tmp_path, fit))


def test_car_file_with_gears_reaches_the_simulator_and_the_record(tmp_path, fit):  # noqa: F811
    old = C.load_car(save(tmp_path, fit))
    assert old["drivetrain"] is None and old["params"]["steer_curve"] == PARAMS["steer_curve"]
    fit["drivetrain"] = copy.deepcopy(MADE_UP)
    path = save(tmp_path, fit)
    car = C.load_car(path)
    env = RaceVecEnv(n_envs=4, tracks=[circle()], **C.env_options(car))
    assert len(env.car.drive.gears) == 5
    model = str(tmp_path / "m" / "final.zip")
    C.save_record(str(tmp_path / "m"), {}, car, path)
    assert C._car_mismatch(model, car) is None
    assert "engine and gears" in C._car_mismatch(model, old)


def test_records_from_before_the_new_steering_still_match(tmp_path, fit):  # noqa: F811
    path = save(tmp_path, fit)
    car = C.load_car(path)
    C.save_record(str(tmp_path / "m"), {}, car, path)
    f = tmp_path / "m" / "training.json"
    r = json.loads(f.read_text())
    for k in C.NEWER:
        del r["params"][k]
    del r["drivetrain"]
    f.write_text(json.dumps(r))
    assert C._car_mismatch(str(tmp_path / "m" / "final.zip"), car) is None


# ---------- steering ----------
def test_steering_curve_is_gentler_near_the_centre_and_ends_at_full_lock():
    p = sample_params(5)
    p["steer_curve"][:] = 0.2
    c = VehicleBatch(5, p)
    s = np.array([-1, -0.1, 0, 0.1, 1.0])
    for _ in range(40):
        c.vx[:] = 1
        c.step(s, np.zeros(5), DT)
    assert c.delta == pytest.approx(p["steer_max"] * s * (1 + 0.2 * (s * s - 1)))
    assert c.delta[4] == pytest.approx(p["steer_max"][4]) and c.delta[3] < 0.081 * p["steer_max"][3]


@pytest.mark.parametrize("k", [C.SANE["steer_curve"][0], 0.0, 0.1, C.SANE["steer_curve"][1]])
def test_steer_for_undoes_the_curve(k):
    s = np.linspace(-1, 1, 201)
    p = {"steer_max": np.full(201, 0.6), "steer_curve": np.full(201, k)}
    np.testing.assert_allclose(steer_for(0.6 * s * (1 + k * (s * s - 1)), p), s, atol=0.03)


def test_cornering_turns_the_wheels_back_equally_both_ways():
    p = sample_params(3)
    p["steer_flex"][:] = [0, 0.001, 0.001]
    c = VehicleBatch(3, p)
    c.vx[:] = 15
    for _ in range(30):
        c.step(np.array([0.1, 0.1, -0.1]), np.full(3, 0.1), DT)
    assert 0.7 * c.delta[0] < c.delta[1] < 0.99 * c.delta[0]
    assert c.delta[2] == pytest.approx(-c.delta[1])
