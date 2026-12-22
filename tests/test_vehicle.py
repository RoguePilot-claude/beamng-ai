import numpy as np
import pytest

import vehicle
from vehicle import G, VehicleBatch, sample_params

DT = 0.05
ODD = ("y", "psi", "vy", "r", "delta", "ayf")  # change sign in a mirror
EVEN = ("x", "vx", "axf")


def car(n=1, vx=0.0, seed=None):
    rng = None if seed is None else np.random.default_rng(seed)
    c = VehicleBatch(n, sample_params(n, rng, seed is not None))
    c.vx[:] = vx
    return c


def drive(c, steer, pedal, steps, **kw):
    for _ in range(steps):
        c.step(np.full(c.n, float(steer)), np.full(c.n, float(pedal)), DT, **kw)
    return c


def test_left_right_symmetry():
    n, rng = 200, np.random.default_rng(1)
    a, b = car(n, seed=2), car(n, seed=2)
    a.vx[:] = b.vx[:] = rng.uniform(0, 40, n)
    for _ in range(60):
        st, pd = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
        a.step(st, pd, DT)
        b.step(-st, pd, DT)
    for k in EVEN:
        np.testing.assert_allclose(getattr(a, k), getattr(b, k), atol=1e-6, err_msg=k)
    for k in ODD:
        np.testing.assert_allclose(getattr(a, k), -getattr(b, k), atol=1e-6, err_msg=k)


def test_positive_steer_turns_left():
    c = drive(car(vx=15), 0.2, 0, 20)
    assert c.y[0] > 0 and c.psi[0] > 0 and c.r[0] > 0


def test_straight_line_stays_straight():
    c = drive(car(50, seed=3), 0, 1, 100)
    assert (c.vx > 15).all()
    for k in ODD:
        np.testing.assert_allclose(getattr(c, k), 0, atol=1e-9, err_msg=k)


def test_brakes_stop_the_car_without_reversing():
    c = car(vx=30)
    x = [0.0]
    for _ in range(100):
        drive(c, 0, -1, 1)
        x.append(c.x[0])
    assert c.vx[0] == pytest.approx(0, abs=0.05)
    assert (np.diff(x) >= 0).all()
    ideal = 30**2 / (2 * G)  # 1 g stop
    assert 0.8 * ideal < x[-1] < 1.6 * ideal


def test_low_speed_turning_circle_is_geometric():
    c = car(vx=1.5)
    steer = 0.5
    for _ in range(40):
        c.vx[:] = 1.5
        drive(c, steer, 0, 1)
    radius = c.vx[0] / c.r[0]
    expected = (c.p["lf"] + c.p["lr"])[0] / np.tan(steer * c.p["steer_max"][0])
    assert radius == pytest.approx(expected, rel=0.03)


def test_cornering_cannot_exceed_tyre_grip():
    n = 300
    c = car(n, vx=30, seed=4)
    for _ in range(60):
        c.step(np.linspace(-1, 1, n), np.zeros(n), DT)
        assert (np.abs(c.ayf) <= 1.3 * c.p["mu"] * G).all()


def test_steering_rate_limit():
    c = drive(car(vx=10), 1, 0, 1)
    assert c.delta[0] == pytest.approx(c.p["steer_rate"][0] * DT)


def test_controls_are_clipped():
    a, b = drive(car(vx=20), 50, 50, 20), drive(car(vx=20), 1, 1, 20)
    for k in EVEN + ODD:
        assert getattr(a, k)[0] == getattr(b, k)[0]


def test_cars_do_not_affect_each_other():
    n, rng = 8, np.random.default_rng(5)
    acts = rng.uniform(-1, 1, (40, n, 2))
    batch = car(n, vx=20, seed=6)
    params = {k: v.copy() for k, v in batch.p.items()}
    for a in acts:
        batch.step(a[:, 0], a[:, 1], DT)
    for i in range(n):
        one = VehicleBatch(1, {k: v[i:i + 1] for k, v in params.items()})
        one.vx[:] = 20
        for a in acts:
            one.step(a[i:i + 1, 0], a[i:i + 1, 1], DT)
        assert one.x[0] == pytest.approx(batch.x[i], abs=1e-9)
        assert one.y[0] == pytest.approx(batch.y[i], abs=1e-9)


def test_integration_step_is_fine_enough():
    a, b = drive(car(vx=22), 0.15, 0.1, 40), drive(car(vx=22), 0.15, 0.1, 40, substeps=50)
    assert np.hypot(a.x - b.x, a.y - b.y)[0] < 0.5


def test_extreme_states_and_inputs_stay_finite():
    n, rng = 1000, np.random.default_rng(7)
    c = car(n, seed=8)
    c.vx[:], c.vy[:], c.r[:] = rng.uniform(0, 100, n), rng.uniform(-40, 40, n), rng.uniform(-15, 15, n)
    for _ in range(150):
        c.step(rng.choice([-1e6, -1, 0, 1, 1e6], n), rng.choice([-1e6, -1, 0, 1, 1e6], n), DT)
    for k in c.STATE:
        assert np.isfinite(getattr(c, k)).all(), k
    assert np.hypot(c.vx, c.vy).max() < 150 and np.abs(c.r).max() < 20


def test_sideways_slide_is_not_stopped_instantly():
    c = car(vx=3)
    c.vy[:] = 15
    before = np.hypot(c.vx, c.vy)[0]
    drive(c, 0, 0, 1)
    lost = before - np.hypot(c.vx, c.vy)[0]
    assert lost < 2 * G * DT  # tyres could not do more than ~1 g; 2 g allowed


def test_spin_without_friction_keeps_its_course():
    c = car(vx=15)
    c.r[:] = 2
    c.p["mu"][:], c.p["crr"][:], c.p["cda"][:] = 0.01, 0, 0
    drive(c, 0, 0, 60)
    vx = c.vx * np.cos(c.psi) - c.vy * np.sin(c.psi)
    vy = c.vx * np.sin(c.psi) + c.vy * np.cos(c.psi)
    assert np.hypot(vx - 15, vy)[0] < 0.6


def test_car_can_slide_backwards_and_brakes_still_slow_it():
    c = drive(car(vx=-10), 0, 0, 5)
    assert -10 < c.vx[0] < -9
    drive(c, 0, -1, 60)
    assert c.vx[0] == pytest.approx(0, abs=0.05)


def test_coasting_never_gains_speed():
    n, rng = 1000, np.random.default_rng(12)
    c = car(n, seed=13)
    c.vx[:], c.vy[:], c.r[:] = rng.uniform(-10, 40, n), rng.uniform(-15, 15, n), rng.uniform(-3, 3, n)

    def motion():
        return np.sqrt(c.vx**2 + c.vy**2 + c.p["yaw_k2"] * c.r**2)
    steer = rng.uniform(-1, 1, n)
    for _ in range(100):
        before = motion()
        c.step(steer, np.zeros(n), DT)
        assert (motion() - before).max() < 0.2  # the crawl blend adds up to ~0.15 m/s near 3 m/s, whatever the step size


def test_full_braking_stays_straight():
    c = car(vx=30)
    c.r[:] = 0.02  # small disturbance
    drive(c, 0, -1, 80)
    assert abs(np.degrees(c.psi[0])) < 5


def test_pulls_away_at_full_lock_on_light_throttle():
    assert drive(car(), 1, 0.2, 60).vx[0] > 1


def test_front_wheel_drive_pulls():
    c = car()
    c.p["drive_front"][:] = 1
    assert drive(c, 0, 0.5, 40).vx[0] > 3


def test_tyre_parameters_stay_in_their_valid_range():
    p = sample_params(5000, np.random.default_rng(0))
    assert p["E"].max() <= 1 and p["fx_cap"].max() < 1


def test_adding_a_parameter_does_not_change_the_cars(monkeypatch):
    def draw():
        rng = np.random.default_rng(3)
        return sample_params(5, rng), rng.random()
    old, after_old = draw()
    monkeypatch.setattr(vehicle, "PARAMS", {**vehicle.PARAMS, "extra": (1.0, 0.5)})
    new, after_new = draw()
    assert "extra" in new and after_old == after_new
    for k in old:
        np.testing.assert_array_equal(old[k], new[k])


def test_random_parameters_cover_their_range_independently():
    p = sample_params(20000, np.random.default_rng(4))
    names = [k for k, (_, frac) in vehicle.PARAMS.items() if frac]
    for k in names:
        base, frac = vehicle.PARAMS[k]
        assert p[k].min() == pytest.approx(base * (1 - frac), rel=0.01)
        assert p[k].max() == pytest.approx(base * (1 + frac), rel=0.01)
    corr = np.corrcoef([p[k] for k in names]) - np.eye(len(names))
    assert np.abs(corr).max() < 0.05
