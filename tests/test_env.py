import numpy as np
import pytest

from baseline import Baseline
from env import DT, LOOK, MEASURED, OBS_DIM, RaceVecEnv
from helpers import circle, exact_mirror, make_env, place, step
from track import SPACING, Track

NL = len(LOOK)
CURV = slice(10 + 2 * NL, 10 + 3 * NL)
# observations that change sign in a mirror: vy, yaw rate, steering, last steer, offset, sin(heading error)
FLIP = np.ones(OBS_DIM)
FLIP[[1, 2, 3, 4, 6, 7]] = -1
FLIP[10 + NL:] = -1  # sideways position and curvature of the points ahead


def random_tracks(n, seed=11):
    rng = np.random.default_rng(seed)
    return [Track.random(rng) for _ in range(n)]


@pytest.mark.parametrize("ccw", [True, False])
@pytest.mark.parametrize("offset", [2.0, -2.0])
def test_offset_is_positive_to_the_left(ccw, offset):
    env = make_env([circle(ccw=ccw)])
    place(env, 0, 10, offset)
    assert env.e[0] == pytest.approx(offset, abs=0.05)
    r = np.hypot(env.car.x[0], env.car.y[0])
    assert (r < 60) == ((offset > 0) == ccw)  # left of an anticlockwise lap is the inside
    assert np.sign(env._obs()[0, 6]) == np.sign(offset)


def test_heading_error_is_positive_when_pointing_left():
    env = make_env([circle()])
    place(env, 0, 10, yaw=0.3)
    assert env._obs()[0, 7] == pytest.approx(np.sin(0.3), abs=0.01)


def test_points_ahead_are_in_front_and_on_the_right_side():
    obs = make_env([circle(ccw=True), circle(ccw=False)])._obs()
    assert (obs[:, 10:10 + 5] > 0).all()
    assert (obs[0, 10 + NL:10 + 2 * NL] > 0).all() and (obs[0, CURV] > 0).all()
    assert (obs[1, 10 + NL:10 + 2 * NL] < 0).all() and (obs[1, CURV] < 0).all()


def test_mirrored_world_gives_mirrored_obs_and_same_reward():
    ts = random_tracks(8)
    a, b = make_env(ts), make_env([exact_mirror(t) for t in ts])
    for i in range(8):
        for env, s in ((a, 1), (b, -1)):
            place(env, i, 20 * i, offset=s * 1.5, yaw=s * 0.1, vx=15)
    rng, crashes = np.random.default_rng(0), 0
    alive = np.ones(8, bool)
    for _ in range(120):
        act = rng.uniform(-1, 1, (8, 2))
        a.step_async(act)
        b.step_async(act * [-1, 1])
        (oa, ra, da, _), (ob, rb, db, _) = a.step_wait(), b.step_wait()
        np.testing.assert_array_equal(da[alive], db[alive])
        np.testing.assert_allclose(ra[alive], rb[alive], atol=1e-5)
        crashes += (da & alive).sum()
        alive &= ~da
        np.testing.assert_allclose(oa[alive], ob[alive] * FLIP, atol=1e-5)
    assert crashes > 0  # crashes were compared too


@pytest.mark.parametrize("margin", [0.0, 1.0])
@pytest.mark.parametrize("side", [1, -1])
def test_crash_limit(side, margin):
    env = make_env([circle()], n=2, off_margin=margin)
    limit = 5.0 + margin
    place(env, 0, 10, side * (limit - 0.1))
    place(env, 1, 10, side * (limit + 0.1))
    _, rew, done, infos = step(env)
    assert done.tolist() == [False, True]
    assert infos[1]["crashed"] and not infos[1]["TimeLimit.truncated"]
    assert rew[1] < -9


@pytest.mark.parametrize("side", [1, -1])
def test_wheels_off_penalty(side):
    env = make_env([circle()], n=4)
    offs = np.array([0.0, 4.0, 4.4, 4.8])  # wheels leave at 5.0 - 0.9 = 4.1
    for i, o in enumerate(offs):
        place(env, i, 10, side * o)
    _, rew, done, _ = step(env)
    assert not done.any()
    np.testing.assert_allclose(rew, -0.25 * np.clip(np.abs(env.e) - 4.1, 0, 1), atol=1e-3)
    assert rew[1] == pytest.approx(0, abs=1e-3) and rew[3] < rew[2] < -0.05


def test_driving_backwards_is_a_crash():
    env = make_env([circle()], n=2)
    place(env, 0, 10, yaw=1.6)
    place(env, 1, 10, yaw=1.9)
    assert step(env)[2].tolist() == [False, True]


def test_stall_ends_the_episode_without_counting_as_a_crash():
    env = make_env([circle()])
    for k in range(1, 100):
        _, rew, done, infos = step(env)
        if done[0]:
            break
    assert k == 61 and not infos[0]["crashed"] and rew[0] == pytest.approx(-2, abs=0.01)


def test_time_limit_is_reported_as_truncation():
    env = make_env([circle()], max_steps=5)
    for _ in range(4):
        assert not step(env)[2][0]
    _, _, done, infos = step(env)
    assert done[0] and infos[0]["TimeLimit.truncated"] and not infos[0]["crashed"]


def test_progress_and_lap_across_the_start_line():
    t = circle()
    env = make_env([t])
    place(env, 0, t.n - 10, vx=12)
    ctl, laps, s = Baseline(env), 0, env.s[0]
    for _ in range(60):
        was = env.last_lap_time[0]
        _, _, done, _ = step(env, ctl.act()[0])
        assert not done[0]
        assert 0 < env.s[0] - s < 2.5  # no jump at the line
        s = env.s[0]
        laps += env.last_lap_time[0] != was and not np.isnan(env.last_lap_time[0])
    assert laps == 1 and env.idx[0] > t.n


def test_full_lap_time_is_right():
    t = circle()
    env = make_env([t])
    ctl = Baseline(env)
    for k in range(1, 2000):
        step(env, ctl.act()[0])
        if env.idx[0] >= t.n:
            break
    assert env.last_lap_time[0] == pytest.approx(k * DT)


def test_recrossing_the_line_is_not_a_second_lap():
    t = circle()
    env = make_env([t])
    for _ in range(2):  # cross the line, get put back behind it, cross again
        place(env, 0, t.n - 1, vx=20)
        for _ in range(5):
            step(env)
        assert env.idx[0] >= t.n
        first = env.last_lap_time[0] if env.steps[0] == 5 else first
    assert np.isfinite(first) and env.last_lap_time[0] == first


def test_partial_first_lap_is_not_timed_but_the_next_lap_is():
    t = circle()
    env = RaceVecEnv(n_envs=1, tracks=[t], seed=1, randomize=False, max_steps=10**9)
    env.reset()
    assert 0 < env.idx[0] < t.n
    place(env, 0, env.idx[0])  # keep the mid-track start, but stationary and centred
    ctl, crossed = Baseline(env, lat_g=0.4), None
    for k in range(1, 2000):
        assert not step(env, ctl.act()[0])[2][0]
        if crossed is None and env.idx[0] >= t.n:
            assert np.isnan(env.last_lap_time[0])
            crossed = k
        if env.idx[0] >= 2 * t.n:
            break
    assert env.last_lap_time[0] == pytest.approx((k - crossed) * DT)


def test_reset_clears_last_lap_time():
    env = make_env([circle()])
    env.last_lap_time[0] = 30.0
    env.reset()
    assert np.isnan(env.last_lap_time[0])


def test_reset_restores_only_the_finished_car():
    env = RaceVecEnv(n_envs=2, tracks=[circle()], randomize=True, seed=1)
    env.reset()
    place(env, 0, 10, vx=10)
    place(env, 1, 10, offset=9.0)
    env.steps[:] = 50
    env.slow_steps[1] = 30
    mass = env.car.p["mass"].copy()
    obs, _, done, infos = step(env, (0.5, 0.5))
    assert done.tolist() == [False, True]
    c = env.car
    for v in (c.vy, c.r, c.delta, c.axf, c.ayf, env.steps, env.slow_steps, env.ep_ret, env.ep_progress, env.ep_vmax):
        assert v[1] == 0
    assert (env.prev_act[1] == 0).all() and (env.prev_act[0] == 0.5).all()
    assert abs(env.e[1]) <= 0.55 * 5.0
    assert env.steps[0] == 51 and c.p["mass"][0] == mass[0] and c.p["mass"][1] != mass[1]
    # the terminal observation is the crashed car, the returned one is the fresh car
    assert abs(infos[1]["terminal_observation"][6]) > 1 > abs(obs[1, 6])


def test_same_seed_same_run():
    def go():
        env = RaceVecEnv(n_envs=16, n_tracks=4, seed=5)
        out, rng = [env.reset()], np.random.default_rng(0)
        for _ in range(50):
            env.step_async(rng.uniform(-1, 1, (16, 2)))
            out.append(env.step_wait()[0])
        return np.array(out)
    np.testing.assert_array_equal(go(), go())


def test_latency_delays_the_action_by_one_step():
    env = make_env([circle()], n=2)
    env.delay[1] = True
    step(env, (1, 0))
    assert env.car.delta[0] > 0 and env.car.delta[1] == 0
    step(env, (1, 0))
    assert env.car.delta[1] > 0


@pytest.mark.parametrize("mode", ["random", "bang", "huge"])
def test_no_nans_with_extreme_actions(mode):
    env = RaceVecEnv(n_envs=128, n_tracks=8, seed=3)
    env.reset()
    rng = np.random.default_rng(4)
    for _ in range(250):
        act = rng.uniform(-1, 1, (128, 2))
        if mode != "random":
            act = np.sign(act) * (1e9 if mode == "huge" else 1)
        env.step_async(act)
        obs, rew, _, _ = env.step_wait()
        assert np.isfinite(obs).all() and np.isfinite(rew).all()
        assert np.abs(obs).max() < 50 and np.abs(rew).max() < 25


def test_progress_matches_distance_driven():
    """The nearest-point search must not skip ahead across a hairpin."""
    env = make_env(random_tracks(40))
    ctl = Baseline(env)
    for _ in range(500):
        x, y, s, e = env.car.x.copy(), env.car.y.copy(), env.s.copy(), env.e.copy()
        env.step_async(ctl.act())
        _, _, done, _ = env.step_wait()
        moved = np.hypot(env.car.x - x, env.car.y - y)
        # inside a bend, centreline progress outruns the car by 1/(1 - offset * curvature)
        assert ((env.s - s)[~done] <= 2.2 * moved[~done] + 0.5).all()


@pytest.mark.parametrize("speed", [-16.0, -30.0])
def test_baseline_controls_stay_finite_when_sliding_backwards(speed):
    env = make_env([circle()])
    place(env, 0, 10, vx=speed)
    act = Baseline(env).act()
    assert np.isfinite(act).all() and (np.abs(act[:, 0]) <= 1).all()


def test_standing_start_share():
    kw = dict(n_envs=4000, tracks=[circle()], seed=2)
    assert (RaceVecEnv(**kw).reset()[:, 0] > 0.05).mean() > 0.9
    env = RaceVecEnv(**kw, standing_start=0.1)
    env.reset()
    assert (env.car.vx == 0).mean() == pytest.approx(0.1, abs=0.02)
    assert env.car.vx[env.car.vx > 0].mean() == pytest.approx(12.5, abs=0.5)


def rollout(steps=80, **kw):
    """Random driving; returns the env, every observation and the true state behind each."""
    env = RaceVecEnv(n_envs=32, n_tracks=4, seed=5, randomize=False, **kw)
    rng, obs, states = np.random.default_rng(0), [env.reset()], []
    for t in range(steps):
        states.append([getattr(env.car, k).copy() for k in MEASURED])
        env.step_async(rng.uniform(-0.3, 1, (32, 2)) * [0.3, 1])
        obs.append(env.step_wait()[0])
    return env, np.array(obs), np.array(states)


def test_obs_delay_off_changes_nothing():
    _, a, _ = rollout()
    _, b, _ = rollout(obs_delay=0.0, obs_delay_spread=0.0)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("ms", [25, 50, 75, 120])
def test_obs_delay_shows_the_interpolated_past(ms):
    env = make_env(random_tracks(6), obs_delay=ms / 1000)
    ctl, past = Baseline(env, lat_g=0.4), []
    for t in range(60):
        past.append(np.array([getattr(env.car, k).copy() for k in MEASURED]))
        env.step_async(ctl.act())
        obs, _, done, _ = env.step_wait()
        assert not done.any()
        if t < 4:
            continue
        now = np.array([getattr(env.car, k) for k in MEASURED])
        seq = [now] + past[::-1]
        i, w = int(ms // 50), ms % 50 / 50
        late = (1 - w) * seq[i] + w * seq[i + 1]
        twin = make_env(env.bank.tracks)  # an undelayed car put in the late state
        for k, v in zip(MEASURED, late):
            getattr(twin.car, k)[:] = v
        twin.idx[:] = env.idx
        twin._project()
        twin.prev_act[:] = env.prev_act
        np.testing.assert_allclose(obs, twin._obs(), atol=1e-5)


def test_obs_delay_range_and_fresh_episodes():
    kw = dict(n_envs=2000, tracks=[circle()], seed=3, randomize=False)
    env = RaceVecEnv(**kw, obs_delay=0.04, obs_delay_spread=0.02)
    first = env.reset()
    lag = env.obs_lag * DT
    assert lag.min() == pytest.approx(0.02, abs=1e-3) and lag.max() == pytest.approx(0.06, abs=1e-3)
    np.testing.assert_allclose(first[:, 0] * 30, env.car.vx, atol=1e-4)  # nothing old to show yet
    place(env, 0, 10, offset=9.0)  # crash one car: its next episode must not see the last one
    obs, _, done, _ = step(env)
    assert done[0] and obs[0, 0] * 30 == pytest.approx(env.car.vx[0], abs=1e-3)
    assert RaceVecEnv(**kw, obs_delay=0.01, obs_delay_spread=0.05).obs_delay_range == pytest.approx((0, 0.06))


def test_obs_delay_leaves_rewards_and_endings_alone():
    t, rng = [circle()], np.random.default_rng(1)
    a, b = make_env(t, n=16), make_env(t, n=16, obs_delay=0.05)
    live = np.ones(16, bool)
    for _ in range(100):
        act = rng.uniform(-1, 1, (16, 2)) * [0.4, 1]
        a.step_async(act)
        b.step_async(act)
        (_, ra, da, _), (_, rb, db, _) = a.step_wait(), b.step_wait()
        np.testing.assert_array_equal(ra[live], rb[live])
        np.testing.assert_array_equal(da[live], db[live])
        live &= ~da
