"""Tests for drive.py; no game needed. `python -m pytest -q test_drive.py`"""
import csv
import math
import sys

import numpy as np
import pytest

import drive as d
from baseline import Baseline
from env import RaceVecEnv, OBS_DIM
from track import Track

TOL = 1e-6  # float32 observations


def random_batch(seed, n=400, n_tracks=12):
    """A noise-free env with arbitrary car states scattered on and just off its tracks."""
    rng = np.random.default_rng(seed)
    tracks = [Track.random(rng) for _ in range(n_tracks)]
    env = RaceVecEnv(n_envs=n, tracks=tracks, randomize=False, random_start=False)
    env.reset()
    c, bank = env.car, env.bank
    env.track_id[:] = rng.integers(n_tracks, size=n)
    loc = rng.integers(0, bank.size[env.track_id])
    env.idx[:] = loc + rng.integers(0, 3, n) * bank.size[env.track_id]  # later laps too
    gi = bank.idx(env.track_id, env.idx)
    off = rng.uniform(-1.2, 1.2, n) * bank.half_width[env.track_id]
    c.x[:] = bank.points[gi, 0] - np.sin(bank.heading[gi]) * off + rng.uniform(-0.9, 0.9, n)
    c.y[:] = bank.points[gi, 1] + np.cos(bank.heading[gi]) * off + rng.uniform(-0.9, 0.9, n)
    c.psi[:] = bank.heading[gi] + rng.uniform(-1.2, 1.2, n)
    for name, lo, hi in (("vx", 0, 60), ("vy", -8, 8), ("r", -2, 2), ("delta", -0.6, 0.6)):
        getattr(c, name)[:] = rng.uniform(lo, hi, n)
    env.prev_act[:] = rng.uniform(-1, 1, (n, 2))
    env._project()
    return env, tracks


def state_of(env, i):
    c = env.car
    s = {k: float(getattr(c, k)[i]) for k in ("x", "y", "vx", "vy", "r", "delta")}
    s["psi"] = math.remainder(float(c.psi[i]), 2 * math.pi)  # the bridge wraps psi
    return s


@pytest.mark.parametrize("seed", range(5))
def test_observation_equals_env_on_random_states(seed):
    env, tracks = random_batch(seed)
    want = env._obs()
    builders = [d.ObsBuilder(t) for t in tracks]
    for i in range(env.n):
        b = builders[env.track_id[i]]
        b.located = False  # also exercises the global search
        got = b(state_of(env, i), env.prev_act[i])
        assert got.dtype == np.float32 and got.shape == (OBS_DIM,)
        np.testing.assert_allclose(got, want[i], atol=TOL, rtol=0)
        assert b.e == pytest.approx(env.e[i], abs=1e-9)


@pytest.mark.parametrize("seed", range(6))
def test_observation_equals_env_while_driving(seed):
    """Sequential use over more than a lap: the builder keeps its own index."""
    track = Track.random(np.random.default_rng(100 + seed))
    env = RaceVecEnv(n_envs=1, tracks=[track], randomize=False, random_start=False,
                     max_steps=10**9)
    obs = env.reset()[0]
    ctl, builder = Baseline(env, 0.5, 0.3), d.ObsBuilder(track)
    prev = np.zeros(2)
    for _ in range(20000):
        np.testing.assert_allclose(builder(state_of(env, 0), prev), obs, atol=TOL, rtol=0)
        if env.idx[0] > track.n + 50:
            return
        prev = np.clip(ctl.act()[0], -1, 1)
        env.step_async(prev[None])
        out, _, done, _ = env.step_wait()
        assert not done[0]
        obs = out[0]
    pytest.fail("did not finish a lap")


def test_place_track_keeps_observations():
    track = Track.random(np.random.default_rng(3))
    moved = d.place_track(track, 500.0, -200.0, 2.5)
    assert np.allclose(moved.points[0], [500, -200])
    assert moved.heading[0] == pytest.approx(2.5)
    obs = []
    for t in (track, moved):
        s = {"x": t.points[0, 0], "y": t.points[0, 1], "psi": t.heading[0] + 0.1,
             "vx": 10, "vy": 0.2, "r": 0.1, "delta": 0.05}
        obs.append(d.ObsBuilder(t)(s, [0.1, 0.2]))
    np.testing.assert_allclose(obs[0], obs[1], atol=1e-5)


def parked(bridge):
    return bridge.inputs["parkingbrake"] == 1.0 and bridge.inputs["brake"] == 0.0


def braking(bridge):
    return bridge.inputs["parkingbrake"] == 0.0 and bridge.inputs["brake"] == 1.0


def run(tmp_path, seed, cap=0.0, policy=None, bridge=None, **kw):
    track = Track.random(np.random.default_rng(seed))
    builder = d.ObsBuilder(track)
    bridge = bridge or d.FakeBridge(*track.points[0], track.heading[0])
    if policy is None:
        base = Baseline(builder.env, 0.5, 0.3)
        policy = lambda obs: base.act()[0]  # noqa: E731
    log = tmp_path / "log.csv"
    r = d.drive(bridge, builder, policy, log, cap_kmh=cap, **kw)
    with open(log) as f:
        rows = list(csv.DictReader(f))
    return r, rows, bridge, track


@pytest.mark.parametrize("seed", range(8))
def test_full_lap_uncapped(tmp_path, seed):
    r, rows, bridge, track = run(tmp_path, seed)
    assert r["reason"] == "laps_done" and r["stopped"]
    assert len(r["lap_times_s"]) == 1 and r["distance_m"] > 0.9 * track.length
    assert r["max_offset_m"] < track.half_width
    assert parked(bridge) and math.hypot(bridge.car.vx[0], bridge.car.vy[0]) < 0.6


def test_full_lap_with_default_cap(tmp_path):
    r, rows, _, _ = run(tmp_path, 1, cap=50.0)
    assert r["reason"] == "laps_done"
    assert 40 < r["max_speed_kmh"] <= 51
    # the observation's previous action is the policy's command, not the capped one
    driven = [x for x in rows if x["act_pedal"]]
    assert any(float(x["act_pedal"]) - float(x["sent_pedal"]) > 0.1 for x in driven)
    for before, after in zip(driven, driven[1:]):
        assert float(after["obs4"]) == pytest.approx(float(before["act_steer"]), abs=1e-6)
        assert float(after["obs5"]) == pytest.approx(float(before["act_pedal"]), abs=1e-6)


@pytest.mark.parametrize("policy,reason", [
    (lambda o: [1.0, 1.0], {"off_road", "backwards", "spin"}),
    (lambda o: [float("nan"), 0.0], {"nan_action"}),
    (lambda o: [0.0, -1.0], {"stalled"}),
])
def test_bad_policies_stop(tmp_path, policy, reason):
    r, rows, bridge, _ = run(tmp_path, 2, policy=policy)
    assert r["reason"] in reason and r["stopped"] and parked(bridge)
    assert any(x["stop_reason"] == r["reason"] for x in rows)


class Faulty(d.FakeBridge):
    def __init__(self, track, fault, at=40):
        super().__init__(*track.points[0], track.heading[0], vx=8.0)
        self.fault, self.at, self.reads = fault, at, 0

    def read_state(self):
        self.reads += 1
        if self.reads > self.at:
            if self.fault == "raise":
                raise TimeoutError("link lost")
            if self.fault == "ctrl_c" and self.reads == self.at + 1:
                raise KeyboardInterrupt
        s = dict(super().read_state())
        if self.reads > self.at:
            if self.fault == "nan":
                s["vy"] = float("nan")
            if self.fault == "frozen":
                s["time"] = 1.0
            if self.fault == "teleport":
                s["x"] += 50
        return s


@pytest.mark.parametrize("fault,reason", [
    ("raise", "state_lost"), ("nan", "nan_state"), ("frozen", "state_lost"),
    ("teleport", "state_lost"), ("ctrl_c", "interrupted"),
])
def test_faults_brake(tmp_path, fault, reason):
    track = Track.random(np.random.default_rng(4))
    bridge = Faulty(track, fault)
    r, _, _, _ = run(tmp_path, 4, bridge=bridge)
    assert r["reason"].startswith(reason)
    assert parked(bridge) if r["stopped"] else braking(bridge)
    # unreadable state cannot confirm a standstill; the brake is still commanded
    assert r["stopped"] == (fault not in ("raise", "nan", "frozen")) or fault == "frozen"


def test_stop_requested_flag(tmp_path):
    calls = []
    r, _, bridge, _ = run(tmp_path, 5, stop_requested=lambda: calls.append(1) or len(calls) > 30)
    assert r["reason"] == "interrupted" and r["steps"] == 30 and r["stopped"]


def test_open_track_refused(tmp_path):
    p = tmp_path / "open.json"
    p.write_text('{"half_width": 4, "points": [[0,0],[10,0],[20,0],[30,0]]}')
    with pytest.raises(SystemExit):
        d.load_track(p)


def test_cli_with_saved_model(tmp_path):
    """An untrained PPO exercises model loading and predict; it should be stopped safely."""
    from stable_baselines3 import PPO
    PPO("MlpPolicy", RaceVecEnv(n_envs=2, n_tracks=2), n_steps=8, device="cpu").save(tmp_path / "m")
    r = d.main(["--dry-run", "--policy", str(tmp_path / "m.zip"), "--random-track", "1",
                "--max-time", "20", "--log", str(tmp_path / "l.csv")])
    assert r["reason"] and not r["reason"].startswith("error") and r["stopped"]


# ---- through the bridge's own conversions: signs, frames, CG offset ----
@pytest.mark.parametrize("sign", [-1, 1])
def test_through_bridge_core(sign):
    """The fake game shares the env's car, so env._obs() is the reference."""
    track = Track.random(np.random.default_rng(7))
    env = RaceVecEnv(n_envs=1, tracks=[track], randomize=False, random_start=False, max_steps=10**9)
    env.reset()
    offset = (0.4, -0.05, 0.3)
    bridge = d.FakeBridge(offset=offset)
    bridge.car, bridge.steer_sign = env.car, sign
    base, builder = Baseline(env, 0.5, 0.3), d.ObsBuilder(track)
    prev, others = np.zeros(2), np.arange(3, OBS_DIM)
    for _ in range(600):
        obs = builder(bridge.read_state(), prev)
        want = env._obs()[0]
        np.testing.assert_allclose(obs[others], want[others], atol=1e-5)
        # r is differentiated from heading (lags), and leaks into vx, vy through the CG offset
        assert abs(obs[0] - want[0]) <= abs(obs[2] - want[2]) * 1.5 * abs(offset[1]) / 30 + 1e-5
        assert abs(obs[2] - want[2]) < 0.15
        assert abs(obs[1] - want[1]) <= abs(obs[2] - want[2]) * 1.5 * offset[0] / 5 + 1e-5
        prev = np.clip(base.act()[0], -1, 1)
        env.step_async(prev[None])
        env.step_wait()
        bridge.time += 0.05
    assert builder.s > 200


def test_setup_steps_work_on_the_fake():
    bridge = d.FakeBridge(5.0, 6.0, 1.0)
    bridge.delta_source = "estimated"
    d.bridge_core.prepare(bridge)
    s = bridge.read_state()
    assert bridge.delta_source == "measured" and bridge.steer_sign == -1 and not bridge.arcade
    assert bridge.max_wheel_angle == pytest.approx(0.55, abs=1e-6)
    assert (s["x"], s["y"], s["psi"], s["vx"]) == pytest.approx((5, 6, 1, 0))


@pytest.mark.parametrize("manual", [False, True])
def test_backend_module(tmp_path, monkeypatch, manual):
    """The real-game path with a stand-in backend module that has its own --model option."""
    made, asked = [], []

    class FreeRunning(d.FakeBridge):
        def start_stepping(self):
            return False

    def add_arguments(ap):
        ap.add_argument("--model", default="car")

    def open_bridge(a):
        t = Track.random(np.random.default_rng(1))
        made.append((a.model, FreeRunning(*t.points[0], t.heading[0])))
        return made[-1][1]

    module = type(sys)("standin_backend")
    module.add_arguments, module.open_bridge = add_arguments, open_bridge
    monkeypatch.setitem(sys.modules, "standin_backend", module)
    monkeypatch.setattr("builtins.input", lambda prompt="": asked.append(prompt) or "")
    argv = ["--backend", "standin_backend", "--model", "etk800", "--baseline",
            "--random-track", "1", "--max-time", "2", "--train-steer-max", "0.55", "--log", str(tmp_path / "l.csv")]
    with pytest.warns(UserWarning, match="real time"):
        r = d.main(argv + ["--manual-start"] * manual)
    model, bridge = made[0]
    assert model == "etk800" and len(asked) == 1 + manual
    assert r["reason"] == "max_time" and r["stopped"] and bridge.closed and parked(bridge)


def test_beamng_backend_options_do_not_clash():
    pytest.importorskip("beamngpy")
    a, backend = d.parse_args(["--backend", "beamng_bridge", "--policy", "p.zip",
                               "--model", "etk800", "--random-track", "1"])
    assert (a.policy, a.model) == ("p.zip", "etk800") and backend.__name__ == "beamng_bridge"


def test_steering_scale(capsys):
    bridge = d.FakeBridge()
    bridge.max_wheel_angle = 0.6
    assert d.steering_scale(bridge, 0.55) == pytest.approx(0.55 / 0.6)
    assert "0.917" in capsys.readouterr().out
    assert d.steering_scale(bridge, 0.9) == pytest.approx(1.5)
    assert "WARNING" in capsys.readouterr().out
    bridge.delta_source = "estimated"
    assert d.steering_scale(bridge, 0.55, match=False) == 1.0
    with pytest.raises(SystemExit):
        d.steering_scale(bridge, 0.55)
    base = ["--dry-run", "--baseline", "--random-track", "1"]
    assert d.parse_args(base)[0].match_steer_angle
    assert not d.parse_args(base + ["--no-match-steer-angle"])[0].match_steer_angle


def test_analyze_log(tmp_path, capsys):
    import analyze_log
    r, rows, _, _ = run(tmp_path, 2, policy=lambda o: [0.4, 0.8])
    s = analyze_log.analyze(tmp_path / "log.csv")
    assert s["stops"][0]["reason"] == r["reason"]
    assert s["max_offset_m"] == pytest.approx(r["max_offset_m"])
    assert s["max_speed_kmh"] == pytest.approx(r["max_speed_kmh"])
    assert s["overruns"] == 0 and s["tick_max_ms"] >= 0 and s["steer_mean_step"] < 0.02
    last = s["stops"][0]["last"]
    span = float(last[-1]["time"]) - float(last[0]["time"])
    assert span == pytest.approx(min(1.5, r["steps"] * 0.05), abs=0.06)
    analyze_log.main([str(tmp_path / "log.csv")])
    assert r["reason"] in capsys.readouterr().out


def test_failed_park_keeps_the_foot_brake(tmp_path):
    class NoPark(d.FakeBridge):
        def park(self):
            raise RuntimeError("no")

    track = Track.random(np.random.default_rng(2))
    bridge = NoPark(*track.points[0], track.heading[0])
    r, _, _, _ = run(tmp_path, 2, bridge=bridge, max_time=2.0)
    assert r["stopped"] and braking(bridge)


def test_trained_steer_max(tmp_path, capsys):
    zip_path = tmp_path / "final.zip"
    assert d.trained_steer_max(str(zip_path)) == pytest.approx(0.55)
    assert "built-in default" in capsys.readouterr().out
    info = tmp_path / "training.json"
    info.write_text('{"steer_max": 0.62}')
    assert d.trained_steer_max(str(zip_path)) == 0.62
    assert "training.json" in capsys.readouterr().out
    assert d.trained_steer_max(str(zip_path), 0.5) == 0.5
    out = capsys.readouterr().out
    assert "WARNING" in out and "from --train-steer-max" in out
    assert d.trained_steer_max(str(zip_path), 0.62) == 0.62
    assert "WARNING" not in capsys.readouterr().out
    assert d.trained_steer_max(None) == pytest.approx(0.55)
    with pytest.raises(SystemExit, match="Not starting"):
        d.trained_steer_max(None, live=True)
    for bad in ('{"steer_max": 31.5}', '{"steer_max": "x"}', "not json", "[1]"):
        info.write_text(bad)
        with pytest.raises(SystemExit):
            d.trained_steer_max(str(zip_path))


@pytest.mark.parametrize("cap,warns", [(50, False), (30, False), (51, True), (0, True)])
def test_cap_warning(capsys, cap, warns):
    d.warn_cap(cap)
    assert ("WARNING" in capsys.readouterr().out) == warns
