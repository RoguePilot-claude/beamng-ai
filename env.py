"""Vectorised racing environment for Stable-Baselines3.

Observations use only things BeamNGpy can give us (position, velocity, heading,
steering angle, road geometry), so a trained policy can drive BeamNG unchanged.
Actions: [steer, pedal] in [-1, 1].
"""
from types import SimpleNamespace

import numpy as np
import gymnasium as gym
from stable_baselines3.common.vec_env import VecEnv

from track import TrackBank, SPACING, training_tracks
from vehicle import VehicleBatch, sample_params

LOOK = np.array([4, 8, 12, 16, 22, 28, 36, 45, 55, 70, 85, 100, 120, 145], dtype=float)  # metres ahead
OBS_DIM = 10 + 3 * len(LOOK)
DT = 0.05  # 20 Hz control
SUBSTEPS = 5  # physics steps per control step
MEASURED = ("x", "y", "psi", "vx", "vy", "r", "delta")  # what the policy sees of the car


class RaceVecEnv(VecEnv):
    def __init__(self, n_envs=256, n_tracks=64, seed=0, randomize=True, tracks=None,
                 max_steps=1500, rand_scale=1.0, random_start=True, off_margin=0.0,
                 narrow_tight=0.0, standing_start=0.0, obs_delay=0.0, obs_delay_spread=0.0,
                 car_params=None, cmd_delay=None):
        self.rng = np.random.default_rng(seed)
        if not tracks:
            tracks = training_tracks(self.rng, n_tracks, narrow_tight)
        self.bank = TrackBank(tracks)
        self.off_margin = off_margin  # metres the car's centre may go past the road edge
        self.randomize, self.rand_scale = randomize, rand_scale
        self.random_start = random_start
        self.car_params = car_params  # a fitted car, or None for the built-in one
        # {"steer", "brake", "throttle": (centre, spread) in s}, drawn per car and episode (spread
        # only with randomize). Replaces the built-in 0 or 50 ms lag; None keeps that.
        self.cmd_delay = cmd_delay
        if cmd_delay:
            depth = int(np.ceil(max(c + s for c, s in cmd_delay.values()) / DT)) + 2
            self.cmd_lag = {k: np.zeros(n_envs) for k in cmd_delay}
            self.cmds = np.zeros((depth, 2, n_envs))      # steer and pedal commands, newest first
            self.cmd_from = np.full((depth, 2, n_envs), -1.0)  # episode time each takes effect
            self.pedal_side = np.zeros(n_envs)            # last pedal that was pressed: + throttle, - brake
        self.standing_start = standing_start  # share of random starts that begin at rest
        self.max_steps = max_steps
        # measurements arrive obs_delay +/- obs_delay_spread seconds late, fixed per car and
        # episode; this comes on top of the control lag (self.delay)
        self.obs_delay_range = (max(obs_delay - obs_delay_spread, 0.0), obs_delay + obs_delay_spread)
        self.obs_lag = np.zeros(n_envs)  # in control steps
        depth = int(np.ceil(self.obs_delay_range[1] / DT - 1e-9)) + 1
        self.history = np.zeros((depth, len(MEASURED), n_envs))  # newest first
        self.n = n_envs
        self.car = VehicleBatch(n_envs, sample_params(n_envs, self.rng, randomize, rand_scale, car_params))
        z = lambda dt=float: np.zeros(n_envs, dtype=dt)
        self.track_id, self.idx = z(int), z(int)          # idx: unwrapped centreline index
        self.s, self.e = z(), z()                         # progress (m), lateral offset (m)
        self.steps, self.slow_steps = z(int), z(int)
        self.prev_act = np.zeros((n_envs, 2))
        self.delay = z(bool)
        self.ep_ret, self.ep_progress, self.ep_vmax = z(), z(), z()
        self.lap_start, self.lap_max = z(int), z(int)     # step the lap began; most laps reached
        self.lap_timed = z(bool)                          # False until a mid-track start reaches the line
        self.last_lap_time = np.full(n_envs, np.nan)
        self.render_mode = None
        obs_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        act_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        super().__init__(n_envs, obs_space, act_space)
        self._actions = np.zeros((n_envs, 2))

    # ---------- geometry ----------
    def _project(self, mask=None):
        """Find nearest centreline point near the previous index; update idx, s, e."""
        ids = np.arange(self.n) if mask is None else np.flatnonzero(mask)
        self.idx[ids], self.s[ids], self.e[ids] = self._locate(ids, self.car.x[ids], self.car.y[ids])

    def _locate(self, ids, x, y):
        cand = self.idx[ids, None] + np.arange(-6, 20)[None]
        g = self.bank.idx(self.track_id[ids, None], cand)
        pts = self.bank.points[g]
        pos = np.stack([x, y], 1)[:, None]
        best = np.argmin(((pts - pos) ** 2).sum(-1), axis=1)
        new_idx = cand[np.arange(len(ids)), best]
        gi = self.bank.idx(self.track_id[ids], new_idx)
        hd = self.bank.heading[gi]
        rel = pos[:, 0] - self.bank.points[gi]
        along = rel[:, 0] * np.cos(hd) + rel[:, 1] * np.sin(hd)
        return new_idx, new_idx * SPACING + along, -rel[:, 0] * np.sin(hd) + rel[:, 1] * np.cos(hd)

    def _measured(self):
        """Car state, centreline index and offset as the policy sees them, possibly late."""
        if self.obs_delay_range[1] <= 0:
            return self.car, self.idx, self.e
        fresh = self.steps == 0  # a new episode has no past (and callers may have moved the car)
        self.history[:, :, fresh] = np.stack([getattr(self.car, k)[fresh] for k in MEASURED])
        i = np.minimum(self.obs_lag.astype(int), len(self.history) - 2)
        w, cars = self.obs_lag - i, np.arange(self.n)
        late = (1 - w) * self.history[i, :, cars].T + w * self.history[i + 1, :, cars].T
        c = SimpleNamespace(**dict(zip(MEASURED, late)))
        idx, _, e = self._locate(cars, c.x, c.y)
        return c, idx, e

    def _obs(self):
        c, idx, e = self._measured()
        gi = self.bank.idx(self.track_id, idx)
        hw = self.bank.half_width[self.track_id]
        herr = np.angle(np.exp(1j * (c.psi - self.bank.heading[gi])))
        ahead = idx[:, None] + np.round(LOOK / SPACING).astype(int)[None]
        ga = self.bank.idx(self.track_id[:, None], ahead)
        d = self.bank.points[ga] - np.stack([c.x, c.y], 1)[:, None]
        cp, sp = np.cos(c.psi)[:, None], np.sin(c.psi)[:, None]
        px = d[..., 0] * cp + d[..., 1] * sp
        py = -d[..., 0] * sp + d[..., 1] * cp
        obs = np.concatenate([
            np.stack([c.vx / 30, c.vy / 5, c.r / 1.5, c.delta / 0.55,
                      self.prev_act[:, 0], self.prev_act[:, 1],
                      e / hw, np.sin(herr), np.cos(herr), hw / 6], 1),
            px / 100, np.clip(py / 30, -3, 3), np.clip(self.bank.curvature[ga] * 25, -3, 3),
        ], 1)
        if self.randomize:
            obs += self.rng.normal(0, 0.01, obs.shape)
        return obs.astype(np.float32)

    # ---------- episode control ----------
    def _reset_envs(self, mask):
        k = int(mask.sum())
        if k == 0:
            return
        c, rng = self.car, self.rng
        self.track_id[mask] = rng.integers(len(self.bank.tracks), size=k)
        loc = rng.integers(0, self.bank.size[self.track_id[mask]]) if self.random_start else np.zeros(k, int)
        self.idx[mask] = loc
        gi = self.bank.idx(self.track_id[mask], loc)
        hd = self.bank.heading[gi]
        hw = self.bank.half_width[self.track_id[mask]]
        off = rng.uniform(-0.5, 0.5, k) * hw if self.random_start else np.zeros(k)
        c.x[mask] = self.bank.points[gi, 0] - np.sin(hd) * off
        c.y[mask] = self.bank.points[gi, 1] + np.cos(hd) * off
        c.psi[mask] = hd + (rng.uniform(-0.15, 0.15, k) if self.random_start else 0)
        c.vx[mask] = rng.uniform(0, 25, k) if self.random_start else 0.0
        if self.random_start and self.standing_start > 0:  # no extra draws when off, so old runs repeat
            c.vx[mask] = np.where(rng.random(k) < self.standing_start, 0.0, c.vx[mask])
        for a in ("vy", "r", "delta", "axf", "ayf"):
            getattr(c, a)[mask] = 0.0
        c.set_params(mask, sample_params(k, rng, self.randomize, self.rand_scale, self.car_params))
        self.delay[mask] = (rng.random(k) < 0.5) if self.randomize and not self.cmd_delay else False
        if self.cmd_delay:
            for name, (centre, spread) in self.cmd_delay.items():
                lag = centre + (spread * rng.uniform(-1, 1, k) if self.randomize else np.zeros(k))
                self.cmd_lag[name][mask] = np.maximum(lag, 0.0)
            self.cmds[:, :, mask] = 0.0
            self.cmd_from[:, :, mask] = -1.0
            self.pedal_side[mask] = 0.0
        if self.obs_delay_range[1] > 0:  # no extra draws when off, so old runs repeat
            self.obs_lag[mask] = rng.uniform(*self.obs_delay_range, k) / DT
        self.prev_act[mask] = 0.0
        self.steps[mask] = 0
        self.slow_steps[mask] = 0
        self.ep_ret[mask] = 0
        self.ep_progress[mask] = 0
        self.ep_vmax[mask] = 0
        self.lap_start[mask] = 0
        self.lap_max[mask] = 0
        self.lap_timed[mask] = loc == 0
        self.last_lap_time[mask] = np.nan
        self._project(mask)

    def reset(self):
        self._reset_envs(np.ones(self.n, bool))
        return self._obs()

    def step_async(self, actions):
        self._actions = np.clip(np.asarray(actions, dtype=float), -1, 1)

    def _commands_in_force(self, act):
        """Queue the new command; return what reaches the car in each substep, (SUBSTEPS, 2, N).

        Same rule as calibrate.py, or its fitted delays would not mean the same here: a pedal
        command waits for the pedal it presses (a release: the pedal it releases), commands
        never overtake each other, and timing is judged at the middle of each substep.
        """
        now, pedal = self.steps * DT, act[:, 1]
        # a release straight after a reset has nothing to release; the fitter then uses the brake
        self.pedal_side = np.where(pedal != 0, pedal, self.pedal_side)
        lag = np.stack([self.cmd_lag["steer"], np.where(self.pedal_side > 0, self.cmd_lag["throttle"],
                                                        self.cmd_lag["brake"])])
        self.cmds = np.roll(self.cmds, 1, axis=0)
        self.cmd_from = np.roll(self.cmd_from, 1, axis=0)
        self.cmds[0] = act.T
        self.cmd_from[0] = np.maximum(self.cmd_from[1], now + lag)
        out = np.empty((SUBSTEPS, 2, self.n))
        for j in range(SUBSTEPS):
            t = now + (j + 0.5) * DT / SUBSTEPS
            k = np.argmax(self.cmd_from <= t + 1e-9, axis=0)  # newest one already in effect
            out[j] = np.take_along_axis(self.cmds, k[None], axis=0)[0]
        return out

    def step_wait(self):
        act = self._actions
        if self.cmd_delay:
            applied = self._commands_in_force(act)
        else:
            applied = np.where(self.delay[:, None], self.prev_act, act)  # ~1 step latency for half the cars
        s0 = self.s.copy()
        self.car.step(applied[:, 0], applied[:, 1], DT, SUBSTEPS)
        self._project()
        self.steps += 1
        if self.obs_delay_range[1] > 0:
            self.history = np.roll(self.history, 1, axis=0)
            self.history[0] = [getattr(self.car, k) for k in MEASURED]

        ds = self.s - s0
        hw = self.bank.half_width[self.track_id]
        gi = self.bank.idx(self.track_id, self.idx)
        herr = np.angle(np.exp(1j * (self.car.psi - self.bank.heading[gi])))
        dact = act - self.prev_act
        rew = ds * 0.05 - 0.02 * dact[:, 0] ** 2 - 0.005 * dact[:, 1] ** 2

        # wheels leave the road when the centre is within ~0.9 m of the edge
        wheels_off = np.clip(np.abs(self.e) - (hw - 0.9), 0.0, 1.0)
        rew = rew - 0.25 * wheels_off
        off = np.abs(self.e) > hw + self.off_margin
        backwards = np.abs(herr) > 1.75
        self.slow_steps = np.where(self.car.vx < 1.0, self.slow_steps + 1, 0)
        stalled = self.slow_steps > 60
        crashed = off | backwards
        rew = rew - 10.0 * crashed - 2.0 * stalled
        term = crashed | stalled
        trunc = (self.steps >= self.max_steps) & ~term
        done = term | trunc

        lap_now = self.idx // self.bank.size[self.track_id]
        new_lap = lap_now > self.lap_max  # sliding back over the line does not count again
        if new_lap.any():
            full = new_lap & self.lap_timed
            self.last_lap_time[full] = (self.steps[full] - self.lap_start[full]) * DT
            self.lap_start[new_lap] = self.steps[new_lap]
            self.lap_max[new_lap] = lap_now[new_lap]
            self.lap_timed[new_lap] = True

        self.prev_act = act.copy()
        self.ep_ret += rew
        self.ep_progress += ds
        self.ep_vmax = np.maximum(self.ep_vmax, self.car.vx)
        obs = self._obs()
        infos = [{} for _ in range(self.n)]
        for i in np.flatnonzero(done):
            infos[i] = {"terminal_observation": obs[i], "TimeLimit.truncated": bool(trunc[i]),
                        "progress_m": float(self.ep_progress[i]), "vmax": float(self.ep_vmax[i]),
                        "crashed": bool(crashed[i])}
        if done.any():
            self._reset_envs(done)
            obs = self._obs()
        return obs, rew.astype(np.float32), done, infos

    # ---------- VecEnv boilerplate ----------
    def close(self):
        pass

    def get_attr(self, name, indices=None):
        n = len(self._idx(indices))
        return [getattr(self, name, None)] * n

    def set_attr(self, name, value, indices=None):
        setattr(self, name, value)

    def env_method(self, name, *args, indices=None, **kwargs):
        return [getattr(self, name)(*args, **kwargs) for _ in self._idx(indices)]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._idx(indices))

    def _idx(self, indices):
        if indices is None:
            return range(self.n)
        return [indices] if isinstance(indices, int) else indices
