import copy

import numpy as np

from env import RaceVecEnv
from track import Track


def circle(radius=60.0, half_width=5.0, ccw=True):
    a = np.linspace(0, 2 * np.pi, 720, endpoint=False) * (1 if ccw else -1)
    return Track(np.stack([radius * np.cos(a), radius * np.sin(a)], 1), half_width)


def exact_mirror(t):
    """Bit-exact mirror; Track.mirrored() resamples, so it is only approximate."""
    m = copy.copy(t)
    m.points, m.heading, m.curvature = t.points * [1, -1], -t.heading, -t.curvature
    return m


def make_env(tracks, n=None, **kw):
    """One noise-free car per track, stationary on the start line."""
    n = n or len(tracks)
    env = RaceVecEnv(n_envs=n, tracks=tracks, **{"randomize": False, "random_start": False,
                                               "max_steps": 10**9, **kw})
    env.reset()
    for i in range(n):
        env.track_id[i] = i % len(tracks)
        place(env, i, 0)
    return env


def place(env, i, idx, offset=0.0, yaw=0.0, vx=0.0):
    """Put car i at centreline sample idx, `offset` metres to the LEFT of the centreline."""
    g = env.bank.idx(env.track_id[i], idx)
    h, p = env.bank.heading[g], env.bank.points[g]
    env.idx[i] = idx
    env.car.x[i], env.car.y[i] = p[0] - np.sin(h) * offset, p[1] + np.cos(h) * offset
    env.car.psi[i], env.car.vx[i] = h + yaw, vx
    env._project(np.arange(env.n) == i)


def step(env, act=(0.0, 0.0)):
    env.step_async(np.broadcast_to(np.asarray(act, float), (env.n, 2)))
    return env.step_wait()
