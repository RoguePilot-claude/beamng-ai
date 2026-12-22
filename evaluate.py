"""Headless AI vs baseline on unseen tracks, standing start, one lap each.

  python evaluate.py [--model models/run1/final.zip] [--tracks 100] [--randomize]
"""
import argparse

import numpy as np
from stable_baselines3 import PPO

from baseline import BASELINES
from car import add_car_arguments, car_from_args, env_options, mismatch
from env import RaceVecEnv, DT
from track import Track


def run(tracks, model, randomize, off_margin=0.0, baseline="classic", options=None):
    """First-lap time per track; nan = crashed/stalled, inf = never finished."""
    n = len(tracks)
    env = RaceVecEnv(n_envs=n, tracks=tracks, seed=7, randomize=randomize,
                     random_start=False, max_steps=10**9, off_margin=off_margin,
                     **(options or {}))
    env.reset()
    env.track_id[:] = np.arange(n)
    env.idx[:] = 0
    for k, t in enumerate(tracks):
        env.car.x[k], env.car.y[k] = t.points[0]
        env.car.psi[k] = t.heading[0]
    env._project()
    ctl = BASELINES[baseline](env)
    obs = env._obs()
    result = np.full(n, np.inf)
    active = np.ones(n, bool)
    for step in range(int(240 / DT)):
        act = model.predict(obs, deterministic=True)[0] if model else ctl.act()
        env.step_async(act)
        obs, _, done, _ = env.step_wait()
        result[active & done] = np.nan
        active &= ~done
        finished = active & (env.idx >= env.bank.size[env.track_id])
        result[finished] = (step + 1) * DT
        active &= ~finished
        if not active.any():
            break
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/run1/final.zip")
    ap.add_argument("--tracks", type=int, default=100)
    ap.add_argument("--randomize", action="store_true", help="vary car parameters, latency and noise (cars differ from those drawn before "
                         "the physics update, so do not compare with older --randomize results)")
    ap.add_argument("--off-margin", type=float, default=0.0, help="1.0 = the original lenient rule")
    ap.add_argument("--baseline", choices=list(BASELINES), default="classic", help="steady is the reference; classic finishes no benchmark tracks with the current physics")
    add_car_arguments(ap)
    a = ap.parse_args()
    car = car_from_args(a)
    if warning := mismatch(a.model, car, (a.obs_delay_ms / 1000, a.obs_delay_spread_ms / 1000)):
        print(warning)
    options = env_options(car, a)
    rng = np.random.default_rng(999)  # training uses seed 0
    tracks = [Track.random(rng) for _ in range(a.tracks)]
    ai = run(tracks, PPO.load(a.model, device="cpu"), a.randomize, a.off_margin, options=options)
    base = run(tracks, None, a.randomize, a.off_margin, a.baseline, options)
    for name, r in (("AI", ai), ("baseline", base)):
        ok = np.isfinite(r)
        print(f"{name:9s} finished {ok.sum()}/{len(r)}, crashed/stalled {np.isnan(r).sum()}, "
              f"timed out {np.isinf(r).sum()}, mean lap {r[ok].mean() if ok.any() else float('nan'):.1f}s")
    both = np.isfinite(ai) & np.isfinite(base)
    if both.any():
        print(f"both finished {both.sum()}: AI {ai[both].mean():.1f}s vs baseline {base[both].mean():.1f}s, "
              f"AI faster on {(ai[both] < base[both]).sum()}")
    print("AI failed on tracks:", np.flatnonzero(~np.isfinite(ai)).tolist())
