"""Train a driving policy with PPO in the lightweight simulator.

  python train.py --steps 20_000_000 --name run1
  python train.py --steps 5_000_000 --name run1b --resume models/run1/final.zip

Checkpoints land in models/<name>/, with training.json recording the options and car; watch any of them with viewer.py.
"""
import argparse
import os
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import VecMonitor

from car import add_car_arguments, car_from_args, params_of, save_record
from env import RaceVecEnv


class DriveStats(BaseCallback):
    """Logs crash rate, distance and top speed of finished episodes."""

    def __init__(self):
        super().__init__()
        self.buf = []
        self.t0 = time.time()

    def _on_step(self):
        for info in self.locals["infos"]:
            if "progress_m" in info:
                self.buf.append((info["crashed"], info["progress_m"], info["vmax"]))
        return True

    def _on_rollout_end(self):
        if self.buf:
            b = np.array(self.buf[-2000:], dtype=float)
            self.logger.record("drive/crash_rate", b[:, 0].mean())
            self.logger.record("drive/distance_m", b[:, 1].mean())
            self.logger.record("drive/vmax_kmh", b[:, 2].mean() * 3.6)
            self.buf = self.buf[-2000:]
        self.logger.record("drive/steps_per_s", self.num_timesteps / (time.time() - self.t0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=float, default=20e6)
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--tracks", type=int, default=200)
    ap.add_argument("--narrow-tight", type=float, default=0.0,
                    help="share of tracks that are narrow with tight bends, e.g. 0.3 (use with --tracks 2000)")
    ap.add_argument("--standing-start", type=float, default=0.0,
                    help="share of episodes that begin at rest, e.g. 0.1")
    ap.add_argument("--obs-delay-ms", type=float, default=0.0,
                    help="measurement delay, on top of the 0 or 50 ms control lag")
    ap.add_argument("--obs-delay-spread-ms", type=float, default=0.0,
                    help="each episode draws obs-delay +/- this (never below 0)")
    ap.add_argument("--name", default="run1")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rand-scale", type=float, default=1.0, help="domain randomisation strength")
    add_car_arguments(ap)
    args = ap.parse_args()
    car = car_from_args(args)

    torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
    out = os.path.join("models", args.name)
    os.makedirs(out, exist_ok=True)
    save_record(out, vars(args), car, args.car, args.resume)

    env = VecMonitor(RaceVecEnv(n_envs=args.envs, n_tracks=args.tracks, seed=args.seed,
                                rand_scale=args.rand_scale, narrow_tight=args.narrow_tight,
                                standing_start=args.standing_start,
                                obs_delay=args.obs_delay_ms / 1000,
                                obs_delay_spread=args.obs_delay_spread_ms / 1000,
                                car_params=params_of(car) if car else None))
    if args.resume:
        model = PPO.load(args.resume, env=env, device="cpu")
    else:
        model = PPO(
            "MlpPolicy", env, device="cpu", seed=args.seed, verbose=1,
            n_steps=128, batch_size=4096, n_epochs=5,
            learning_rate=3e-4, gamma=0.995, gae_lambda=0.95, clip_range=0.2,
            ent_coef=0.0, max_grad_norm=0.5,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), log_std_init=-0.7),
        )
    ckpt = CheckpointCallback(save_freq=max(1, 1_000_000 // args.envs), save_path=out, name_prefix="ckpt")
    model.learn(int(args.steps), callback=[ckpt, DriveStats()], reset_num_timesteps=not args.resume)
    model.save(os.path.join(out, "final"))
    print("saved", os.path.join(out, "final.zip"))


if __name__ == "__main__":
    main()
