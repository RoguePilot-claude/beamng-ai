"""Watch a trained policy (or the baseline) drive.

  python viewer.py                      # newest model in models/
  python viewer.py --model models/run1/final.zip
  python viewer.py --baseline           # steady non-ML controller
  python viewer.py --compare            # AI (cyan) vs baseline (orange) on the same track

Keys: N new track, R restart, F follow/overview, +/- zoom, Space pause, Esc quit.
"""
import argparse
import glob
import os

import numpy as np
import pygame

from baseline import SteadyBaseline
from car import add_car_arguments, car_from_args, env_options, mismatch
from env import RaceVecEnv, DT
from track import Track

COLORS = [(80, 220, 255), (255, 160, 60)]


def newest_model():
    files = glob.glob("models/**/*.zip", recursive=True)
    return max(files, key=os.path.getmtime) if files else None


def make_env(seed, n_cars, options=None):
    rng = np.random.default_rng(seed)
    env = RaceVecEnv(n_envs=n_cars, tracks=[Track.random(rng)], seed=seed,
                     randomize=False, random_start=False, max_steps=10**9,
                     **(options or {}))
    env.reset()
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    add_car_arguments(ap)
    args = ap.parse_args()
    car = car_from_args(args)
    options = env_options(car, args)

    model = None
    if not args.baseline:
        from stable_baselines3 import PPO
        path = args.model or newest_model()
        if not path:
            raise SystemExit("no model found; train one or use --baseline")
        print("model:", path)
        if warning := mismatch(path, car, (args.obs_delay_ms / 1000, args.obs_delay_spread_ms / 1000)):
            print(warning)
        model = PPO.load(path, device="cpu")
    drivers = (["ai", "base"] if args.compare and model else ["ai"] if model else ["base"])

    pygame.init()
    screen = pygame.display.set_mode((1200, 850), pygame.RESIZABLE)
    font = pygame.font.SysFont("consolas", 18)
    clock = pygame.time.Clock()

    seed = args.seed
    env = make_env(seed, len(drivers), options)
    base = SteadyBaseline(env)
    follow, zoom, paused = True, 4.0, False
    trails = [[] for _ in drivers]
    best = [np.inf] * len(drivers)
    lap_seen = [np.nan] * len(drivers)

    while True:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                return
            if ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_n, pygame.K_r):
                    seed += ev.key == pygame.K_n
                    env = make_env(seed, len(drivers), options)
                    base = SteadyBaseline(env)
                    trails = [[] for _ in drivers]
                    best = [np.inf] * len(drivers)
                    lap_seen = [np.nan] * len(drivers)
                elif ev.key == pygame.K_f:
                    follow = not follow
                elif ev.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    zoom *= 1.25
                elif ev.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    zoom /= 1.25
                elif ev.key == pygame.K_SPACE:
                    paused = not paused

        if not paused:
            act = np.zeros((len(drivers), 2))
            obs = env._obs()
            for i, d in enumerate(drivers):
                if d == "ai":
                    act[i] = model.predict(obs[i], deterministic=True)[0]
                else:
                    act[i] = base.act()[i]
            env.step_async(act)
            _, _, done, infos = env.step_wait()
            for i in range(len(drivers)):
                if done[i]:
                    trails[i] = []
                    lap_seen[i] = np.nan
                trails[i].append((env.car.x[i], env.car.y[i]))
                trails[i] = trails[i][-400:]
                lt = env.last_lap_time[i]
                if not np.isnan(lt) and lt != lap_seen[i]:
                    lap_seen[i] = lt
                    best[i] = min(best[i], lt)

        # ---- draw ----
        W, H = screen.get_size()
        screen.fill((30, 34, 30))
        t = env.bank.tracks[0]
        if follow:
            cx, cy, sc = env.car.x[0], env.car.y[0], zoom
        else:
            mn, mx = t.points.min(0), t.points.max(0)
            cx, cy = (mn + mx) / 2
            sc = 0.9 * min(W / (mx[0] - mn[0] + 20), H / (mx[1] - mn[1] + 20))

        def tf(p):
            p = np.asarray(p)
            return np.stack([W / 2 + (p[..., 0] - cx) * sc, H / 2 - (p[..., 1] - cy) * sc], -1)

        nrm = np.stack([-np.sin(t.heading), np.cos(t.heading)], 1)
        for side in (1, -1):
            edge = tf(t.points + side * t.half_width * nrm)
            pygame.draw.lines(screen, (200, 200, 200), True, edge.tolist(), 2)
        pygame.draw.polygon(screen, (60, 64, 60), np.concatenate(
            [tf(t.points + t.half_width * nrm), tf(t.points - t.half_width * nrm)[::-1]]).tolist(), 0)
        pygame.draw.line(screen, (255, 255, 255), *tf([t.points[0] + t.half_width * nrm[0],
                                                       t.points[0] - t.half_width * nrm[0]]).tolist(), 3)
        for i in range(len(drivers)):
            if len(trails[i]) > 1:
                pygame.draw.lines(screen, [c // 2 for c in COLORS[i]], False, tf(trails[i]).tolist(), 2)
            c = env.car
            L, Wd = 4.5, 1.9
            corners = np.array([[L / 2, Wd / 2], [L / 2, -Wd / 2], [-L / 2, -Wd / 2], [-L / 2, Wd / 2]])
            ps, pc = np.sin(c.psi[i]), np.cos(c.psi[i])
            world = corners @ np.array([[pc, ps], [-ps, pc]]) + [c.x[i], c.y[i]]
            pygame.draw.polygon(screen, COLORS[i], tf(world).tolist())

        lines = []
        for i, d in enumerate(drivers):
            c = env.car
            slip = np.degrees(np.arctan2(c.vy[i], c.vx[i])) if np.hypot(c.vx[i], c.vy[i]) > 1 else 0.0
            lines.append(f"{'AI  ' if d == 'ai' else 'BASE'} {c.vx[i]*3.6:6.1f} km/h  slip {slip:5.1f} deg  "
                         f"lap {env.last_lap_time[i]:5.1f}s  best {best[i]:5.1f}s")
        lines.append(f"track seed {seed}  {t.length:.0f} m   [N]ew [R]estart [F]ollow [+/-] zoom [Space] pause")
        for k, s in enumerate(lines):
            screen.blit(font.render(s, True, (240, 240, 240)), (10, 10 + 22 * k))
        pygame.display.flip()
        clock.tick(int(1 / DT))


if __name__ == "__main__":
    main()
