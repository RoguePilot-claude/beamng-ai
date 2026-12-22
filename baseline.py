"""Classic controller: pure-pursuit steering + curvature-based speed profile.

Sanity-checks the physics and gives a lap-time baseline the RL policy must beat.
Run directly for a headless benchmark: python baseline.py
"""
import numpy as np

from track import SPACING
from vehicle import G


class Baseline:
    def __init__(self, env, lat_g=0.85, brake_g=0.8):
        self.env = env
        prof = []
        for t in env.bank.tracks:
            v = np.minimum(np.sqrt(lat_g * G / np.maximum(np.abs(t.curvature), 1e-4)), 60.0)
            for _ in range(2):  # backward pass twice to handle wrap-around
                for i in range(t.n - 1, -1, -1):
                    nxt = v[(i + 1) % t.n]
                    v[i] = min(v[i], np.sqrt(nxt ** 2 + 2 * brake_g * G * SPACING))
            prof.append(v)
        self.profile = np.concatenate(prof)

    def act(self):
        e, c = self.env, self.env.car
        v = c.vx
        ld = 8.0 + 0.5 * np.maximum(v, 0.0)  # v < 0 when sliding backwards after a spin
        gi = e.bank.idx(e.track_id, e.idx + np.round(ld / SPACING).astype(int))
        d = e.bank.points[gi] - np.stack([c.x, c.y], 1)
        py = -d[:, 0] * np.sin(c.psi) + d[:, 1] * np.cos(c.psi)
        L = c.p["lf"] + c.p["lr"]
        delta = np.arctan(L * 2 * py / ld ** 2)
        gs = e.bank.idx(e.track_id, e.idx + np.round((3 + 0.4 * v) / SPACING).astype(int))
        pedal = np.clip(0.6 * (self.profile[gs] - v), -1, 1)
        # traction control: keep drive force within ~60% of rear-axle grip
        p = c.p
        rear_grip = p["mu"] * p["mass"] * G * p["lf"] / L
        avail = np.minimum(p["f_drive_max"], p["power"] / np.maximum(v, 1.0))
        pedal = np.minimum(pedal, 0.6 * rear_grip / avail)
        return np.stack([np.clip(delta / c.p["steer_max"], -1, 1), pedal], 1)


class SteadyBaseline(Baseline):
    """Slower corners, and pedals limited to the grip that cornering leaves over.

    The classic baseline spins under power out of corners on about half the tracks.
    """

    def __init__(self, env, lat_g=0.5, brake_g=0.5, throttle_share=0.35):
        super().__init__(env, lat_g, brake_g)
        self.throttle_share = throttle_share

    def act(self):
        act = super().act()
        c, p = self.env.car, self.env.car.p
        L = p["lf"] + p["lr"]
        curv = np.tan(np.abs(act[:, 0]) * p["steer_max"]) / L
        lat = np.maximum(c.vx ** 2 * curv, np.abs(c.vx * c.r)) / (p["mu"] * G)
        left = np.sqrt(1 - np.minimum(lat, 1.0) ** 2)  # friction circle
        rear_grip = p["mu"] * p["mass"] * G * p["lf"] / L
        avail = np.minimum(p["f_drive_max"], p["power"] / np.maximum(c.vx, 1.0))
        act[:, 1] = np.clip(act[:, 1], -np.maximum(left, 0.2), self.throttle_share * left * rear_grip / avail)
        return act


BASELINES = {"classic": Baseline, "steady": SteadyBaseline}


if __name__ == "__main__":
    from env import RaceVecEnv
    env = RaceVecEnv(n_envs=32, n_tracks=32, seed=123, randomize=False, random_start=False,
                     max_steps=4000)
    env.reset()
    env.track_id[:] = np.arange(32)
    env.idx[:] = 0
    for k, t in enumerate(env.bank.tracks):
        env.car.x[k], env.car.y[k], env.car.psi[k] = *t.points[0], t.heading[0]
    env._project()
    ctl = Baseline(env)
    laps = [[] for _ in range(32)]
    crashes = 0
    vmax = 0.0
    for step in range(4000):
        env.step_async(ctl.act())
        _, _, done, infos = env.step_wait()
        vmax = max(vmax, env.car.vx.max())
        for i in range(32):
            if done[i]:
                crashes += infos[i].get("crashed", False)
            if not np.isnan(env.last_lap_time[i]) and (not laps[i] or laps[i][-1] != env.last_lap_time[i]):
                laps[i].append(env.last_lap_time[i])
    nan = any(np.isnan(getattr(env.car, a)).any() for a in env.car.STATE)
    done_laps = [l[0] for l in laps if l]
    print(f"tracks with a full lap: {len(done_laps)}/32, crashes: {crashes}, NaN: {nan}")
    print(f"vmax {vmax*3.6:.0f} km/h; mean first-lap {np.mean(done_laps):.1f}s" if done_laps else "no laps")
    for k in range(0, 32, 8):
        t = env.bank.tracks[k]
        print(f"  track {k}: {t.length:.0f} m, laps {[round(x,1) for x in laps[k]]}")
