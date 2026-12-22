"""Why does a policy fail? Runs evaluate.py's benchmark with recording and groups the failures.

  python analyze.py --model models/run2/final.zip [--randomize] [--off-margin 1.0]
      [--mirror] [--symmetric] [--baseline] [--track-seed 999] [--csv failures.csv]

--mirror     flips every track left-right exactly (same corners, opposite hand)
--symmetric  averages the policy with its own mirror image (tests handedness bias)
"""
import argparse
import copy
import csv
from collections import Counter

import numpy as np
from stable_baselines3 import PPO

import evaluate
from car import add_car_arguments, car_from_args, env_options, mismatch
from env import DT, LOOK, OBS_DIM, RaceVecEnv
from track import Track
from vehicle import G

WINDOW = int(round(1.5 / DT))
CORNER = 0.01  # 1/m: tighter than 100 m radius counts as a corner
CH = ("v", "beta", "slip_f", "slip_r", "e", "steer", "pedal", "curv", "delta", "ahead")
FLIP = np.ones(OBS_DIM)
FLIP[[1, 2, 3, 4, 6, 7]] = -1
FLIP[10 + len(LOOK):] = -1


class Recorder(RaceVecEnv):
    """Records the state each action was chosen in, plus the offset each episode ended at."""
    last = None

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        Recorder.last = self
        self.log, self.end = [], {}

    def step_wait(self):
        c, p = self.car, self.car.p
        vx = np.maximum(np.abs(c.vx), 1.0)  # vx < 0 when sliding backwards
        ahead = self.bank.curvature[self.bank.idx(self.track_id[:, None], self.idx[:, None] + np.arange(26))]  # next 50 m
        row = np.stack([c.vx, np.where(np.hypot(c.vx, c.vy) > 1, np.arctan2(c.vy, c.vx), 0.0), c.delta - np.arctan2(c.vy + c.r * p["lf"], vx),
                        -np.arctan2(c.vy - c.r * p["lr"], vx), self.e, self._actions[:, 0],
                        self._actions[:, 1], self.bank.curvature[self.bank.idx(self.track_id, self.idx)],
                        c.delta / p["steer_max"], ahead[np.arange(self.n), np.abs(ahead).argmax(1)]])
        mu = p["mu"].copy()
        out = super().step_wait()
        self.log.append(row)
        for i in np.flatnonzero(out[2]):
            self.end.setdefault(i, (len(self.log), out[3][i]["terminal_observation"][6], out[3][i]["crashed"], mu[i]))
        return out


class Symmetric:
    def __init__(self, model):
        self.m = model

    def predict(self, obs, deterministic=True):
        a, b = self.m.predict(obs, deterministic=True)[0], self.m.predict((obs * FLIP).astype(np.float32), deterministic=True)[0]
        return (a + b * [-1, 1]) / 2, None


def mirror(t):
    m = copy.copy(t)
    m.points, m.heading, m.curvature = t.points * [1, -1], -t.heading, -t.curvature
    return m


def classify(w, end_e, crashed, mu):
    """w: channels x window. Returns (cause, corner side, exit side)."""
    d = dict(zip(CH, w))
    k = d["curv"][-1]
    if abs(k) < CORNER:  # left the road just after a corner: blame that corner
        k = d["curv"][np.argmax(np.abs(d["curv"]))]
    early = abs(k) < CORNER <= abs(d["ahead"][-1])  # still on the straight, corner coming up
    if early:
        k = d["ahead"][-1]
    corner = "straight" if abs(k) < CORNER else ("left" if k > 0 else "right")
    side = "-" if corner == "straight" else ("inside" if end_e * k > 0 else "outside")
    if not crashed:
        cause = "stalled"
    elif np.abs(d["slip_r"]).max() > 0.20 and np.abs(d["beta"]).max() > 0.20:
        cause = "spin/oversteer"
    elif side == "inside":
        cause = "turned in too early" if early else "cut the inside"
    elif corner == "straight":
        cause = "drifted off a straight"
    elif np.abs(d["slip_f"][-10:]).max() > 0.15 or (d["v"][-10:] ** 2 * np.abs(d["curv"][-10:])).max() > mu * G:
        cause = "too fast, ran wide"
    else:
        cause = "ran wide with grip to spare"
    return cause, corner, side


def analyse(tracks, model, randomize, off_margin, csv_path=None, options=None):
    evaluate.RaceVecEnv = Recorder
    try:
        res = evaluate.run(tracks, model, randomize, off_margin, options=options)
    finally:
        evaluate.RaceVecEnv = RaceVecEnv
    env, n = Recorder.last, len(tracks)
    log = np.stack(env.log)  # step, channel, car
    stop = np.array([int(round(r / DT)) if np.isfinite(r) else env.end[i][0] if np.isnan(r) else len(log)
                     for i, r in enumerate(res)])
    print(f"finished {np.isfinite(res).sum()}/{n}, failed {np.isnan(res).sum()}, timed out {np.isinf(res).sum()}, "
          f"mean lap {res[np.isfinite(res)].mean() if np.isfinite(res).any() else float('nan'):.1f}s")

    rows, fails = [], []
    for i in np.flatnonzero(np.isnan(res)):
        t, end_e, crashed, mu = env.end[i]
        w = log[max(0, t - WINDOW):t, :, i].T
        hw = tracks[i].half_width
        cause, corner, side = classify(w, end_e, crashed, mu)
        d = dict(zip(CH, w))
        fails.append(dict(track=i, t=round(t * DT, 1), cause=cause, corner=corner, side=side,
                          kmh=round(d["v"][-1] * 3.6), slip_f=round(np.abs(d["slip_f"]).max(), 3),
                          slip_r=round(np.abs(d["slip_r"]).max(), 3), radius=round(1 / max(np.abs(d["curv"]).max(), 1e-4)),
                          wheels_off_s=round((np.abs(d["e"]) > hw - 0.9).sum() * DT, 2), hw=round(hw, 1),
                          pedal=round(d["pedal"][-10:].mean(), 2), steer_sd=round(d["steer"].std(), 2)))
        rows += [[i, cause, corner, side, round((k - w.shape[1]) * DT, 2), *np.round(w[:9, k], 4)] for k in range(w.shape[1])]
    print("causes:", dict(Counter(f["cause"] for f in fails).most_common()))
    print("corner/side:", dict(Counter(f"{f['corner']} {f['side']}" for f in fails).most_common()))
    for f in fails[:12]:
        print("  ", " ".join(f"{k}={v}" for k, v in f.items()))
    if csv_path and rows:
        with open(csv_path, "w", newline="") as fh:
            csv.writer(fh).writerows([["track", "cause", "corner", "side", "t", *CH[:9]], *rows])

    # everything below: all driving up to each car's finish or failure
    live = np.arange(len(log))[:, None] < stop[None]
    c = {k: log[:, j] for j, k in enumerate(CH)}
    hw = np.array([t.half_width for t in tracks])
    for name, sgn in (("left", 1), ("right", -1)):
        m = live & (c["curv"] * sgn > CORNER)
        if not m.any():
            continue  # nobody got as far as such a corner
        km = (c["v"] * m).sum() * DT / 1000
        nf = sum(f["corner"] == name for f in fails)
        inside = (c["e"] * sgn / hw)[m]
        print(f"{name:5s} corners: {km:.1f} km, {nf} failures ({nf / max(km, 1e-9):.2f}/km), offset toward inside "
              f"mean {inside.mean():+.2f} p95 {np.quantile(inside, .95):+.2f} of half-width, "
              f"wheels off {(np.abs(c['e']) > hw - 0.9)[m].mean():.1%}, mean {c['v'][m].mean() * 3.6:.0f} km/h")
    both = live[1:] & live[:-1]
    ds = np.diff(c["steer"], axis=0)
    straight = both & (np.abs(c["curv"][1:]) < 0.003)
    rev = (ds[1:] * ds[:-1] < 0) & (np.abs(ds[1:]) > 0.05) & (np.abs(ds[:-1]) > 0.05) & both[1:]
    print(f"steering: mean |change| per 50 ms {np.abs(ds[both]).mean():.3f} (straights {np.abs(ds[straight]).mean():.3f}), "
          f"jerky reversals {rev.sum() / both[1:].sum() / DT:.2f}/s, mean bias on straights {c['steer'][1:][straight].mean():+.3f}, "
          f"offset on straights {c['e'][1:][straight].mean():+.2f} m")
    return res, fails


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/run2/final.zip")
    ap.add_argument("--tracks", type=int, default=100)
    ap.add_argument("--track-seed", type=int, default=999, help="999 = the tracks evaluate.py uses")
    ap.add_argument("--off-margin", type=float, default=0.0)
    ap.add_argument("--csv", default=None, help="write the last 1.5 s of every failure here")
    for f in ("randomize", "mirror", "symmetric", "baseline"):
        ap.add_argument("--" + f, action="store_true")
    add_car_arguments(ap)
    a = ap.parse_args()
    car = car_from_args(a)
    if not a.baseline and (warning := mismatch(a.model, car, (a.obs_delay_ms / 1000, a.obs_delay_spread_ms / 1000))):
        print(warning)
    rng = np.random.default_rng(a.track_seed)
    tracks = [Track.random(rng) for _ in range(a.tracks)]
    if a.mirror:
        tracks = [mirror(t) for t in tracks]
    model = None if a.baseline else PPO.load(a.model, device="cpu")
    analyse(tracks, Symmetric(model) if a.symmetric else model, a.randomize, a.off_margin, a.csv, env_options(car, a))
