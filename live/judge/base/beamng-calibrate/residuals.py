"""What the fitted model still gets wrong, by driving situation.
python residuals.py log.csv fit.json [--vehicle vehicle_proposed.py]

Runs 0.25 s windows and turns the end error into missing acceleration (log minus model):
ax: + = the real car accelerates more / brakes less.  ay, yaw: + = more into the turn (steer or yaw sign).
Only values marked * are worth reading (over 3 standard errors, and over 0.15 m/s^2 or 0.10 rad/s^2).
"""
import argparse, json, os
import numpy as np
import calibrate as C

def situations(win):
    v, vy, r = win["init"][:, 0], win["init"][:, 1], win["init"][:, 2]
    s, q = win["steer"].mean((1, 2)), win["pedal"].mean((1, 2)); st = np.abs(s) < .02; tu = np.abs(s) > .04
    lat = np.abs(v * r); slide = np.abs(np.arctan2(vy, np.maximum(v, .1))) > .2; ok = v > 5
    steady = np.ptp(win["steer"], axis=(1, 2)) + np.ptp(win["pedal"], axis=(1, 2)) < .15
    b = lambda lo, hi: (v >= lo) & (v < hi)
    S = {}
    for lo, hi in ((1, 8), (8, 16), (16, 24), (24, 32), (32, 99)): S[f"full throttle {lo}-{hi}"] = st & (q > .7) & b(lo, hi)
    S["part throttle"] = st & (q > .3) & (q <= .7) & b(1, 99)
    for lo, hi in ((5, 15), (15, 28), (28, 99)): S[f"coast {lo}-{hi}"] = st & (np.abs(q) < .02) & b(lo, hi)
    S["full brake"] = st & (q < -.9) & b(3, 99); S["part brake"] = st & (q < -.02) & (q > -.9) & b(3, 99)
    for lo, hi in ((0, 4), (4, 8), (8, 99)): S[f"turn, ay {lo}-{hi}"] = tu & ok & ~slide & (np.abs(q) < .25) & (lat >= lo) & (lat < hi)
    S["turn, fast >22"] = tu & ~slide & (np.abs(q) < .25) & (v > 22)
    S["turn + throttle"] = tu & ok & ~slide & (q > .4); S["turn + brake"] = tu & ok & ~slide & (q < -.1)
    S["sliding"] = ok & slide
    return {k: m & steady for k, m in S.items()}

def table(model, runs, dt, params, substeps=5, delay=None):
    w = C.make_windows(runs, dt, .25, delay=delay, substeps=substeps)
    pb = C.Problem(model, params, None, substeps, 3.0)
    e = -(pb.simulate(np.zeros((1, 0)), w)[0] - w["obs"])[:, :3, -2:].mean(2) / (.225)
    sg = np.sign(np.where(np.abs(w["steer"].mean((1, 2))) > .02, w["steer"].mean((1, 2)), w["init"][:, 2]))
    e = e * np.stack([np.ones_like(sg), sg, sg], 1)
    out = {}
    for k, m in situations(w).items():
        if m.sum() >= 6:
            x = e[m]; md = np.median(x, 0); se = 1.25 * 1.48 * np.median(np.abs(x - md), 0) / np.sqrt(m.sum())
            out[k] = (int(m.sum()), md, se)
    return out

def star(x, se, j): return "*" if abs(x) > max(3 * se, (.15, .15, .10)[j]) else " "

def show(t):
    print("%-22s%5s%10s%10s%10s" % ("situation (speed m/s)", "n", "ax", "ay", "yaw acc"))
    for k, (n, m, s) in t.items():
        print("%-22s%5d" % (k, n) + "".join("%9.2f%s" % (m[j], star(m[j], s[j], j)) for j in range(3)))

if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("csv"); a.add_argument("fit"); a.add_argument("--vehicle", default="")
    a = a.parse_args(); rep = json.load(open(a.fit))
    M = C.load_model(a.vehicle or rep["inputs"]["vehicle"]); runs, dt = C.read_runs([a.csv]); C.prepare(runs, dt)
    show(table(M, runs, dt, rep["values"], delay=rep.get("command_delay", {}).get("used_s")))
