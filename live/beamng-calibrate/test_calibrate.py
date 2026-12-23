"""Synthetic check of calibrate.py: known car -> noisy 20 Hz log -> fit -> compare.
python test_calibrate.py [n_cars] [vehicle.py]   (default 2 cars, about a minute)

Truth is simulated at h = 1 ms while the fit uses h = 10 ms, so the fit also has to
live with a small model error. It is still the same equations: this proves the fitter,
not that the model can represent a BeamNG car.
"""
import contextlib, csv, io, multiprocessing, os, sys, tempfile, time
import numpy as np
import calibrate as C

HERE = os.path.dirname(os.path.abspath(__file__))
NOISE = dict(vx=.03, vy=.03, r=.005, delta=.002)
DT = 0.05
BRAKE_TURN = os.environ.get("BRAKE_TURN", "1") == "1"

POWER_TURN = os.environ.get("POWER_TURN", "1") == "1"


def drive(M, p, name, run, vx0, steer, pedal, T, rng, rows, vset=None, delay=None):
    v = M.VehicleBatch(1, {k: np.array([a]) for k, a in p.items()}); v.vx[:] = vx0
    lag = delay or dict.fromkeys(C.DELAYS, 0.); ev = []      # truth: commands take effect late, to 5 ms
    def acting(t, k):
        q = [e[2] for e in ev if e[1] == k and e[0] <= t + 1e-9]
        return q[-1] if q else 0. if vx0 < .5 else [e[2] for e in ev if e[1] == k][0]
    for i in range(int(T / DT)):
        t = i * DT
        s = float(steer(t)); q = float(pedal(t))
        if vset: q = float(np.clip(.15 + .4 * (vset(t) - v.vx[0]), -.3, .6))   # speed hold
        o = {k: getattr(v, k)[0] + rng.normal(0, NOISE.get(k, 0)) for k in ("x", "y", "psi", "vx", "vy", "r", "delta")}
        rows.append(dict(time=round(100 * run + t, 3), **o, steer=s, pedal=q, manoeuvre=name, run=run))
        side = q if q else (ev[-1][2] if ev else 0.)
        ev += [(t + lag["steer"], "s", s), (t + lag["throttle" if side > 0 else "brake"], "q", q)]; ev = ev[-24:]
        for j in range(10):
            v.step(np.array([acting(t + j * .005, "s")]), np.array([acting(t + j * .005, "q")]), .005, substeps=5)
        if name == "brake" and v.vx[0] < .1: break


def make_log(M, p, path, rng, delay=None):
    R, n = [], [0]
    def go(*a, **k): n[0] += 1; drive(M, p, a[0], n[0], *a[1:], rng, R, delay=delay, **k)
    z = lambda t: 0.
    go("accel", 0., z, lambda t: 1. if t < 15 else 0., 25.)
    go("accel", 0., z, lambda t: .5, 10.)
    go("brake", 28., z, lambda t: -1. if t > .7 else 0., 6.)
    go("brake", 28., z, lambda t: -.4 if t > .7 else 0., 9.)
    for s in (.10, -.10, .2, -.2, .35):
        L = p["lf"] + p["lr"]; top = 1.15 * np.sqrt(p["mu"] * 9.81 * L / (abs(s) * p["steer_max"]))
        go("circle", 6., lambda t, s=s: s, z, 16., vset=lambda t, top=top: 6 + (top - 6) * t / 14)
    for s in (.08, -.15, .25):
        go("step_steer", 16.7, lambda t, s=s: s * (t > .6), lambda t: .1, 4.)
    if BRAKE_TURN:      # not in the first agreed manoeuvre list; see README
        for s, b, v0 in ((.08, -.25, 24.), (-.12, -.5, 22.), (.15, -.35, 18.)):
            go("brake_turn", v0, lambda t, s=s: s * (t > .5), lambda t, b=b: b if t > 1.5 else .1, 5.)
    if POWER_TURN:
        for s, q in ((.12, .8), (-.12, .5)):
            go("power_turn", 12., lambda t, s=s: s * (t > .5), lambda t, q=q: q if t > 1.5 else .1, 4.5)
    # held out: manoeuvres the fit never sees
    go("slalom", 18., lambda t: .18 * np.sin(2.5 * t), lambda t: .25, 8.)
    go("trail_brake", 26., lambda t: .10 * (t > .5), lambda t: -.35 if t > 1 else .1, 3.5)
    go("mixed", 14., lambda t: .15 * np.sign(np.sin(1.3 * t)), lambda t: .35 * np.sin(.9 * t), 10.)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(R[0])); w.writeheader(); w.writerows(R)
    return len(R)


def one_car(job):
    c, model_path = job
    M = C.load_model(model_path); bad, stats = [], []
    out = []; say = lambda *a: out.append(" ".join(map(str, a)))
    rng = np.random.default_rng(100 + c)
    truth = {k: float(v[0]) for k, v in M.sample_params(1, rng).items()}
    # even cars have no delay; odd ones a different one for each control
    delay = dict(zip(C.DELAYS, (0., 0., 0.) if c % 2 == 0 else np.round(rng.uniform(.02, .16, 3), 2)))
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "log.csv"); n = make_log(M, truth, path, rng, delay)
        runs, dt = C.read_runs([path])
    say(f"\n=== car {c}: {n} rows ({n*DT:.0f} s of driving)")
    rep = C.fit(M, runs, dt, {"mass": truth["mass"]}, truth["lf"] + truth["lr"],
                holdout=("slalom", "trail_brake", "mixed"), log=say)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): C.show(rep, truth)
    say("\n".join(l for l in buf.getvalue().splitlines() if not l.startswith("holdout")))
    say(f"fit time {rep['seconds']} s, delay search {rep['command_delay']['seconds']} s; true delays " + ", ".join(f"{k} {1e3*x:.0f} ms" for k, x in delay.items()))
    for k, o in rep["command_delay"]["by_channel"].items():
        if o["status"] == "measured" and abs(o["seconds"] - delay[k]) > max(.015, 3 * o["sd"]):
            bad.append(f"car {c}: {k} delay called measured, {1e3*o['seconds']:.0f} ms, true {1e3*delay[k]:.0f}")
    for k, o in rep["parameters"].items():
        if o["status"] in ("identified", "single_run", "weak"):
            e = abs(o["value"] / truth[k] - 1)
            stats.append((k, o["status"], e, e / o["rel_std"], e <= o["suggested_frac"]))
            if o["status"] == "identified" and e > max(.10, 3 * o["rel_std"]):
                bad.append(f"car {c}: {k} called identified but {100*e:.0f}% off")
    # floor: the TRUE parameters replayed at the fit's step size (noise + step-size error)
    pb = C.Problem(M, truth, None, 5, 3.0); w = C.make_windows(runs, dt, 1.5, delay=delay); held = []
    for name in ("slalom", "trail_brake", "mixed"):
        h = rep["error"]["holdout"][name]
        tr = C.rmse(pb, np.zeros((1, 0)), C.subset(w, w["name"] == name))[0]
        say(f"  held out {name:11s} " + "  ".join(
            f"{k}: fitted {h['fitted'][k]:.3f} true-params {tr[k]:.3f} base {h['base_model'][k]:.3f}" for k in ("vx", "vy", "r")))
        for k in ("vx", "vy", "r"):
            held.append((name, k, h["fitted"][k], tr[k], h["base_model"][k]))
            if h["fitted"][k] > max(2 * tr[k], .5 * h["base_model"][k]):
                bad.append(f"car {c}: held-out {name} {k} {h['fitted'][k]:.3f}")
    return "\n".join(out), bad, stats, held


def main():
    cars = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    path = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.path.join(HERE, "vehicle.py")
    t0 = time.time()
    with multiprocessing.get_context("spawn").Pool(2) as pool:
        res = pool.map(one_car, [(c, path) for c in range(cars)], chunksize=1)
    bad, S, H = [], [], []
    for text, b, s, h in res: print(text); bad += b; S += s; H += h
    zs = np.array([s[3] for s in S])
    print(f"\n{len(S)} fitted values: |error|/sd median {np.median(zs):.2f}, within 1 sd {np.mean(zs<1):.0%}, "
          f"within 2 sd {np.mean(zs<2):.0%}, truth inside the suggested range {np.mean([s[4] for s in S]):.0%}")
    for st in ("identified", "single_run", "weak"):
        e = [s[2] for s in S if s[1] == st]
        if e: print(f"  {st:11s} n={len(e):3d} median |error| {100*np.median(e):.1f}%  worst {100*max(e):.1f}%")
    for k in ("vx", "vy", "r"):
        q = np.array([h[2:] for h in H if h[1] == k])
        print(f"  held-out {k}: median RMS fitted {np.median(q[:,0]):.3f}, true params {np.median(q[:,1]):.3f}, base {np.median(q[:,2]):.3f}")
    print(f"total {time.time()-t0:.0f} s;", "FAILED checks:\n  " + "\n  ".join(bad) if bad else "all checks passed")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
