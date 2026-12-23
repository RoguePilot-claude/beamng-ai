"""Speed/distance limits vs calibrate.py fit quality. python study.py [case ...]"""
import contextlib, csv, io, json, math, os, sys, multiprocessing, traceback
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.path.join(HERE, "..")
sys.path[:0] = [os.path.join(W, "beamng-calibrate"), os.path.join(W, "beamng-bridge")]
import bridge_core as B, test_bridge_e2e as E, vehicle_proposed as VP, calibrate as C, test_calibrate as TC

OUT = os.path.join(HERE, "out"); BASE_REC = B.Recorder
E2E = dict(E.TRUTH)

def car(c):
    """A = the e2e test's car, no delay; B, C = random cars with random delays (as test_calibrate)."""
    if c == "A": return dict(E2E), (0., 0., 0.)
    rng = np.random.default_rng({"B": 101, "C": 103}[c])
    t = {k: float(v[0]) for k, v in VP.sample_params(1, rng).items()}
    return t, tuple(float(x) for x in np.round(rng.uniform(.02, .16, 3), 2))

def make_recorder(vlim, dlim, mode, log):
    """mode: lit = stop and brake at a limit (braking recorded); nobrake = braking not recorded;
    adapt = speed targets lowered to the limit, distance limit still cuts."""
    class Rec(BASE_REC):
        def new_run(s, m):
            super().new_run(m); s.dist = 0.; s.top = 0.; s.cut = None
            s.info = dict(name=m, run=s.run, cut=None, dist=0., top=0.)
            log.append(s.info)
        def drive(s, policy, seconds):
            if s.cut: return
            hit = [None]
            def p(st, t):
                v = math.hypot(st["vx"], st["vy"])
                if v >= vlim - 1e-9 and mode != "adapt": hit[0] = "speed"
                elif s.dist >= dlim: hit[0] = "dist"
                if hit[0]: return None
                cmd = policy(st, t)
                if cmd is None: return None
                s.dist += v * s.dt; s.top = max(s.top, v); s.info.update(dist=s.dist, top=s.top)
                return cmd
            super().drive(p, seconds)
            if hit[0]:
                s.cut = hit[0]; s.info["cut"] = hit[0]
                stop = lambda st, t: None if math.hypot(st["vx"], st["vy"]) < .5 else (0., -1.)
                if mode == "nobrake":
                    s.b.send(0., -1.); s.b.step(3.0); s.pending = None
                else:
                    super().drive(stop, 30)
    return Rec

def record(truth, delay, vlim_kmh, dlim, mode, path, seed):
    E.TRUTH.clear(); E.TRUTH.update(truth); E.DELAY[:] = delay
    vlim = vlim_kmh / 3.6 if vlim_kmh else 1e9; dlim = dlim or 1e9
    log = []
    saved = (B.straight_to, B.until_top_speed, B.circle)
    if mode == "adapt" and vlim < 1e8:
        cap = vlim - 0.5
        st0, top0, ci0 = saved
        B.straight_to = lambda v: st0(min(v, cap))
        def top(pedal):
            p = top0(pedal); return lambda s, t: None if s["vx"] >= cap else p(s, t)
        def circ(steer):
            p = ci0(steer); at = [None]
            def q(s, t):
                c = p(s, t)
                if s["vx"] >= cap - 1 and at[0] is None: at[0] = t
                if c is None or (at[0] is not None and t > at[0] + 3): return None
                return c[0], B.hold_speed(min(3. + .5 * t, cap), s["vx"])
            return q
        B.until_top_speed, B.circle = top, circ
    B.Recorder = make_recorder(vlim, dlim, mode, log)
    try:
        b = E.GripBridge(E.GripCar()); b.deterministic = True; b.select_drive(); b.probe_wheels(); b.measure_cg()
        with contextlib.redirect_stdout(io.StringIO()): B.calibrate(b, path)
    finally:
        B.Recorder = BASE_REC; B.straight_to, B.until_top_speed, B.circle = saved
    rows = list(csv.DictReader(open(path)))
    rng = np.random.default_rng(seed)
    for r in rows:
        for k in ("x", "y", "psi", "vx", "vy", "r", "delta"):
            r[k] = float(r[k]) + rng.normal(0, TC.NOISE.get(k, 0))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
    return log, len(rows)

def vehicle(p):
    return VP.VehicleBatch(1, {k: np.array([float(p[k])]) for k in VP.PARAMS})

def drive_commands(truth, kmh):
    """22 s: hold speed, lane changes, two bends near 4 m/s2, brake to half, pull away."""
    v0 = kmh / 3.6; L = truth["lf"] + truth["lr"]; cmds = []
    a = vehicle(truth); a.vx[:] = v0
    bend = lambda ay: ay * L / (v0 * v0 * truth["steer_max"])
    for i in range(440):
        t = i * .05; vx = float(a.vx[0])
        st = (bend(2.5) * math.sin(2 * math.pi * (t - 2) / 3) if 2 <= t < 8 else
              bend(4.0) if 9 <= t < 12 else -bend(4.0) if 12.5 <= t < 15 else 0.)
        pe = -0.4 if 16 <= t < 18 and vx > v0 / 2 else float(np.clip(.15 + .4 * (v0 - vx), -.3, .6))
        cmds.append((st, pe)); a.step(np.array([st]), np.array([pe]), .05)
    return cmds

def run_drive(p, delay, cmds, v0, reset=None):
    """-> [N,5] x,y,psi,vx,vy. reset: full state list of the reference, reloaded every 3 s."""
    v = vehicle(p); v.vx[:] = v0; out = []; states = []
    ev = []
    for i, (st, pe) in enumerate(cmds):
        if reset and i % 60 == 0 and i:
            for k in v.STATE: setattr(v, k, reset[i-1][k].copy())
        t = i * .05; side = pe if pe else 1.
        ev.append((t, st, pe))
        for j in range(5):
            tj = t + (j + .5) * .01
            def act(lag, col):
                q = [e[col] for e in ev[-12:] if e[0] + lag <= tj]
                return q[-1] if q else cmds[0][col-1]
            s = act(delay[0], 1)
            q = act(delay[1], 2)
            if q >= 0: q = act(delay[2], 2)
            v.step(np.array([s]), np.array([q]), .01, substeps=1)
        states.append({k: getattr(v, k).copy() for k in v.STATE})
        out.append([float(getattr(v, k)[0]) for k in ("x", "y", "psi", "vx", "vy")])
    return np.array(out), states

def compare(truth, tdel, fitted, fdel):
    res = {}
    for kmh in (50, 80):
        cmds = drive_commands(truth, kmh); v0 = kmh / 3.6
        ref, st = run_drive(truth, tdel, cmds, v0)
        opn, _ = run_drive(fitted, fdel, cmds, v0)
        seg, _ = run_drive(fitted, fdel, cmds, v0, reset=st)
        d = np.hypot(*(seg - ref)[:, :2].T); ends = d[59::60]
        do = np.hypot(*(opn - ref)[:, :2].T)
        dv = np.hypot(opn[:, 3], opn[:, 4]) - np.hypot(ref[:, 3], ref[:, 4])
        res[str(kmh)] = dict(pos3_med=float(np.median(ends)), pos3_max=float(ends.max()),
                             spd_rms=float(np.sqrt(np.mean(dv**2))), spd_max=float(np.abs(dv).max()), pos22=float(do[-1]))
    return res

def case(name):
    os.environ["OMP_NUM_THREADS"] = "1"
    try:
        c, v, d, mode = name.split("_"); v, d = int(v), int(d)
        truth, delay = car(c); path = os.path.join(OUT, name + ".csv")
        log, n = record(truth, delay, v, d, mode, path, {"A": 1, "B": 2, "C": 3}[c])
        fj = os.path.join(OUT, name + ".json")
        sys.argv = ["calibrate", path, "--vehicle", os.path.join(W, "beamng-calibrate", "vehicle_proposed.py"), "-o", fj]
        with contextlib.redirect_stdout(io.StringIO()) as buf: C.main()
        open(os.path.join(OUT, name + ".txt"), "w").write(buf.getvalue())
        rep = json.load(open(fj))
        fdel = [rep["command_delay"]["used_s"][k] for k in C.DELAYS]
        res = dict(name=name, rows=n, truth=truth, delay=delay, values=rep["values"], used=fdel,
                   status={k: o["status"] for k, o in rep["parameters"].items()},
                   delay_status={k: o["status"] for k, o in rep["command_delay"].get("by_channel", {}).items()},
                   poor=any(x.startswith("POOR") for x in rep["notes"]), notes=rep["notes"], runs=log,
                   compare=compare(truth, delay, rep["values"], fdel))
        json.dump(res, open(os.path.join(OUT, name + ".res"), "w"))
        return name + " ok"
    except BaseException:
        return name + " FAIL " + traceback.format_exc()[-1500:]


def cases():
    out = []
    for c in "ABC":
        out.append(f"{c}_0_0_lit")
        for v in (60, 80, 100, 130):
            for d in (300, 600, 1000):
                out += [f"{c}_{v}_{d}_lit", f"{c}_{v}_{d}_adapt"]
        out += [f"{c}_80_600_nobrake", f"{c}_100_1000_nobrake"]
    return out

if __name__ == "__main__":
    todo = [x for x in (sys.argv[1:] or cases()) if not os.path.exists(os.path.join(OUT, x + ".res"))]
    with multiprocessing.get_context("spawn").Pool(2) as pool:
        for m in pool.imap_unordered(case, todo): print(m, flush=True)
