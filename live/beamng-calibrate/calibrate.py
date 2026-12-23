#!/usr/bin/env python3
"""Fit VehicleBatch parameters to a BeamNG calibration log.

  python calibrate.py log.csv [more.csv ...] -o fit.json --mass 1520 --wheelbase 2.68

CSV (20 Hz): time,x,y,psi,vx,vy,r,delta,steer,pedal,manoeuvre,run  (optional ax,ay)
SI, y left, yaw anticlockwise, steer +1 = left, vx/vy at the centre of gravity.
steer/pedal in a row are the commands held from that row until the next one.
<csv>.meta.json, if present, may give mass, wheelbase, lf, track (command line wins).

Method: the log is cut into short windows, each started from the logged state. All
windows x all candidate parameter sets are simulated as one VehicleBatch, which gives a
finite-difference Jacobian per call; Levenberg-Marquardt in log-parameters, several starts.
A wide prior centred on PARAMS keeps parameters the data say nothing about at their base
value; they are then reported as not identified, never as a measurement.
"""
import argparse, csv, importlib.util, json, os, sys, time
import numpy as np
from scipy.signal import savgol_filter
from scipy.stats import t as student, wilcoxon

CH = ("vx", "vy", "r", "delta")
SIG0 = np.array([0.20, 0.10, 0.03, 0.01])      # starting residual scale per channel
SIGMIN = np.array([0.03, 0.03, 0.005, 0.002])  # and its floor
UPPER = {"E": 1.0, "fx_cap": 0.99}             # hard limits beyond the generic base/4 .. base*4
VLOW = 5.0      # below this the model blends to kinematics: vy, r say nothing about tyres
TAUS = np.geomspace(0.02, 0.6, 16)


def load_model(path):
    spec = importlib.util.spec_from_file_location("vehicle_model", path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


# ---------------------------------------------------------------- log -> windows
def read_runs(paths):
    """List of runs: dict of arrays on a uniform grid, plus 'name', 'id', 'dt'."""
    runs = []
    for path in paths:
        with open(path, newline="") as fh:
            rows = list(csv.DictReader(fh))
        need = ("time",) + CH + ("steer", "pedal")
        missing = [k for k in need if not rows or k not in rows[0]]
        if missing:
            raise SystemExit(f"{path}: empty or missing columns {missing}")
        num = [k for k in rows[0] if k not in ("manoeuvre", "run") and k is not None]
        a = {}
        for k in num:
            try: a[k] = np.array([float(q[k]) for q in rows])
            except (TypeError, ValueError):
                if k in need: raise SystemExit(f"{path}: non-numeric value in column {k}")
        if not all(np.isfinite(a[k]).all() for k in need):
            raise SystemExit(f"{path}: NaN or inf in the log")
        lab = [q.get("manoeuvre") or "?" for q in rows]
        rid = [q.get("run") or "0" for q in rows]
        t = a["time"]
        cut = [0] + [i for i in range(1, len(t)) if rid[i] != rid[i-1] or lab[i] != lab[i-1]
                     or t[i] <= t[i-1] or t[i] - t[i-1] > 0.5] + [len(t)]
        for i, j in zip(cut[:-1], cut[1:]):
            if j - i < 12: continue
            runs.append({k: v[i:j] for k, v in a.items()} | {"name": lab[i], "id": rid[i]})
    if not runs: raise SystemExit("no usable runs")
    dt = float(np.median(np.concatenate([np.diff(r["time"]) for r in runs])))
    dt = 0.05 if abs(dt - 0.05) < 0.002 else dt
    for r in runs:
        t = r["time"]
        # commands as events at their true times (cmd_time: when that row's command took effect, if logged)
        lag = np.clip(r["cmd_time"] - t, 0, 0.5) if "cmd_time" in r else np.zeros(len(t))
        # before the first row: controls released if the run starts from rest, else the first row's command
        z = 0.0 if r["vx"][0] < 0.5 else 1.0
        r["events"] = {"t": np.r_[t[0] - 10, t], "lag": np.r_[0, lag], "steer": np.r_[z * r["steer"][0], r["steer"]],
                       "pedal": np.r_[z * r["pedal"][0], r["pedal"]]}
        if np.abs(np.diff(t) - dt).max() > 0.1 * dt:   # jitter: put it on a uniform grid
            g = np.arange(t[0], t[-1] + 1e-9, dt)
            idx = np.clip(np.searchsorted(t, g + 1e-9) - 1, 0, len(t) - 1)
            for k, v in list(r.items()):
                if isinstance(v, np.ndarray):
                    r[k] = v[idx] if k in ("steer", "pedal") else np.interp(g, t, v)
            r["resampled"] = True
        r["dt"] = dt
    return runs, dt


def prepare(runs, dt, ref_offset=0.0, smooth=5):
    """Smoothed states for window starts, and load-transfer filter states for a grid of tau."""
    for r in runs:
        if "psi" in r:      # r logged as a backward difference of psi lags half a sample: re-derive it centred
            psi = np.unwrap(r["psi"])
            if np.sqrt(np.mean((np.diff(psi) / dt - r["r"][1:]) ** 2)) < 1e-3 < np.abs(r["r"]).max():
                r["r"] = np.gradient(psi, dt); r["r_rederived"] = True
        r["vy"] = r["vy"] + r["r"] * ref_offset
        n = len(r["vx"])
        sm = (lambda v, d=0: savgol_filter(v, smooth, 2, deriv=d, delta=dt)) if smooth >= 5 and n >= smooth \
            else (lambda v, d=0: np.gradient(v, dt) if d else v)
        r["init"] = {k: sm(r[k]) for k in CH}
        # accelerations from the states, not the ax/ay columns, so their origin does not matter
        ax = sm(r["vx"], 1) - r["init"]["vy"] * r["init"]["r"]
        ay = sm(r["vy"], 1) + r["init"]["vx"] * r["init"]["r"]
        # same first-order lag as the model (a_i holds over the step i-1 -> i)
        filt = np.zeros((2, len(TAUS), n))
        filt[:, :, 0] = np.array([ax[0], ay[0]])[:, None]
        q = 1 - np.exp(-dt / TAUS)
        for i in range(1, n):
            a = 0.5 * np.array([ax[i] + ax[i-1], ay[i] + ay[i-1]])[:, None]
            filt[:, :, i] = filt[:, :, i-1] + (a - filt[:, :, i-1]) * q
        r["filt"] = filt


DELAYS = ("steer", "brake", "throttle")

def delayed_commands(r, dt, delay, S):
    """steer, pedal in force during each of the S substeps of every step -> 2 arrays [N, S]."""
    ev = r["events"]; q = ev["pedal"]
    # a pedal event belongs to throttle or brake by its new value; a release by what is released
    side = np.where(q != 0, q, np.r_[q[0], q[:-1]])
    lag = {"steer": delay["steer"], "pedal": np.where(side > 0, delay["throttle"], delay["brake"])}
    at = r["time"][:, None] + (np.arange(S) + 0.5) * dt / S
    out = []
    for k in ("steer", "pedal"):
        te = np.maximum.accumulate(ev["t"] + ev["lag"] + lag[k])
        out.append(ev[k][np.clip(np.searchsorted(te, at, side="right") - 1, 0, len(te) - 1)])
    return out


def make_windows(runs, dt, length, stride=None, delay=None, substeps=5):
    delay = delay or dict.fromkeys(DELAYS, 0.0)
    T = int(round(length / dt)); S = int(round((stride or length) / dt))
    w = dict(steer=[], pedal=[], obs=[], init=[], filt=[], run=[], name=[])
    for ri, r in enumerate(runs):
        st, pe = delayed_commands(r, dt, delay, substeps)
        for i in range(0, len(r["vx"]) - T, S):
            if r["vx"][i:i+T+1].max() < 0.5: continue    # standing still
            w["steer"].append(st[i:i+T]); w["pedal"].append(pe[i:i+T])
            w["obs"].append([r[k][i+1:i+T+1] for k in CH])
            w["init"].append([r["init"][k][i] for k in CH])
            w["filt"].append(r["filt"][:, :, i]); w["run"].append(ri); w["name"].append(r["name"])
    if not w["run"]: raise SystemExit("no windows: runs shorter than --window?")
    out = {k: np.array(v) for k, v in w.items()}
    out["T"], out["dt"] = T, dt
    speed_ok = out["obs"][:, 0] > VLOW                      # W, T
    out["mask"] = np.stack([np.ones_like(speed_ok), speed_ok, speed_ok, np.ones_like(speed_ok)], 1)
    return out


def subset(win, sel):
    return {k: (v[sel] if isinstance(v, np.ndarray) else v) for k, v in win.items()}


# ---------------------------------------------------------------- simulation
class Problem:
    """Maps free log-parameters to full parameter sets and simulates them."""
    def __init__(self, model, fixed, wheelbase, substeps, prior_scale):
        self.M, self.substeps = model, substeps
        self.fixed, self.wheelbase = dict(fixed), wheelbase
        P = model.PARAMS
        self.names = list(P)
        for k, (b, f) in P.items():
            if (b == 0 or f == 0) and k not in self.fixed: self.fixed[k] = b
        self.free = [k for k in P if k not in self.fixed and not (wheelbase and k == "lr")]
        base = {k: P[k][0] for k in P}
        if wheelbase and "lf" in self.free:
            base["lf"] = wheelbase * P["lf"][0] / (P["lf"][0] + P["lr"][0])
        self.z0 = np.log([base[k] for k in self.free])
        self.sp = np.array([max(prior_scale * P[k][1], 0.15) for k in self.free])
        self.lo, self.hi = self.z0 - np.log(4), self.z0 + np.log(4)
        for i, k in enumerate(self.free):
            if k in UPPER: self.hi[i] = np.log(UPPER[k])
            if wheelbase and k == "lf": self.lo[i], self.hi[i] = np.log([.25*wheelbase, .75*wheelbase])
        self.sims = 0

    def full(self, Z):
        Z = np.atleast_2d(Z); K = len(Z)
        p = {k: np.full(K, float(v)) for k, v in self.fixed.items()}
        for i, k in enumerate(self.free): p[k] = np.exp(Z[:, i])
        if self.wheelbase and "lr" not in p: p["lr"] = self.wheelbase - p["lf"]
        return {k: p[k] for k in self.names}

    def simulate(self, Z, win):
        """-> predictions [K, W, 4, T]"""
        full = self.full(Z); K = len(full["mass"]); W, T = len(win["run"]), win["T"]
        n = K * W
        v = self.M.VehicleBatch(n, {k: np.repeat(a, W) for k, a in full.items()})
        for j, k in enumerate(CH): setattr(v, k, np.tile(win["init"][:, j], K).astype(float))
        # load-transfer state depends on the candidate's susp_tau: interpolate in the tau grid
        lt = np.log(np.clip(full["susp_tau"], TAUS[0], TAUS[-1]))
        g = (lt - np.log(TAUS[0])) / np.log(TAUS[1] / TAUS[0])
        i0 = np.clip(g.astype(int), 0, len(TAUS) - 2); fr = (g - i0)[None, :]
        f = win["filt"][:, :, i0] * (1 - fr) + win["filt"][:, :, i0 + 1] * fr      # W,2,K
        v.axf, v.ayf = f[:, 0].T.ravel().copy(), f[:, 1].T.ravel().copy()
        out = np.empty((K, W, 4, T))
        for t in range(T):
            st, pe = win["steer"][:, t], win["pedal"][:, t]; S = st.shape[1]; a = 0
            while a < S:        # one call per stretch of substeps with unchanged commands
                b = a + 1
                while b < S and np.array_equal(st[:, b], st[:, a]) and np.array_equal(pe[:, b], pe[:, a]): b += 1
                v.step(np.tile(st[:, a], K), np.tile(pe[:, a], K), win["dt"] * (b - a) / S, substeps=b - a)
                a = b
            for j, k in enumerate(CH): out[:, :, j, t] = getattr(v, k).reshape(K, W)
        self.sims += n
        return out

    def resid(self, Z, win, sig):
        e = (self.simulate(Z, win) - win["obs"][None]) / sig[None, None, :, None] * win["mask"][None]
        return np.nan_to_num(e, nan=1e3, posinf=1e3, neginf=-1e3).clip(-1e3, 1e3)


def robust(e):
    """Pseudo-Huber cost (sum over all but axis 0) and the IRLS sqrt-weights."""
    q = np.sqrt(1 + (e / 3.0) ** 2)
    return 18.0 * (q - 1).reshape(len(e), -1).sum(1), 1 / np.sqrt(q)


def jacobian(pb, z, win, sig, eps=0.004):
    P = len(z)
    E = pb.resid(np.vstack([z + eps * np.eye(P), z - eps * np.eye(P), z]), win, sig)
    return ((E[:P] - E[P:2*P]) / (2 * eps)).reshape(P, -1), E[-1]


def lm(pb, z, win, sig, iters=20, tol=1e-4):
    lam = 1e-2; prior = 1 / pb.sp ** 2
    cost = lambda e, zz: robust(e)[0] + (((zz - pb.z0) / pb.sp) ** 2).sum(-1)
    for it in range(iters):
        J, e = jacobian(pb, z, win, sig)
        c0 = cost(e[None], z[None])[0]
        rw = robust(e[None])[1].ravel(); Jw = J * rw
        H = Jw @ Jw.T + np.diag(prior); g = Jw @ (e.ravel() * rw) + (z - pb.z0) * prior
        lams = lam * np.array([1e-3, 3e-2, 1, 30, 1e3, 1e5])     # try all dampings in one batch
        cand = np.array([z - np.linalg.solve(H + l * np.diag(np.diag(H)), g) for l in lams])
        cand = np.clip(cand, np.maximum(pb.lo, z - 0.5), np.minimum(pb.hi, z + 0.5))
        c = cost(pb.resid(cand, win, sig), cand); b = int(np.argmin(c))
        if not c[b] < c0:
            if lams[-1] > 1e6: break
            lam = lams[-1]; continue
        lam = float(np.clip(lams[b], 1e-7, 1e6)); z = cand[b]
        if c0 - c[b] < tol * c0: c0 = c[b]; break
        c0 = c[b]
    return z, float(c0)


def channel_sigma(pb, z, win):
    e = pb.simulate(z, win)[0] - win["obs"]
    s = [np.sqrt(np.mean(np.clip(e[:, j][win["mask"][:, j]], -10*SIG0[j], 10*SIG0[j]) ** 2))
         if win["mask"][:, j].any() else SIG0[j] for j in range(4)]
    return np.maximum(s, SIGMIN)


# ---------------------------------------------------------------- uncertainty
def uncertainty(pb, z, win, sig):
    """Cluster-robust posterior covariance: samples in a window share one error history,
    so windows, not samples, are the independent units. Plus leave-one-run-out spread."""
    J, e = jacobian(pb, z, win, sig)
    P, W = len(z), len(win["run"])
    rw = robust(e[None])[1].ravel()
    Jw = (J * rw).reshape(P, W, -1); ew = (e.ravel() * rw).reshape(W, -1)
    s = np.einsum("pwt,wt->pw", Jw, ew)                       # score of each window
    Hw = np.einsum("pwt,qwt->wpq", Jw, Jw); H = Hw.sum(0)
    # each window's effective weight: data information is deflated by the score variance ratio
    prior = np.diag(1 / pb.sp ** 2)
    meat = s @ s.T
    # inflation: how much larger the real score variance is than the iid formula says
    d = np.sqrt(np.maximum(np.diag(H), 1e-12))
    infl = max(1.0, float(np.median(np.diag(meat) / d ** 2)))
    A = np.linalg.inv(H / infl + prior)                       # tempered posterior
    B = np.linalg.inv(H + prior)
    cov = np.maximum(np.diag(A), np.diag(B @ (meat + prior) @ B))
    # leave one run out, linearised: catches runs that disagree because the model is wrong
    # (only where the other runs still inform the parameter; otherwise it is reported as single-run)
    runs = np.unique(win["run"]); shifts = []; sole = [None] * P; sdA = np.sqrt(np.diag(A))
    if len(runs) > 2:
        for r in runs:
            k = win["run"] == r
            Hr = H - Hw[k].sum(0)
            sh = np.linalg.solve(Hr + prior, s[:, k].sum(1))
            only = np.sqrt(np.diag(np.linalg.inv(Hr / infl + prior))) > 3 * sdA
            for i in np.flatnonzero(only): sole[i] = int(r)
            shifts.append(np.where(only, 0, sh))
        jk = np.sqrt((len(runs) - 1) / len(runs) * (np.array(shifts) ** 2).sum(0))
    else: jk = np.zeros(P)
    return np.sqrt(cov), np.minimum(jk, pb.sp), A, sole


def rmse(pb, z, win):
    """Open-loop error over the windows, physical units, per channel (+ persistence baseline)."""
    e = pb.simulate(z, win)[0] - win["obs"]
    h = win["init"][:, :, None] - win["obs"]
    f = lambda x: {k: float(np.sqrt(np.mean(x[:, j][win["mask"][:, j]] ** 2))) if win["mask"][:, j].any() else None
                   for j, k in enumerate(CH)}
    return f(e), f(h)


# ---------------------------------------------------------------- command delay
SIGD = np.array([0.06, 0.06, 0.01, 0.004])

def find_delay(pb, runs, dt, window, usable, use_delta, log, max_delay=4):
    """1. refit at common delays of 0..max_delay samples, score each on runs it was not fitted to;
    2. from the best, solve jointly for all parameters and separate steer/brake/throttle delays."""
    same = lambda d: dict.fromkeys(DELAYS, d)
    def windows(delay, pick=None):
        w = make_windows(runs, dt, window, delay=delay, substeps=pb.substeps)
        if not use_delta: w["mask"][:, 3] = False
        return w if pick is None else subset(w, pick)
    w0 = windows(same(0.0)); jump = lambda a: np.abs(np.diff(a[:, :, 0], axis=1))[:, :-6]
    live = (jump(w0["steer"]).max(1) > .04) | (jump(w0["pedal"]).max(1) > .15)     # only changes reveal delay
    ok = np.isin(w0["run"], usable)
    def choose(g, n): return g[np.unique(np.linspace(0, len(g) - 1, min(n, len(g))).astype(int))] if len(g) else g
    pick = []
    for nm in sorted(set(w0["name"][ok])):
        g = ok & (w0["name"] == nm); pick += [choose(np.flatnonzero(g & live), 14), choose(np.flatnonzero(g & ~live), 5)]
    pick = np.sort(np.concatenate(pick)).astype(int)
    if live[pick].sum() < 4:
        return None, {"status": "cannot_tell", "reason": "hardly any command changes in the log"}
    # folds: alternate the runs of each manoeuvre
    fold = {}; count = {}
    for r in usable: nm = runs[r]["name"]; fold[r] = count.get(nm, len(count)) % 2; count[nm] = count.get(nm, len(count)) + 1
    fo = np.array([fold[r] for r in w0["run"][pick]])
    score = np.zeros((max_delay + 1, len(pick))); sol = []
    zf = [pb.z0, pb.z0]
    for d in range(max_delay + 1):
        w = windows(same(d * dt), pick)
        for f in (0, 1):
            fit_, test_ = fo != f, fo == f
            if not fit_.any() or not test_.any(): continue
            a = subset(w, fit_); c = robust(pb.resid(np.array([pb.z0, zf[f]]), a, SIGD))[0]
            zf[f] = lm(pb, [pb.z0, zf[f]][int(np.argmin(c))], a, SIGD, iters=8, tol=3e-3)[0]
            e = pb.resid(zf[f], subset(w, test_), SIGD)[0]
            score[d, test_] = robust(e)[0]
        sol.append(zf[0].copy())
    tot = score.sum(1); best = int(np.argmin(tot)); lv = live[pick]
    # paired rank test over the held-out windows with command changes: no single spin can decide it
    alike = [d for d in range(max_delay + 1) if d == best or
             wilcoxon(score[d, lv], score[best, lv], alternative="greater", zero_method="zsplit").pvalue > .01]
    # joint Gauss-Newton on parameters + three delays (seconds); replay resolves one substep
    h = dt / pb.substeps; D = np.full(3, best * dt); z = sol[best]; P = len(z); sd0 = 0.1
    asd = lambda D: dict(zip(DELAYS, np.round(np.maximum(D, 0) / h) * h))
    lam = 1e-3; info = None; cur = None
    for it in range(9):
        w = windows(asd(D), pick); J, e = jacobian(pb, z, w, SIGD); JD = []
        Dq = np.round(D / h) * h
        for c in range(3):
            up, dn = Dq.copy(), Dq.copy(); up[c] += h; dn[c] = max(0, dn[c] - h)
            JD.append(((pb.resid(z, windows(asd(up), pick), SIGD) - pb.resid(z, windows(asd(dn), pick), SIGD))[0]).ravel() / (up[c] - dn[c]))
        J = np.vstack([J, JD]); rw = robust(e[None])[1].ravel(); Jw = J * rw
        pr = np.r_[1 / pb.sp ** 2, np.full(3, 1 / sd0 ** 2)]; off = np.r_[z - pb.z0, Dq - best * dt]
        H = Jw @ Jw.T; g = Jw @ (e.ravel() * rw) + off * pr
        cur = robust(e[None])[0][0] + (off ** 2 * pr).sum(); info = (Jw, e.ravel() * rw, H, pr, Dq.copy(), z.copy())
        moved = False
        for l in (lam, 30 * lam, 1e3 * lam, 1e5 * lam):
            s = -np.linalg.solve(H + np.diag(pr) + l * np.diag(np.diag(H) + 1e-9), g)
            zn = np.clip(z + np.clip(s[:P], -.5, .5), pb.lo, pb.hi); Dn = np.clip(Dq + np.clip(s[P:], -dt, dt), 0, (max_delay + 1) * dt)
            Dn = np.round(Dn / h) * h
            cn = robust(pb.resid(zn, windows(asd(Dn), pick), SIGD))[0][0] + (np.r_[zn - pb.z0, Dn - best * dt] ** 2 * pr).sum()
            if cn < cur: moved = True; break
        if not moved: break
        lam = max(1e-6, l / 10); done = cur - cn < 1e-3 * cur and np.array_equal(Dn, Dq); z, D = zn, Dn
        if done: break
    Jw, ew, H, pr, D, z = info
    n = len(pick); s = np.einsum("pwt,wt->pw", Jw.reshape(P + 3, n, -1), ew.reshape(n, -1))
    B = np.linalg.inv(H + np.diag(pr)); cov = B @ (s @ s.T + np.diag(pr)) @ B; sd = np.sqrt(np.diag(cov))[P:]
    corr = cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
    chan = {}
    info_w = (Jw[P:].reshape(3, n, -1) ** 2).sum(2)
    for c, k in enumerate(DELAYS):
        # few windows carry the information (often 3 or 4 throttle changes): widen accordingly
        ne = max(1.5, info_w[c].sum() ** 2 / max((info_w[c] ** 2).sum(), 1e-12))
        s_ = float(np.hypot(min(sd0, sd[c] * np.sqrt(ne / (ne - 1)) * student.ppf(.841, ne - 1)), h / 2))
        o = {"seconds": round(float(D[c]), 4), "sd": round(s_, 4),
             "informative_windows": round(float(ne), 1),
             "status": "measured" if s_ < .012 else "rough" if s_ < .03 else "cannot_tell"}
        j = [q for q in np.argsort(-np.abs(corr[P + c, :P]))[:2] if abs(corr[P + c, q]) > .6]
        if j: o["trades_off_with"] = {pb.free[q]: round(float(corr[P + c, q]), 2) for q in j}
        chan[k] = o
    rep = {"status": "ok" if len(alike) == 1 or all(o["status"] == "measured" for o in chan.values()) else "ambiguous",
           "heldout_cost_by_samples": {d: round(float(tot[d]), 1) for d in range(max_delay + 1)},
           "best_samples": best, "samples_not_told_apart": alike, "by_channel": chan}
    if best == max_delay: rep["warning"] = "best delay is the largest one tried: the true delay may be longer"
    return {k: chan[k]["seconds"] if chan[k]["status"] != "cannot_tell" else best * dt for k in DELAYS}, rep


# ---------------------------------------------------------------- fit
def fit(model, runs, dt, fixed=None, wheelbase=None, window=1.5, holdout=(), starts=5, substeps=None,
        prior_scale=3.0, seed=0, smooth=5, ref_offset=0.0, max_windows=160, use_delta=True, cmd_delay=None,
        check_delay=True, log=print):
    fixed = dict(fixed or {}); t0 = time.time()
    if substeps is None: substeps = max(1, int(round(dt / 0.01)))   # same h = 0.01 s as training
    notes = []
    if "mass" not in fixed:
        fixed["mass"] = model.PARAMS["mass"][0]
        notes.append("mass not given. It cannot be found from motion alone: scaling mass, power, f_drive_max and cda "
                     "together leaves every trajectory unchanged. Mass is held at the model base, so power, "
                     "f_drive_max and cda are only right as ratios to it.")
    mass_known = not notes
    prepare(runs, dt, ref_offset, smooth)
    if any(q.get("r_rederived") for q in runs):
        notes.append("r in the log is a backward difference of psi (half a sample late): replaced by the centred one")
    known = {k: float(np.clip(v, 0, 0.5)) for k, v in (cmd_delay or {}).items() if k in DELAYS}; given = bool(known)
    delay = dict(dict.fromkeys(DELAYS, 0.0), **known); drep = {"status": "given" if given else "not_checked"}
    if check_delay:
        t1 = time.time()
        usable = [i for i, r in enumerate(runs) if str(r["id"]) not in holdout and r["name"] not in holdout]
        found, drep = find_delay(Problem(model, fixed, wheelbase, substeps, prior_scale), runs, dt, window, usable, use_delta, log)
        drep["seconds"] = round(time.time() - t1, 1)
        if found: delay = dict(found, **known)      # a control the probe could not measure comes from the log
        if given:
            drep["status"] = "given" if len(known) == 3 else "partly_given"; drep["given_s"] = known
            off = [f"{k}: given {1e3*delay[k]:.0f} ms, log says {1e3*o['seconds']:.0f} +/- {1e3*o['sd']:.0f}" for k, o in drep.get("by_channel", {}).items()
                   if k in known and o["status"] != "cannot_tell" and abs(o["seconds"] - delay[k]) > max(.02, 3 * o["sd"])]
            if off: notes.append("the log disagrees with the given command delay (" + "; ".join(off) + ")"
                                 + (". For throttle some gap is normal: engine lag looks like extra delay here" if any(x.startswith("throttle") for x in off) else ""))
    drep["used_s"] = delay
    if len(known) < 3 and check_delay:
        if "by_channel" not in drep: notes.append("command delay cannot be found from this log: 0 is assumed, not measured" + (", except where given" if known else ""))
        else:
            bad = [k for k, o in drep["by_channel"].items() if o["status"] == "cannot_tell" and k not in known]
            if bad: notes.append("this log cannot tell the delay of: " + ", ".join(bad) + f"; {1e3*drep['best_samples']*dt:.0f} ms (best common delay) is assumed")
            if drep["status"] == "ambiguous": notes.append(f"held-out runs cannot tell command delays of {drep['samples_not_told_apart']} samples apart")
            if any(o["seconds"] >= .015 for o in drep["by_channel"].values()):
                notes.append("commands act late: " + ", ".join(f"{k} {1e3*v:.0f} ms" for k, v in delay.items()) + ". Add this delay to training")
    if drep.get("warning"): notes.append(drep["warning"])
    win = make_windows(runs, dt, window, delay=delay, substeps=substeps)
    if not use_delta:
        win["mask"][:, 3] = False
        notes.append("delta is estimated, not measured: it is ignored as evidence and only starts each window; "
                     "treat steer_max, steer_rate and wheelbase-dependent values with suspicion")
    hold = np.array([str(runs[r]["id"]) in holdout or runs[r]["name"] in holdout for r in win["run"]])
    tr, te = subset(win, ~hold), subset(win, hold)
    if not len(tr["run"]): raise SystemExit("everything is held out")
    if len(tr["run"]) > max_windows:
        # equal quota per manoeuvre (short ones such as braking are kept whole), evenly spread in time
        left, keep = max_windows, []
        groups = sorted((np.flatnonzero(tr["name"] == q) for q in set(tr["name"])), key=len)
        for gi, g in enumerate(groups):
            q = min(len(g), left // (len(groups) - gi)); left -= q
            keep.append(g[np.unique(np.linspace(0, len(g) - 1, q).astype(int))])
        keep = np.sort(np.concatenate(keep))
        notes.append(f"used {len(keep)} of {len(tr['run'])} training windows (--max-windows)")
        tr = subset(tr, keep)
    pb = Problem(model, fixed, wheelbase, substeps, prior_scale)
    rng = np.random.default_rng(seed)
    # starts: the base set plus the best of a random screen on a third of the windows
    small = subset(tr, np.arange(0, len(tr["run"]), 3))
    Z = np.clip(pb.z0 + pb.sp * rng.uniform(-1, 1, (64, len(pb.z0))), pb.lo, pb.hi)
    c = robust(pb.resid(Z, small, SIG0))[0]
    Zs = [pb.z0] + list(Z[np.argsort(c)[:starts - 1]])
    log(f"{len(tr['run'])} training windows, {int(hold.sum())} held out, {len(pb.free)} free parameters")
    # short run from each start on the subset, then scale channels, then finish all on full data
    rough = [lm(pb, z, small, SIG0, iters=8)[0] for z in Zs]
    cr = robust(pb.resid(np.array(rough), tr, SIG0))[0]
    sig = channel_sigma(pb, rough[int(np.argmin(cr))], tr)
    ends = [lm(pb, rough[i], tr, sig, iters=12) for i in np.argsort(cr)[:3]]
    z = min(ends, key=lambda q: q[1])[0]
    sig = channel_sigma(pb, z, tr)
    z, cost = lm(pb, z, tr, sig, iters=12)
    log(f"fit done in {time.time()-t0:.1f} s; end costs {[round(q[1], 1) for q in ends]}")

    std, jk, A, sole = uncertainty(pb, z, tr, sig)
    near = np.array([q[0] for q in ends if q[1] < 1.05 * min(p[1] for p in ends)])
    spread = np.ptp(near, axis=0) / 2 if len(near) > 1 else np.zeros(len(z))
    tot = np.sqrt(std ** 2 + jk ** 2 + spread ** 2)
    ratio = tot / pb.sp
    corr = A / np.sqrt(np.outer(np.diag(A), np.diag(A)))
    e_all = rmse(pb, z, tr)[0]
    poor = [k for k, lim in (("vx", .6), ("vy", .5), ("r", .12)) if e_all[k] is not None and e_all[k] > lim]
    if poor: notes.insert(0, "POOR FIT: the model cannot reproduce this log (" + ", ".join(f"{k} off by {e_all[k]:.2f} RMS" for k in poor)
                          + "). Do not use these values; nothing is called identified. Check signs, units, delay, "
                          "drivetrain and assists first.")
    status = []
    for i, k in enumerate(pb.free):
        at_bound = z[i] < pb.lo[i] + 1e-3 or z[i] > pb.hi[i] - 1e-3
        verdict = "identified" if tot[i] < 0.07 or (ratio[i] < 0.2 and tot[i] < 0.12) else "weak" if ratio[i] < 0.6 else "not_identified"
        if poor and verdict == "identified": verdict = "weak"
        status.append("not_identified" if at_bound and k not in UPPER else verdict)
    # put unidentified parameters back at the model base and let the others re-settle around that;
    # the uncertainties stay those of the full fit, where they were still free
    lost = np.array([q == "not_identified" for q in status])
    if lost.any() and not lost.all():
        lo, hi = pb.lo.copy(), pb.hi.copy()
        zb = np.where(lost, pb.z0, z)
        pb.lo[lost] = pb.hi[lost] = pb.z0[lost]
        z = lm(pb, zb, tr, sig, iters=8)[0]
        pb.lo, pb.hi = lo, hi
    out = {}
    for i, k in enumerate(pb.free):
        base, frac = model.PARAMS[k]; val = float(np.exp(z[i])); verdict = status[i]
        if sole[i] is not None and verdict == "identified":
            verdict = "single_run"        # nothing to cross-check it against
        o = {"value": val, "status": verdict, "rel_std": round(float(tot[i]), 4), "base": base}
        if verdict == "not_identified":
            o["warning"] = "not a measurement: held at the model base"
            o["suggested_frac"] = float(max(frac, 0.02))
        else:
            # 2 sigma plus a floor for what the model cannot represent; weak ones keep at least the old range
            o["suggested_frac"] = round(float(np.clip(2 * tot[i], {"identified": 0.03, "single_run": frac / 2}.get(verdict, frac), 0.6)), 3)
        lohi = [o["value"] * (1 - o["suggested_frac"]), o["value"] * (1 + o["suggested_frac"])]
        if k in UPPER: lohi[1] = min(lohi[1], UPPER[k])
        o["range"] = lohi
        # centre and fraction of that range, so base * (1 + frac) also respects the hard limit
        o["params_entry"] = [o["value"], o["suggested_frac"]] if k not in UPPER else \
            [sum(lohi) / 2, (lohi[1] - lohi[0]) / (lohi[1] + lohi[0])]
        if verdict in ("weak", "not_identified"):
            j = [q for q in np.argsort(-np.abs(corr[i])) if q != i and abs(corr[i, q]) > 0.5][:3]
            if j: o["trades_off_with"] = {pb.free[q]: round(float(corr[i, q]), 2) for q in j}
        if sole[i] is not None and verdict != "not_identified":
            o["rests_on_one_run"] = f"{runs[sole[i]]['name']} (run {runs[sole[i]]['id']})"
        if k in ("power", "f_drive_max", "cda") and not mass_known: o["only_relative_to_mass"] = True
        out[k] = o
    full = {k: float(v[0]) for k, v in pb.full(z).items()}
    for k, o in out.items(): full[k] = o["value"]
    if wheelbase and "lr" not in pb.fixed:
        full["lr"] = wheelbase - full["lf"]
        out["lr"] = dict(out["lf"], value=full["lr"], base=model.PARAMS["lr"][0], note="= wheelbase - lf")
        out["lr"]["params_entry"] = [full["lr"], out["lr"]["suggested_frac"]]
        out["lr"]["range"] = [full["lr"]*(1-out["lr"]["suggested_frac"]), full["lr"]*(1+out["lr"]["suggested_frac"])]
    for k, v in pb.fixed.items():
        b, f = model.PARAMS[k]
        given = k in fixed and (k != "mass" or mass_known)
        out[k] = {"value": v, "status": "given" if given else "not_identified" if k == "mass" else "fixed",
                  "base": b, "suggested_frac": f if not given else min(f, 0.05)}
    zf = np.log([full[k] for k in pb.free])
    rep = {"parameters": {k: out[k] for k in pb.names}, "values": full,
           "PARAMS_suggested": {k: out[k].get("params_entry", [full[k], out[k]["suggested_frac"]]) for k in pb.names}, "notes": notes,
           "error": {"window_s": window, "note": "RMS over open-loop windows; vy, r only above 5 m/s", "train": {}, "holdout": {}}}
    for tag, w in (("train", tr), ("holdout", te)):
        if not len(w["run"]): continue
        for name in ["all"] + sorted(set(w["name"])):
            q = w if name == "all" else subset(w, w["name"] == name)
            a, h = rmse(pb, zf, q)
            rep["error"][tag][name] = {"fitted": a, "base_model": rmse(pb, pb.z0, q)[0], "no_change": h}
    rep["command_delay"] = drep
    for name in ("circle", "step_steer", "brake", "accel"):
        if name not in set(tr["name"]): notes.append(f"no '{name}' windows in the training data")
    rep["seconds"] = round(time.time() - t0, 1)
    return rep


def show(rep, truth=None):
    print(f"{'parameter':12s}{'value':>11s}{'+/-1sd':>8s}{'range+/-':>9s}  status" + ("            truth   error" if truth else ""))
    for k, o in rep["parameters"].items():
        line = f"{k:12s}{o['value']:11.4g}{100*o.get('rel_std', 0):7.1f}%{100*o['suggested_frac']:8.1f}%  {o['status']:15s}"
        if truth: line += f"{truth[k]:9.4g}{100*(o['value']/truth[k]-1) if truth[k] else 0:+7.1f}%"
        if o.get("trades_off_with"): line += "  trades off with " + ", ".join(o["trades_off_with"])
        if o.get("rests_on_one_run"): line += "  only from " + o["rests_on_one_run"]
        print(line)
    fm = lambda d: " ".join(f"{k}={d[k]:.3f}" if d[k] is not None else f"{k}=-" for k in CH)
    for tag in ("train", "holdout"):
        for name, q in rep["error"][tag].items():
            print(f"{tag:8s}{name:11s} fitted {fm(q['fitted'])} | base {fm(q['base_model'])}")
    q = rep["command_delay"]
    for k, o in q.get("by_channel", {}).items():
        print(f"delay {k:9s}{1e3*o['seconds']:4.0f} ms +/- {1e3*o['sd']:.0f}  {o['status']}  (used {1e3*q['used_s'][k]:.0f})")
    if "best_samples" in q: print("held-out cost by common delay in samples:", q["heldout_cost_by_samples"], "not told apart:", q["samples_not_told_apart"])
    for n in rep["notes"]: print("NOTE:", n)


def finite(text):
    value = float(text)
    if not np.isfinite(value):
        raise argparse.ArgumentTypeError(f"{text} is not a finite number")
    return value


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+"); ap.add_argument("-o", "--out", default="fit.json")
    ap.add_argument("--vehicle", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "vehicle.py"),
                    help="model file with PARAMS and VehicleBatch; any extra PARAMS in it are fitted too")
    ap.add_argument("--mass", type=finite); ap.add_argument("--wheelbase", type=finite)
    ap.add_argument("--fix", action="append", default=[], metavar="NAME=VALUE", help="hold any parameter")
    ap.add_argument("--holdout", default="", help="comma list of run ids or manoeuvre names kept out of the fit")
    ap.add_argument("--window", type=finite, default=1.5); ap.add_argument("--starts", type=int, default=5)
    ap.add_argument("--max-windows", type=int, default=160)
    ap.add_argument("--cmd-delay", default="auto", metavar="MS",
                    help="command delay in ms, or steer,brake,throttle in ms. auto (default): input_delay_s from the meta "
                         "if there, else found from the log. log: always from the log")
    ap.add_argument("--no-delay-check", action="store_true", help="skip the delay search (saves about half a minute)")
    ap.add_argument("--ref-offset", type=finite, default=0.0,
                    help="metres from the logged reference point forward to the CG (0 if logged at the CG)")
    ap.add_argument("--smooth", type=int, default=5, help="odd Savitzky-Golay length for window starts; 0 = off")
    a = ap.parse_args()
    model = load_model(a.vehicle)
    fixed, wb, use_delta = {}, a.wheelbase, True
    for path in a.csv:
        mp = path + ".meta.json"
        if not os.path.exists(mp): continue
        meta = json.load(open(mp))
        use_delta &= meta.get("delta_source") != "estimated"
        num = lambda k: isinstance(meta.get(k), (int, float)) and meta[k] > 0
        for k in ("mass", "track"):
            if num(k): fixed[k] = float(meta[k])
        if num("wheelbase") and not wb: wb = float(meta["wheelbase"])
        if num("lf") and wb: fixed["lf"] = float(meta["lf"])
    if a.mass: fixed["mass"] = a.mass
    for f in a.fix:
        k, v = f.split("=", 1)
        if k not in model.PARAMS: raise SystemExit(f"unknown parameter {k}")
        fixed[k] = float(v)
        if not np.isfinite(fixed[k]): raise SystemExit(f"--fix {k}: not a finite number")
    if wb and "lr" in fixed: fixed.setdefault("lf", wb - fixed["lr"])
    if wb and "lf" in fixed: fixed.setdefault("lr", wb - fixed["lf"])
    runs, dt = read_runs(a.csv)
    given = None
    for path in a.csv:      # measured by the probe
        if a.cmd_delay == "auto" and os.path.exists(path + ".meta.json"):
            q = json.load(open(path + ".meta.json")).get("input_delay_s")
            if isinstance(q, dict): given = {k: float(q[k]) for k in DELAYS if isinstance(q.get(k), (int, float))} or None
            elif isinstance(q, (int, float)): given = dict.fromkeys(DELAYS, float(q))
    if a.cmd_delay not in ("auto", "log"):
        q = [float(x) / 1000 for x in a.cmd_delay.split(",")]
        if not all(np.isfinite(q)): raise SystemExit("--cmd-delay: not a finite number")
        if len(q) not in (1, 3): raise SystemExit("--cmd-delay: one number, or steer,brake,throttle")
        given = dict(zip(DELAYS, q * (3 if len(q) == 1 else 1)))
    rep = fit(model, runs, dt, fixed, wb, a.window, tuple(x for x in a.holdout.split(",") if x), a.starts,
              smooth=a.smooth, ref_offset=a.ref_offset, max_windows=a.max_windows, use_delta=use_delta,
              cmd_delay=given, check_delay=not a.no_delay_check)
    rep["inputs"] = {"csv": a.csv, "fixed": fixed, "wheelbase": wb, "cmd_delay": given,
                     "vehicle": a.vehicle, "log_dt": dt}
    with open(a.out, "w") as fh: json.dump(rep, fh, indent=1)
    show(rep); print("wrote", a.out)


if __name__ == "__main__":
    main()
