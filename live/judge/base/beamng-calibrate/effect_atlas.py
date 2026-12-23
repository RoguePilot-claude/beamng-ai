"""Add one unmodelled effect to a synthetic car, fit the plain model, show what is left over.
python effect_atlas.py [effect ...]"""
import contextlib, io, multiprocessing, os, sys, tempfile, time
import numpy as np
import calibrate as C, residuals as R, test_calibrate as T
SRC = open(os.path.join(C.os.path.dirname(os.path.abspath(__file__)), "vehicle_proposed.py")).read()
FX = "            fx = np.clip(fx, "; FF = "            ff = f_drive"; MU = "            mu = p[\"mu\"]"; MZ = "            mz = "; AX = "            ax = "
EFFECTS = {
 "none (control)": [],
 "gears + shift gaps": [(FF, """            top = np.array([13., 22., 32., 43., 60.]); gi = np.minimum(np.searchsorted(top, vx), 4); rho = np.clip(vx/top[gi], .1, 1)
            low = np.r_[-9., top][gi]
            f_drive = throttle*np.minimum(p["f_drive_max"], p["power"]*(1.9*rho - .95*rho**2)/np.maximum(vx, 1.))*(vx - low > .8)
""")],
 "engine braking 0.6 m/s2": [(FX, "            fx[2:] = fx[2:] - .6*m*rolling/2*(throttle < .02)\n")],
 "locked differential": [(FX, """            sl = 40e3*(self.r*wy[2:])/np.maximum(np.abs(vx), 2.)
            fx[2:] = fx[2:] + np.clip(sl, -.5*fmax[2:], .5*fmax[2:])
""")],
 "open diff (weak wheel limits both)": [(FX, "            lim = p[\"fx_cap\"]*np.minimum(fmax[2], fmax[3]); fx[2:] = np.where(fx[2:] > 0, np.minimum(fx[2:], lim), fx[2:])\n")],
 "downforce ClA=1.0": [(MU, "            fz = fz + .6*1.0*vx**2/4\n")],
 "ABS 0.80, no TCS 0.98": [(FX, "            fx = np.maximum(fx, -.80*fmax); p = dict(p, fx_cap=np.full_like(vx, .98))\n")],
 "TCS 0.70": [(FX, "            fx = np.minimum(fx, .70*fmax)\n")],
 "locking/spinning wheels (0.8 grip)": [(FX, "            over = np.abs(fx) > p[\"fx_cap\"]*fmax; fmax = np.where(over, .8*fmax, fmax)\n")],
 "ESC": [(AX, """            r_ref = vx*np.tan(d)/L; r_ref = np.sign(r_ref)*np.minimum(np.abs(r_ref), .9*p["mu"]*G/np.maximum(vx, 3.))
            ex = self.r - r_ref; act = np.clip((np.abs(ex) - .08)/.1, 0, 1)*(np.abs(self.r) > np.abs(r_ref))*(vx > 5)
            resist_esc = act*2500.; m_esc = -act*np.sign(ex)*4000.
"""), ("            self.r = self.r + mz / iz * h", None)],
 "engine lag 0.15 s": [("            f_drive = throttle", "            if not hasattr(self, 'lag_'): self.lag_ = throttle.copy()\n            self.lag_ = self.lag_ + (throttle - self.lag_)*h/.15\n"),
                      ("            ff = f_drive", "            f_drive = self.lag_*np.minimum(p[\"f_drive_max\"], p[\"power\"]/np.maximum(np.abs(vx), 1.0))\n")],
 "100 ms command delay": "delay",
}
def patched(edits):
    s = SRC
    for a, add in edits:
        assert s.count(a) == 1, a
        s = s.replace(a, (add + a) if add else "            mz = mz + m_esc; ax = ax - resist_esc/m; self.vx = self.vx - resist_esc/m*h\n" + a)
    ns = {}; exec(s, ns); return type("M", (), {k: staticmethod(v) if callable(v) and not isinstance(v, type) else v for k, v in ns.items() if k in ("VehicleBatch", "PARAMS", "sample_params")})
def one(name):
    t0 = time.time(); ed = EFFECTS[name]; plain = C.load_model(os.path.join(os.path.dirname(os.path.abspath(__file__)), "vehicle_proposed.py"))
    M = patched([] if ed == "delay" else ed); truth = {k: b for k, (b, f) in plain.PARAMS.items()}
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "l.csv"); T.make_log(M, truth, f, np.random.default_rng(1), dict.fromkeys(C.DELAYS, .1 if ed == "delay" else 0.)); runs, dt = C.read_runs([f])
    rep = C.fit(plain, runs, dt, {"mass": truth["mass"], "track": truth["track"]}, 2.7, holdout=("slalom", "trail_brake", "mixed"), starts=3, log=lambda *a: 0)
    t = R.table(plain, runs, dt, rep["values"], delay=rep["command_delay"]["used_s"]); out = [f"\n### {name}  ({time.time()-t0:.0f} s)"]
    out.append("fitted values moved: " + (", ".join(f"{k} {100*(o['value']/truth[k]-1):+.0f}%" + ("" if o["status"] == "identified" else f" ({o['status']})") for k, o in rep["parameters"].items()
               if truth[k] and o["status"] not in ("given", "fixed") and abs(o["value"]/truth[k]-1) > .05) or "none over 5%"))
    a, b = rep["error"]["train"], rep["error"]["holdout"]
    out.append("window RMS vx/vy/r: " + "; ".join(f"{k} {q['fitted']['vx']:.2f}/{q['fitted']['vy']:.2f}/{q['fitted']['r']:.3f}" for x in (a, b) for k, q in x.items() if k != "all"))
    out.append("starred residuals: " + ("; ".join(f"{k}: " + " ".join(f"{c}{m[j]:+.2f}" for j, c in enumerate(("ax", "ay", "yaw")) if R.star(m[j], s[j], j) == "*")
               for k, (n, m, s) in t.items() if any(R.star(m[j], s[j], j) == "*" for j in range(3))) or "none"))
    out.append("delay found, ms: " + ", ".join(f"{k} {1e3*o['seconds']:.0f}" for k, o in rep["command_delay"]["by_channel"].items()) + "; " + ("POOR FIT flagged" if any("POOR" in n for n in rep["notes"]) else "no POOR FIT flag"))
    return "\n".join(out)
if __name__ == "__main__":
    names = sys.argv[1:] or list(EFFECTS)
    with multiprocessing.get_context("spawn").Pool(2) as p:
        for x in p.imap(one, names): print(x, flush=True)
