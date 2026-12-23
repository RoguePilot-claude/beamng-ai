"""Item f: the ENTRY's bridge_core.calibrate run through its command line (bridge_core.main) with default limits on cars A, B, C of the limit study,
fitted with the original calibrate.py, compared with the study's *_80_300_adapt results.
python fit.py ENTRY CAR OUTDIR"""
import contextlib, csv, io, json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
entry, c, out = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path[:0] = [os.path.join(entry, "beamng-bridge"), os.path.join(HERE, "original/beamng-calibrate"), HERE]
import bridge_core as B  # noqa: E402  (the entry's)
import test_bridge_e2e as E, vehicle_proposed as VP, calibrate as C, test_calibrate as TC  # noqa: E402,E401
import study  # noqa: E402  (only car() and compare())

truth, delay = study.car(c)
E.TRUTH.clear(); E.TRUTH.update(truth); E.DELAY[:] = delay
path = os.path.join(out, c + ".csv")
class Backend:          # the defaults live on the command line, so go through bridge_core.main()
    __name__ = "bench_backend"

    @staticmethod
    def add_arguments(ap):
        pass

    @staticmethod
    def open_bridge(a):
        b = E.GripBridge(E.GripCar())
        b.deterministic = True
        return b


argv = ["calibrate", "--out", path]
if os.environ.get("FIT_LIMITS"):      # for checking this script only
    v, d = os.environ["FIT_LIMITS"].split(",")
    argv += ["--max-speed", v, "--max-distance", d]
sys.stdin = io.StringIO("\n" * 5)
with contextlib.redirect_stdout(io.StringIO()):
    B.main(argv, Backend)
rows = list(csv.DictReader(open(path)))
rng = np.random.default_rng("ABC".index(c) + 1)
for r in rows:
    for k in ("x", "y", "psi", "vx", "vy", "r", "delta"):
        r[k] = float(r[k]) + rng.normal(0, TC.NOISE.get(k, 0))
with open(path, "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
fj = os.path.join(out, c + ".json")
sys.argv = ["calibrate", path, "--vehicle", os.path.join(HERE, "original/beamng-calibrate/vehicle_proposed.py"), "-o", fj]
with contextlib.redirect_stdout(io.StringIO()):
    C.main()
rep = json.load(open(fj))
ref = json.load(open(os.path.join(HERE, "ref", c + "_80_300_adapt.res")))
rank = {"given": 3, "measured": 3, "fixed": 3, "identified": 3, "weak": 1, "not_identified": 0}
worse, rows_out = [], []
for k, o in rep["parameters"].items():
    s, s0 = o["status"], ref["status"].get(k)
    t = truth.get(k)
    e = 100 * abs(rep["values"][k] / t - 1) if t else 0.0
    e0 = 100 * abs(ref["values"][k] / t - 1) if t else 0.0
    bad = rank.get(s, 0) < rank.get(s0, 0) or e > 1.5 * e0 + 3
    rows_out.append(f"{k} {s} {e:.1f}% (ref {s0} {e0:.1f}%)")
    if bad and k != "steer_rate":
        worse.append(rows_out[-1])
used = [rep["command_delay"]["used_s"][k] for k in C.DELAYS]
dl = max(abs(a - b) for a, b in zip(used, delay))
dl0 = max(abs(a - b) for a, b in zip(ref["used"], delay))
if dl > dl0 + 0.02:
    worse.append(f"delay error {dl * 1000:.0f} ms (ref {dl0 * 1000:.0f} ms)")
poor = any(x.startswith("POOR") for x in rep["notes"])
top = max(math.hypot(float(r["vx"]), float(r["vy"])) for r in rows) * 3.6
runs = {}
for r in rows:
    runs.setdefault(r["run"], []).append((float(r["x"]), float(r["y"])))
longest = max(math.dist(q[0], max(q, key=lambda p: math.dist(q[0], p))) for q in runs.values())
print("FIT " + json.dumps(dict(worse=worse, poor=poor, all=rows_out, top=round(top, 1),
      dist=round(longest))))
