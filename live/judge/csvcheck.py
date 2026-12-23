"""Run the ORIGINAL calibrate once (no limits, car A) and print its CSV columns and run->manoeuvre map."""
import contextlib, csv, io, json, os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "base/beamng-bridge"), os.path.join(HERE, "original/beamng-calibrate")]
import bridge_core as B, test_bridge_e2e as E  # noqa: E402,E401
p = os.path.join(tempfile.mkdtemp(), "r.csv")
b = E.GripBridge(E.GripCar()); b.deterministic = True; b.select_drive(); b.probe_wheels(); b.measure_cg()
with contextlib.redirect_stdout(io.StringIO()):
    B.calibrate(b, p)
rows = list(csv.DictReader(open(p)))
json.dump(dict(columns=list(rows[0]), runs={r["run"]: r["manoeuvre"] for r in rows}), open(os.path.join(HERE, "ref/csv.json"), "w"))
print("coasting rows", sum(float(r["pedal"]) == 0 and abs(float(r["vx"])) > 5 for r in rows), sorted({r["manoeuvre"] for r in rows if float(r["pedal"]) == 0 and float(r["vx"]) > 5}))
