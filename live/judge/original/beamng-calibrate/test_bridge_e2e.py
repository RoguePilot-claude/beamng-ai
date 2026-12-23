"""End to end: Lin Sonnet's real calibrate() driving a fake car with tyre limits -> CSV -> calibrate.py.
python test_bridge_e2e.py [out.csv] [steer,brake,throttle delay in ms]     (needs ../beamng-bridge)"""
import math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "beamng-bridge")]
import bridge_core, fake_car, vehicle_proposed as VP, calibrate as C

DELAY = [0., 0., 0.]           # s: steer, brake, throttle
OFF = 0.2                      # CG is this far ahead of the reference node
TRUTH = {k: b for k, (b, f) in VP.PARAMS.items()}
TRUTH.update(mass=1580., yaw_k2=1.62, lf=1.30, lr=1.45, track=1.6, mu=1.06, B=11., C=1.85, power=170e3, f_drive_max=8200.,
             cg_h=.50, brake_bias=.62, steer_max=.60, steer_rate=1.9, E=.93, fx_cap=.94, cda=.68, crr=.013, roll_split=.6)

class Sensors(dict):
    def __init__(s, car): super().__init__(state={}, electrics={}); s.car = car
    def poll(s, *names):
        v = s.car.v; psi, r = float(v.psi[0]), float(v.r[0]); c, q = math.cos(psi), math.sin(psi)
        vx, vy = float(v.vx[0]), float(v.vy[0]) - r*OFF
        s["state"] = {"time": s.car.t, "dir": (c, q, 0.), "up": (0., 0., 1.),
                      "pos": (float(v.x[0]) - OFF*c, float(v.y[0]) - OFF*q, .2), "vel": (vx*c - vy*q, vx*q + vy*c, 0.)}
        s["electrics"] = {"gear": "D" if s.car.gear == 2 else "N", "steering_input": s.car.steering}

class GripCar(fake_car.FakeCar):
    def __init__(s):
        super().__init__(); s.sensors = Sensors(s); s.stop()
    def stop(s): s.q = []; s.v = VP.VehicleBatch(1, {k: np.array([a]) for k, a in TRUTH.items()})
    def advance(s, dt):
        q = -(s.brake + s.pb) if s.brake + s.pb > 0 else s.throttle*(s.gear == 2)
        side = q if q else (s.q[-1][2] if s.q else 0.)
        s.q = (s.q + [(s.t + DELAY[0], "s", -s.steering), (s.t + DELAY[2 if side > 0 else 1], "q", q)])[-24:]
        now = lambda k, t: next((e[2] for e in reversed(s.q) if e[1] == k and e[0] <= t + 1e-9), 0.)
        for j in range(10):
            s.v.step(np.array([now("s", s.t)]), np.array([now("q", s.t)]), dt/10, substeps=1); s.t += dt/10
    def queue_lua_command(s, chunk, response=False):
        psi, d = float(s.v.psi[0]), float(s.v.delta[0]); c, q = math.cos(psi), math.sin(psi); out = []
        for n, fx, ly, turn in (("FL", TRUTH["lf"], .8, d), ("FR", TRUTH["lf"], -.8, d), ("RL", -TRUTH["lr"], .8, 0), ("RR", -TRUTH["lr"], -.8, 0)):
            fx += OFF
            out.append({"name": n, "axle": [-math.sin(psi + turn), math.cos(psi + turn), 0], "mid": [fx*c - ly*q, fx*q + ly*c, 0]})
        return out
    def get_center_of_gravity(s): return (float(s.v.x[0]), float(s.v.y[0]), .5)
    def get_mass_properties(s): return {"total_mass": TRUTH["mass"]}

class GripBridge(fake_car.FakeBridge):
    def teleport_to_start(s): s.car.stop()

if __name__ == "__main__":
    import json
    out = sys.argv[1] if len(sys.argv) > 1 else "e2e.csv"
    if len(sys.argv) > 2: DELAY[:] = [float(x)/1000 for x in sys.argv[2].split(",")]
    b = GripBridge(GripCar()); b.deterministic = True; b.select_drive(); b.probe_wheels(); b.measure_cg(); bridge_core.calibrate(b, out)
    print("meta:", {k: json.load(open(out + ".meta.json")).get(k) for k in ("mass", "wheelbase", "lf", "track", "delta_source")})
    runs, dt = C.read_runs([out])
    for r in runs:
        slip = np.degrees(np.arctan2(np.abs(r["vy"]), r["vx"]))*(np.hypot(r["vx"], r["vy"]) > 3); k = np.flatnonzero(slip > 34.4)
        print(f"run {r['id']:>3s} {r['name']:11s} {len(r['vx'])*dt:5.1f} s  top {r['vx'].max():4.1f} m/s  peak slip {slip.max():3.0f} deg  last speed {np.hypot(r['vx'][-1], r['vy'][-1]):4.1f}"
              + (f"  SPIN, cut {(len(slip)-1-k[0])*dt:.2f} s after it" if len(k) else ""))
