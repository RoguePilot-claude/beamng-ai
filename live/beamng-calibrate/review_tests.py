"""Evidence for the review of vehicle.py. Run: python review_tests.py [module]"""
import sys, importlib
import numpy as np
M = importlib.import_module(sys.argv[1] if len(sys.argv) > 1 else "vehicle")
G = 9.81

def car(n=1, **state):
    v = M.VehicleBatch(n, M.sample_params(n, randomize=False))
    for k, a in state.items(): setattr(v, k, np.full(n, float(a)))
    return v
def f(x): return np.array2string(np.asarray(x), precision=3, suppress_small=True)

print("== T0 signs: left steer at 15 m/s gives +r, +y, +psi, ay>0, right tyres loaded")
v = car(vx=15.)
for _ in range(20): v.step(np.array([.1]), np.array([.05]), .05)
print("  r %s y %s psi %s ayf %s" % (f(v.r), f(v.y), f(v.psi), f(v.ayf)))
Lb = v.p["lf"] + v.p["lr"]
print("  small-angle understeer check: r=%s, neutral-steer v*delta/L=%s" % (f(v.r), f(v.vx*v.delta/Lb)))

print("== T1 mass scaling: (mass, power, f_drive_max, cda) all x1.4 -> identical trajectory?")
a, b = car(vx=20.), car(vx=20.)
for k in ("mass", "power", "f_drive_max", "cda"): b.p[k] = b.p[k]*1.4
rng = np.random.default_rng(0); worst = 0
for i in range(200):
    s, q = rng.uniform(-.3, .3, 1), rng.uniform(-1, 1, 1)
    a.step(s, q, .05); b.step(s, q, .05)
    worst = max(worst, *(abs(getattr(a, k)-getattr(b, k)).max() for k in M.VehicleBatch.STATE))
print("  max state difference over 10 s: %.2e" % worst)

print("== T2 lateral tyre curve, fraction of peak vs slip angle")
al = np.array([.05, .109, .2, .35, .5, .8, 1.57])
B, C, E = 10., 1.9, .97
print("  alpha      ", f(al))
print("  no E term  ", f(np.sin(C*np.arctan(B*al))))
print("  E = 0.97   ", f(np.sin(C*np.arctan(B*al - E*(B*al-np.arctan(B*al))))))

print("== T3 sliding sideways: vx=1.9, vy=15 (broadside), one 0.05 s call, no pedals")
v = car(vx=1.9, vy=15.); v.step(np.zeros(1), np.zeros(1), .05)
print("  vy after 0.05 s: %s (friction alone could remove at most ~0.5 m/s)" % f(v.vy))
v = car(vx=8., vy=12., r=2.5); s0 = np.hypot(8, 12); t = 0
hist = []
while t < 3 and np.hypot(v.vx, v.vy)[0] > .5:
    s1 = np.hypot(v.vx, v.vy)[0]; v.step(np.zeros(1), np.zeros(1), .05); t += .05
    hist.append((np.hypot(v.vx, v.vy)[0]-s1)/.05)
print("  spin from 14.4 m/s: speed<0.5 after %.2f s, peak deceleration %.0f m/s^2" % (t, -min(hist)))

print("== T4 step-size dependence: same inputs, substeps 5 vs 10/20/200 (h=10/5/2.5/0.25 ms)")
def roll(sub, vx0, st, pd, T=3., **kw):
    v = car(vx=vx0, **kw)
    out = []
    for i in range(int(round(T/.05))):
        v.step(np.array([st(i*.05)]), np.array([pd(i*.05)]), .05, substeps=sub); out.append([v.vx[0], v.vy[0], v.r[0], v.x[0], v.y[0]])
    return np.array(out)
cases = {
 "step steer 60km/h": (16.7, lambda t: .15*(t > .3), lambda t: .1),
 "limit corner 25m/s": (25., lambda t: .25*(t > .3), lambda t: .2),
 "slalom 20 m/s": (20., lambda t: .2*np.sin(4*t), lambda t: .3),
 "corner @4.2 m/s": (4.2, lambda t: .8*(t > .3), lambda t: .02),
}
for name, (vx0, st, pd) in cases.items():
    ref = roll(200, vx0, st, pd)
    print("  %-20s" % name, "  ".join("sub%d: max|dr|=%.4f pos=%.3fm" % (s, abs(roll(s, vx0, st, pd)-ref)[:, 2].max(),
          np.hypot(*(roll(s, vx0, st, pd)-ref)[-1, 3:])) for s in (5, 10, 20)))
print("  fastest linear mode at h=10 ms: vy rate = sum(BC*mu*Fz)/(m v), yaw rate = sum(BC*mu*Fz*l^2)/(Iz v)")
for vv in (2., 5., 10.):
    print("   v=%4.1f  h*rate_vy=%.2f  h*rate_yaw=%.2f  (explicit Euler limit 2)" % (vv, .01*19*G/vv, .01*19*G*(1.5*1.2**2+1.2*1.5**2)/2.7/1.5/vv))

print("== T5 low-speed launch at full lock (steer=1) from rest, 3 s: speed reached")
for q in (.1, .2, .25, .3, .5):
    v0, v1 = car(delta=.55), car()
    for _ in range(60): v0.step(np.ones(1), np.full(1, q), .05); v1.step(np.zeros(1), np.full(1, q), .05)
    print("  pedal %.2f: full lock vx=%s  straight vx=%s" % (q, f(v0.vx), f(v1.vx)))

print("== T6 full brake from 30 m/s with a small disturbance r=0.1 rad/s, steer=0")
for q in (-1., -.6, -.4):
    v = car(vx=30., r=.1); pk = 0
    for i in range(120):
        v.step(np.zeros(1), np.full(1, q), .05)
        if v.vx[0] > 5: pk = max(pk, abs(np.arctan2(v.vy, v.vx))[0])
    print("  pedal %.1f: final heading %s deg, peak sideslip above 5 m/s %.1f deg" % (q, f(np.degrees(v.psi)), np.degrees(pk)))
m, L = 1450., 2.7
print("  rear axle at 1 g decel: brake demand %.2f mg, load %.2f mg" % (1.1*.35, 1.2/L - .55/L))

print("== T7 full throttle in a corner: rear lateral capacity left")
for vx0 in (10., 15., 20., 30.):
    v = car(vx=vx0); 
    for _ in range(10): v.step(np.array([.05]), np.ones(1), .05)
    fz_r = m*G*1.2/L/2 + m*v.axf*.55/L/2; fx = min(7500, 140e3/v.vx[0])/2
    mu = 1-.12*(fz_r/(m*G/4)-1); u = np.minimum(fx/(mu*fz_r), .98)
    print("  vx=%4.1f: rear fx use %s of fmax -> lateral capacity %s" % (v.vx[0], f(u), f(np.sqrt(1-u**2))))
for cap in (.98, .95, .9, .85): print("  cap %.2f -> lateral capacity %.2f" % (cap, np.sqrt(1-cap**2)))
for q in (0., .3, .5, 1.):
    v = car(vx=15.); pk = 0
    for i in range(80):
        v.step(np.array([.12]), np.full(1, q), .05)
        if v.vx[0] > 5: pk = max(pk, abs(np.degrees(np.arctan2(v.vy, v.vx)))[0])
    print("  15 m/s, steer 0.12, pedal %.1f for 4 s: vx=%s r=%s peak sideslip %.0f deg" % (q, f(v.vx), f(v.r), pk))
