"""Slide, spin and crawl tests: vehicle.py against vehicle_proposed.py, plus an ablation ranking."""
import numpy as np, vehicle, vehicle_proposed
G = 9.81
def car(M, n=1, old=(), rng=None, **st):
    p = M.sample_params(n, rng, rng is not None)
    if M is vehicle_proposed:
        if "E" in old: p["E"][:] = 0.
        if "fx_cap" in old: p["fx_cap"][:] = .98
    v = M.VehicleBatch(n, p)
    for k, a in st.items(): setattr(v, k, np.full(n, float(a)))
    return v
def world(v): c, s = np.cos(v.psi), np.sin(v.psi); return np.array([v.vx*c - v.vy*s, v.vx*s + v.vy*c])
def go(v, s, q, sub=5): v.step(np.full(v.n, float(s)), np.full(v.n, float(q)), .05, substeps=sub)
MODELS = (("current", vehicle), ("proposed", vehicle_proposed)); ok = True
def check(tag, name, cond):
    global ok
    if tag == "proposed" and not cond: ok = False
    return f"{name}: {'ok' if cond else 'BAD'}"

print("A. sideways momentum: vx=3, vy=15, no pedals. Friction can remove about 0.5 m/s per 0.05 s")
for tag, M in MODELS:
    v = car(M, vx=3., vy=15.); sp = [np.hypot(3, 15)]
    for _ in range(60): go(v, 0, 0); sp.append(float(np.hypot(v.vx, v.vy)[0]))
    dec = -np.diff(sp)/.05
    print(f"  {tag:9s} speed after 0.05 s {sp[1]:.2f}, peak deceleration {dec.max():.0f} m/s^2, stopped after {.05*next((i for i, x in enumerate(sp) if x < .5), 60):.2f} s ",
          check(tag, "<= 1.4 g", dec.max() < 1.4*G))
print("B. nearly frictionless spin (mu=0.01), 15 m/s, r=2 rad/s, 3 s: world velocity must not turn")
for tag, M in MODELS:
    v = car(M, vx=15., r=2.); v.p["mu"][:] = .01; v.p["crr"][:] = 0; v.p["cda"][:] = 0; w0 = world(v)
    for _ in range(60): go(v, 0, 0)
    e = float(np.hypot(*(world(v) - w0))[0])
    print(f"  {tag:9s} world velocity change {e:.2f} m/s (friction allows {.013*G*3:.2f}), vx now {v.vx[0]:.1f}", check(tag, "conserved", e < .6))
print("C. standstill and walking pace, h=0.01, 2000 random cars")
for tag, M in MODELS:
    rng = np.random.default_rng(0); res = []
    v = car(M, 2000, rng=rng)
    for _ in range(100): v.step(rng.uniform(-1, 1, 2000), np.full(2000, -.3), .05)
    still = max(np.abs(v.vx).max(), np.abs(v.vy).max(), np.abs(v.r).max())
    # hold walking pace 1.5 m/s with a speed controller and fixed random steer; then measure ripple
    v = car(M, 2000, rng=rng, vx=1.5); st = rng.uniform(-1, 1, 2000); h = []
    for i in range(200):
        v.step(st, np.clip(.3*(1.5 - v.vx) + .05, -1, 1), .05); h.append([v.vx.copy(), v.vy.copy(), v.r.copy()])
    h = np.array(h[100:]); L = v.p["lf"] + v.p["lr"]
    kin = np.abs(v.r - v.vx*np.tan(v.delta)/L).max()
    # settle through 2..6 m/s, the blend band
    v = car(M, 2000, rng=rng, vx=2.); st = .4*st; band = []
    for i in range(200):
        v.step(st, np.clip(.5*(2 + 4*(i // 50)/3 - v.vx) + .03, -1, 1), .05)
        if i % 50 > 40: band.append(v.r.copy())
    band = np.array(band).reshape(4, 9, -1); rip = np.abs(np.diff(band, axis=1)).max()
    print(f"  {tag:9s} parked: max|state| {still:.4f}; 1.5 m/s: max sample ripple r {np.abs(np.diff(h[:, 2], axis=0)).max():.5f}, kinematic error {kin:.4f} rad/s; "
          f"2-6 m/s settled ripple {rip:.4f} rad/s", check(tag, "stable", still < .01 and kin < .05 and rip < .05))
print("D. random abuse, 2000 cars x 30 s: finite, and coasting never gains speed")
for tag, M in MODELS:
    rng = np.random.default_rng(1); v = car(M, 2000, rng=rng, vx=20.); gain = 0
    for i in range(600):
        coast = (i // 40) % 2
        a = np.sqrt(v.vx**2 + v.vy**2 + v.p["yaw_k2"]*v.r**2)
        if i % 10 == 0: s, q = rng.uniform(-1, 1, 2000), rng.uniform(-1, 1, 2000)
        v.step(s, np.zeros(2000) if coast else q, .05)
        if coast: gain = max(gain, (np.sqrt(v.vx**2 + v.vy**2 + v.p["yaw_k2"]*v.r**2) - a).max())
    fin = all(np.isfinite(getattr(v, k)).all() for k in M.VehicleBatch.STATE)
    print(f"  {tag:9s} finite {fin}, max motion gain per 0.05 s coasting {gain:.3f} m/s, max speed {np.hypot(v.vx, v.vy).max():.0f}", check(tag, "ok", fin and gain < .1))

print("E. ranking: RMS change against the current model, same open-loop inputs, 300 random cars, 3 s")
def play(M, old, kind):
    rng = np.random.default_rng(5); n = 300
    v0 = {"normal": 15., "limit": 20., "trail brake": 25., "power out": 12., "crawl": 0.}[kind]
    base = vehicle.sample_params(n, rng); extra = {"E": .95, "fx_cap": .92, "drive_front": 0.}
    v = M.VehicleBatch(n, dict(base) if M is vehicle else dict(base, **{k: np.full(n, {"E": 0., "fx_cap": .98}.get(k, 0.) if k in old else x) for k, x in extra.items()}))
    v.vx[:] = v0; sg = rng.choice([-1, 1], n); a = rng.uniform(.5, 1, n)*sg; out = []
    for i in range(60):
        t = i*.05
        s, q = {"normal": (.06*a*np.sin(2*t), .15), "limit": (.25*a, .15), "trail brake": (.12*a, -.6 if t > .5 else 0.),
                "power out": (.12*a, .8 if t > .5 else .1), "crawl": (.9*a, .3)}[kind]
        v.step(s, np.full(n, q), .05); out.append([v.vx.copy(), v.vy.copy(), v.r.copy(), v.x.copy(), v.y.copy()])
    return np.array(out)
kinds = ("normal", "limit", "trail brake", "power out", "crawl")
print("  median position gap after 3 s [m] / RMS yaw-rate change [rad/s]"); print("  %-26s" % "" + "".join("%18s" % k for k in kinds))
for name, old in (("1 tyre curve E=0.95", ("fx_cap",)), ("2 fx_cap 0.92", ("E",)), ("3 slide/crawl rewrite", ("E", "fx_cap")), ("all", ())):
    row = ""
    for k in kinds:
        ref = play(vehicle, (), k)
        base = play(vehicle_proposed, ("E", "fx_cap"), k) if name[0] in "12" else ref   # isolate from item 3
        x = play(vehicle_proposed, old, k); g = np.median(np.hypot(*(x - base)[-1, 3:])); rr = np.sqrt(np.mean((x - base)[:, 2]**2))
        row += "%10.2f / %5.3f" % (g, rr)
    print("  %-26s%s" % (name, row))
print("proposed model:", "all tests passed" if ok else "TESTS FAILED")
