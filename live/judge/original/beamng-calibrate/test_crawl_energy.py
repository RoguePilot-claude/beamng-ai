"""Coasting must not add motion energy, and limits must hold at any randomisation scale.
python test_crawl_energy.py [module ...]"""
import importlib, sys
import numpy as np
for name in sys.argv[1:] or ["vehicle", "vehicle_proposed"]:
    M = importlib.import_module(name)
    for sub in (5, 20):
        rng = np.random.default_rng(4); n = 20000; v = M.VehicleBatch(n, M.sample_params(n, rng))
        v.vx = rng.uniform(0, 7, n); v.vy = rng.uniform(-2, 2, n)*(rng.random(n) < .5); v.r = rng.uniform(-1, 1, n)
        E = lambda: np.sqrt(v.vx**2 + v.vy**2 + v.p["yaw_k2"]*v.r**2); g = []
        for i in range(60):
            if i % 5 == 0: s = rng.uniform(-1, 1, n)
            a = E(); v.step(s, np.zeros(n), .05, substeps=sub); g.append(E() - a)
        g = np.array(g); print(f"{name:17s} h={50/sub:4.1f} ms: worst gain {g.max():.4f} m/s per 50 ms, steps gaining over 0.02: {100*(g > .02).mean():.3f}%")
if __name__ == "__main__" and hasattr(M, "LIMITS"):
    p = M.sample_params(100000, np.random.default_rng(0), scale=3.0)
    print("scale 3.0: max", {k: float(p[k].max()) for k in M.LIMITS}, "ok" if all(p[k].max() <= x for k, x in M.LIMITS.items()) else "BAD")
