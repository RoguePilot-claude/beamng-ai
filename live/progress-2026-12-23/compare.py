"""Model against check.csv over 1.5 s windows: base, FIT_delay0, FIT.json (each with its own delays)."""
import sys,json,copy; sys.path.insert(0,"beamng-calibrate"); import numpy as np, calibrate as C
csvs=sys.argv[1]; fits=sys.argv[2:]; M=C.load_model("beamng-calibrate/vehicle_proposed.py")
def dead(init,tr,dt):   # position after the window, by adding up speed and yaw rate
    a=np.concatenate([init[:,:3,None],tr[:,:3]],2); m=(a[:,:,1:]+a[:,:,:-1])/2
    psi=np.cumsum(m[:,2],1)*dt-m[:,2]*dt/2
    return np.stack([(m[:,0]*np.cos(psi)-m[:,1]*np.sin(psi)).sum(1)*dt,(m[:,0]*np.sin(psi)+m[:,1]*np.cos(psi)).sum(1)*dt],1)
for f in fits:
    if f=="base": p,d={k:v[0] for k,v in M.PARAMS.items()},json.load(open("FIT.json"))["command_delay"]["used_s"]
    else: R=json.load(open(f)); p,d=R["values"],R.get("command_delay",{}).get("used_s")
    runs,dt=C.read_runs([csvs]); C.prepare(runs,dt); w=C.make_windows(runs,dt,1.5,stride=.5,delay=d)
    pr=C.Problem(M,p,None,5,3.0).simulate(np.zeros((1,0)),w)[0]; e=pr-w["obs"]; m=w["mask"]
    R=lambda s:[float(np.sqrt(np.mean(e[s][:,j][m[s][:,j]]**2))) if m[s][:,j].any() else 0 for j in range(4)]
    P=np.hypot(*(dead(w["init"],pr,dt)-dead(w["init"],w["obs"],dt)).T); al=np.ones(len(P),bool)
    print(f"{f:22s} vx {R(al)[0]:.3f} vy {R(al)[1]:.3f} r {R(al)[2]:.4f} delta {R(al)[3]:.4f} | position off after 1.5 s: typical {np.median(P):.2f} m, rms {np.sqrt((P**2).mean()):.2f}, worst {P.max():.2f} | {len(P)} windows")
    for n in dict.fromkeys(w["name"]):
        s=w["name"]==n; print(f"    {n:22s} vx {R(s)[0]:.3f} vy {R(s)[1]:.3f} r {R(s)[2]:.3f}  pos {np.median(P[s]):.2f} m")
