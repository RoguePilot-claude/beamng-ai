"""combo.py SEED RAND case... ; case = CAPkmh:CONTROLms:OBSms, applied to every car (final physics, run3a)"""
import sys; sys.path.insert(0,'C:/ClaudeCode/beamng-ai-physics')
import numpy as np, analyze, evaluate, io, contextlib
from collections import Counter
from track import Track
from stable_baselines3 import PPO
Base=analyze.Recorder
class Env(Base):
    def __init__(s,*a,**k):
        super().__init__(*a,obs_delay=Env.obs/1000,**k)
        if Env.cap:
            car=s.car; real=car.step; cap=Env.cap/3.6
            car.step=lambda st,pd,dt,substeps=5: real(st,np.maximum(-1,np.minimum(pd,.3*(cap-np.hypot(car.vx,car.vy)))),dt,substeps)
    def _reset_envs(s,mask): super()._reset_envs(mask); s.delay[mask]=Env.ctl==50
analyze.Recorder=Env
seed,rand=int(sys.argv[1]),sys.argv[2]=='1'; g=np.random.default_rng(seed); T=[Track.random(g) for _ in range(400)]
M=PPO.load('C:/ClaudeCode/beamng-ai/models/run3a/final.zip',device='cpu')
for c in sys.argv[3:]:
    Env.cap,Env.ctl,Env.obs=map(int,c.split(':')); b=io.StringIO()
    with contextlib.redirect_stdout(b): r,f=analyze.analyse(T,M,rand,0.)
    print(f"cap {Env.cap or 'none':>4} total {Env.ctl+Env.obs:3d} ms (control {Env.ctl:2d} + obs {Env.obs:2d}) {'rand' if rand else 'std '} seed {seed}: {np.isfinite(r).sum()}/400 {dict(Counter(x['cause'] for x in f))}",flush=True)
