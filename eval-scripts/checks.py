"""checks.py MODEL SEED RAND mode[,mode...] ; modes: none r25 r50 all0 all25 all50 cap50"""
import sys; sys.path.insert(0,'C:/ClaudeCode/beamng-ai-physics')
import numpy as np, analyze, evaluate, io, contextlib, types
from env import DT, RaceVecEnv
from track import Track
from stable_baselines3 import PPO
Base=analyze.Recorder; KEYS=('x','y','psi','vx','vy','r','delta')
class Env(Base):
    mode='none'
    def __init__(s,*a,**k):
        s.hist=[]; super().__init__(*a,**k)
        if s.mode.startswith('cap'):
            cap=float(s.mode[3:])/3.6; car=s.car; real=car.step   # same rule as drive.py cap_pedal
            car.step=lambda st,pd,dt,substeps=5: real(st,np.maximum(-1,np.minimum(pd,.3*(cap-np.hypot(car.vx,car.vy)))),dt,substeps)
    def step_wait(s):
        if not s.hist: s.lag0=s.delay.copy(); s.p0={k:v.copy() for k,v in s.car.p.items()}
        s.hist=(s.hist+[{k:getattr(s.car,k).copy() for k in KEYS}])[-2:]   # states 2 and 1 steps ago
        return super().step_wait()
    def _obs(s):
        m=s.mode; c=s.car
        if m in('none',) or m.startswith('cap') or not s.hist: return super()._obs()
        now={k:getattr(c,k).copy() for k in KEYS}; h1=s.hist[-1]; h2=s.hist[0]
        n1,n2=s.steps>=1,s.steps>=2      # a freshly reset car has no history
        p1={k:np.where(n1,h1[k],now[k]) for k in KEYS}; p2={k:np.where(n2,h2[k],p1[k]) for k in KEYS}
        if m[0]=='r':   # yaw rate only, as a heading difference like the bridge
            r=(now['psi']-p1['psi'])/DT if m=='r25' else ((now['psi']-p1['psi'])/DT+(p1['psi']-p2['psi'])/DT)/2
            c.r=np.where(n1,r,now['r']); o=super()._obs(); c.r=now['r']; return o
        d=float(m[3:])/50
        keep=(s.idx.copy(),s.s.copy(),s.e.copy())
        for k in KEYS: setattr(c,k,(1-d)*now[k]+d*p1[k])
        s._project(); o=super()._obs()
        for k in KEYS: setattr(c,k,now[k])
        s.idx[:],s.s[:],s.e[:]=keep
        return o
analyze.Recorder=Env
mod,seed,rand,modes=sys.argv[1:5]; g=np.random.default_rng(int(seed)); T=[Track.random(g) for _ in range(400)]
nt=np.array([t.narrow_tight for t in T]); M=PPO.load(mod,device='cpu')
for m in modes.split(','):
    Env.mode=m; b=io.StringIO()
    with contextlib.redirect_stdout(b): r,f=analyze.analyse(T,M,rand=='1',0.)
    ok=np.isfinite(r); from collections import Counter
    jr=[l for l in b.getvalue().splitlines() if l.startswith('steering')][0].split('reversals ')[1].split(',')[0]
    print(f"{mod.split('/')[-2]:5s} {mod.split('/')[-1][:9]} seed {seed} {'rand' if rand=='1' else 'std '} {m:5s} {ok.sum()}/400 NT {ok[nt].sum()}/{nt.sum()} ordinary {ok[~nt].sum()}/{(~nt).sum()} lap {r[ok].mean():.1f} reversals {jr} causes {dict(Counter(x['cause'] for x in f))} stalled {[int(x['track']) for x in f if x['cause']=='stalled']}",flush=True)
    if rand=='1':
        e=Env.last; bad=~ok; lag=e.lag0; print(f"      with 50 ms control lag: {bad[lag].sum()}/{lag.sum()} failed; without: {bad[~lag].sum()}/{(~lag).sum()} failed",flush=True)
        if bad.sum()>9: print('      failed cars vs all, in half-ranges:',sorted(((round(float((v[bad].mean()-v.mean())/(v.max()-v.min())*2),2),k) for k,v in e.p0.items() if v.max()>v.min()),key=lambda x:-abs(x[0]))[:5])
