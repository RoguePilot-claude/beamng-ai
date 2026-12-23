import sys,time,hashlib; sys.path.insert(0,sys.argv[1])
import numpy as np
from env import RaceVecEnv
kw=eval(sys.argv[2]); t=time.time(); e=RaceVecEnv(n_envs=256,seed=0,**kw); t1=time.time()-t
h=hashlib.md5(e.bank.points.tobytes()+e.bank.half_width.tobytes()+e.bank.curvature.tobytes())
rng=np.random.default_rng(0); h.update(e.reset().tobytes()); t=time.time()
for _ in range(500):
    a=rng.uniform(-1,1,(256,2))*[.2,1]; e.step_async(a); o,r,d,_=e.step_wait(); h.update(o.tobytes()+r.tobytes()+d.tobytes())
print(sys.argv[1][-12:],kw,'build %.1fs'%t1,'env steps/s %.0f'%(500*256/(time.time()-t)),h.hexdigest(),'tracks',len(e.bank.tracks))
if len(e.bank.tracks)>200:
    from track import *
    T=e.bank.tracks; print('narrow&tight share',np.mean([t.narrow_tight for t in T]),'min radius',min(t.min_radius for t in T),'min radius/hw',min(t.min_radius/t.half_width for t in T))
