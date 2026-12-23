"""bench.py ROOT MODEL|classic|steady SEED RAND OUT : identical tracks and cars whichever physics ROOT has"""
import sys; root,mod,seed,rand,out=sys.argv[1:6]; sys.path.insert(0,root)
import numpy as np, env, vehicle, analyze, evaluate, io, contextlib
from track import Track
from stable_baselines3 import PPO
assert vehicle.__file__.replace('\\','/').startswith(root+'/')
EXTRA=('E','fx_cap','drive_front'); full=dict(vehicle.PARAMS); ex=np.random.default_rng(77)
def sp(n,rng=None,randomize=True,scale=1.0):
    p={k:(b*(1+scale*f*rng.uniform(-1,1,n)) if randomize and rng is not None else np.full(n,b)) for k,(b,f) in full.items() if k not in EXTRA}
    for k in EXTRA:
        if k in full: b,f=full[k]; p[k]=b*(1+scale*f*ex.uniform(-1,1,n)) if randomize else np.full(n,b)
    return p
env.sample_params=sp
g=np.random.default_rng(int(seed)); T=[Track.random(g) for _ in range(400)]
nt=np.array([t.half_width<4.6 and 1/abs(t.curvature).max()<20 for t in T])
if mod in('classic','steady'):
    r=evaluate.run(T,None,rand=='1',baseline=mod); txt=''
else:
    b=io.StringIO()
    with contextlib.redirect_stdout(b): r,f=analyze.analyse(T,PPO.load(mod,device='cpu'),rand=='1',0.)
    txt=[l for l in b.getvalue().splitlines() if l.startswith(('causes','corner/','steering'))]
    st=[x['track'] for x in f if x['cause']=='stalled']; txt+=[f'stalled tracks {st}']
ok=np.isfinite(r); np.savez(out,r=r,nt=nt)
print(root[-7:],mod.split('/')[-2] if '/' in mod else mod,'seed',seed,'rand' if rand=='1' else 'std',f'finished {ok.sum()}/400, narrow&tight {ok[nt].sum()}/{nt.sum()}, ordinary {ok[~nt].sum()}/{(~nt).sum()}, lap ordinary {r[~nt&ok].mean() if (~nt&ok).any() else 0:.2f}')
for l in txt: print('    ',l)
