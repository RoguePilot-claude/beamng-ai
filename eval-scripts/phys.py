import sys; sys.path.insert(0,'C:/ClaudeCode/beamng-ai-tests')
import numpy as np, analyze, io, contextlib
from track import Track
from stable_baselines3 import PPO
g=np.random.default_rng(1234); T=[Track.random(g) for _ in range(400)]
rand=sys.argv[1]=='1'
b=io.StringIO()
with contextlib.redirect_stdout(b): res,f=analyze.analyse(T,PPO.load(sys.argv[2],device='cpu'),rand,0.)
L=np.stack(analyze.Recorder.last.log); c=dict(zip(analyze.CH,L.transpose(1,0,2)))
stop=np.array([int(round(r/.05)) if np.isfinite(r) else analyze.Recorder.last.end[i][0] for i,r in enumerate(res)])
live=np.arange(len(L))[:,None]<stop
bad=set(np.flatnonzero(np.isnan(res)))
vy=np.tan(c['beta'])*np.maximum(c['v'],1)
F={'blend active while sliding (v<5, |vy|>1)':(c['v']<5)&(abs(vy)>1),
'hard braking (pedal<-.8, v>10)':(c['pedal']<-.8)&(c['v']>10),
'hard braking and sliding (beta>8deg)':(c['pedal']<-.8)&(abs(c['beta'])>.14)&(c['v']>5),
'any slide beta>12deg':abs(c['beta'])>.21,
'near full lock, slow':(abs(c['steer'])>.9)&(c['v']<3),
'rear slip >.12 rad':abs(c['slip_r'])>.12}
print('rand' if rand else 'std','finished',np.isfinite(res).sum())
for k,m in F.items():
    m=m&live; w=m&(np.arange(len(L))[:,None]>=stop-60)
    print(f"  {k}: {m.sum()/live.sum():.3%} of driving; cars ever {m.any(0).sum()}; failures with it in last 3 s {sum(w[:,i].any() for i in bad)}/{len(bad)}")
hw=np.array([t.half_width for t in T]); pk=np.array([abs(t.curvature).max() for t in T])
for n,x,q in (('half-width',hw,[4,4.6,5.2,5.8,6.6]),('tightest radius',1/pk,[0,15,20,25,35,500])):
    print(' ',n,[(f"{a}-{b}",f"{np.isnan(res)[(x>=a)&(x<b)].sum()}/{((x>=a)&(x<b)).sum()}") for a,b in zip(q,q[1:])])
# error at the inside edge in tight corners among all cars: minimum gap to edge
gap=np.where(live,hw-abs(c['e']),9).min(0); ok=np.isfinite(res); print('  closest centre-to-edge gap in finishers (m) p5/p50',np.round(np.quantile(gap[ok],[.05,.5]),2))
rec=[]
for i in bad:
    t=stop[i]; s=c['steer'][t-10:t,i]*np.sign(c['curv'][max(0,t-30):t,i][abs(c['curv'][max(0,t-30):t,i]).argmax()]); rec.append((s.mean(),s[-1]))
print('  steer toward the inside, last .5 s: mean, final',np.round(np.mean(rec,0),2),'; still steering inward at exit',sum(r[1]>0 for r in rec))
