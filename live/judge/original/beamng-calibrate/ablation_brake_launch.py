"""Full-brake stability and full-lock launch, per proposed change."""
import numpy as np, vehicle as V, vehicle_proposed as P
def mk(M,n,E,f,rng=None,**st):
    p=V.sample_params(n,rng,rng is not None)
    if M is P: p.update(E=np.full(n,E),fx_cap=np.full(n,f),drive_front=np.zeros(n))
    v=M.VehicleBatch(n,p)
    for k,a in st.items(): getattr(v,k)[:]=a
    return v
for nm,M,E,f in (("current",V,0,0),("slide/crawl only",P,0,.98),("+E only",P,.95,.98),("+fx_cap only",P,0,.92),("all",P,.95,.92)):
    out=[]
    for q in (-1.,-.6):
        v=mk(M,1,E,f,vx=30.,r=.1); pk=0
        for i in range(160):
            v.step(np.zeros(1),np.full(1,q),.05)
            if np.hypot(v.vx,v.vy)[0]>5: pk=max(pk,abs(np.degrees(np.arctan2(v.vy,v.vx)))[0])
        out.append("brake %.1f: heading %.0f sideslip %.0f x=%.0f m"%(q,np.degrees(v.psi[0]),pk,v.x[0]))
        v=mk(M,1000,E,f,np.random.default_rng(3),vx=30.,r=.1); pk=np.zeros(1000)
        for i in range(160):
            v.step(np.zeros(1000),np.full(1000,q),.05); a=abs(np.degrees(np.arctan2(v.vy,v.vx))); pk=np.where(np.hypot(v.vx,v.vy)>5,np.maximum(pk,a),pk)
        out.append("rand cars sideslip>20deg: %.0f%%"%(100*(pk>20).mean()))
    l=[]
    for q in (.2,.3,.5):
        v=mk(M,1,E,f,delta=.55)
        for _ in range(60): v.step(np.ones(1),np.full(1,q),.05)
        l.append("%.2f"%np.hypot(v.vx,v.vy)[0])
    print("%-17s"%nm," | ".join(out),"| full-lock launch 3 s, pedal .2/.3/.5:",l)
