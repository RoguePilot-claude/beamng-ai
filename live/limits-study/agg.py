import json,glob,numpy as np,collections
K=("mu","B","power","f_drive_max","cda","brake_g","brake_bias","steer_max")
R={}
for f in glob.glob("out/*.res"):
    r=json.load(open(f)); R[r["name"]]=r
print(len(R), sum('FAIL' in l for l in open('run.log')))
def err(r,k): return 100*abs(r["values"][k]/r["truth"][k]-1)
G=collections.defaultdict(list)
for n,r in R.items():
    c,v,d,m=n.split("_"); G[(m,int(v),int(d))].append(r)
print("mode v d | "+" ".join(k[:7] for k in K)+" | delay_ms_worst | poor | pos3 50/80 (med worst-car) max | spd_rms 50/80 | km | maxrun_m | notID")
for key in sorted(G):
    g=G[key]; 
    e=" ".join(f"{np.mean([err(r,k) for r in g]):.0f}/{max(err(r,k) for r in g):.0f}" for k in K)
    dl=max(abs(a-b) for r in g for a,b in zip(r["used"],r["delay"]))*1000
    cm=lambda s,f: max(r["compare"][s][f] for r in g)
    km=np.mean([sum(x["dist"] for x in r["runs"]) for r in g])/1000
    mr=max(x["dist"] for r in g for x in r["runs"])
    ni=sorted({k for r in g for k in K if r["status"][k] in("not_identified","weak")})
    print(key,"|",e,"|",round(dl),"|",sum(r["poor"] for r in g),"|",f"{cm('50','pos3_med'):.2f}/{cm('80','pos3_med'):.2f} {cm('50','pos3_max'):.2f}/{cm('80','pos3_max'):.2f}","|",f"{cm('50','spd_rms'):.2f}/{cm('80','spd_rms'):.2f} 22s {cm('50','pos22'):.1f}/{cm('80','pos22'):.1f}","|",f"{km:.1f}","|",round(mr),"|",ni)
for c in "ABC":
    r=R[c+"_0_0_lit"]; print(c,r["delay"],r["used"],{k:round(r["truth"][k],3) for k in K})
# cut runs per manoeuvre
for n in ("A_60_300_lit","A_80_600_lit","A_100_1000_lit","A_130_1000_lit","A_80_600_adapt"):
    print(n,[(x["run"],x["name"],x["cut"],round(x["dist"])) for x in R[n]["runs"] if x["cut"]])
print(collections.Counter(n for r in R.values() for n in [s[:60] for s in r["notes"]]).most_common(12))
