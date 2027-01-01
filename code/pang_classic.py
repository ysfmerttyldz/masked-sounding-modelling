# spline, kriging on the new cruises
src=open("pang_score.py").read().split("def rep(")[0]; exec(src); C=np.full((2,len(y)),np.nan)
for p in range(4): r=np.load(f"data/classic_pang_{p}.npz"); C[:,r["k"]]=r["v"]
E["mean+spline"]=M-P["Mlow"]+C[0]-y; E["mean+kriging"]=M-P["Mlow"]+C[1]-y
import os
if os.path.exists("data/pang_interp.npy"): E["mean+interpolation"]=M-P["Mlow"]+np.load("data/pang_interp.npy")-y
ok=(y<0)&np.isfinite(sum(E.values())); F=ok&(d>=25); r=np.random.default_rng(0)
for t,z in(("25-400",F),("without SO308/1",F&(c!="SO308/1")),("SO308/1",F&(c=="SO308/1"))):
    u,g=np.unique(b[z],return_inverse=True); S={k:np.bincount(g,v[z]**2) for k,v in E.items()}; n=np.bincount(g); I=r.integers(0,len(u),(4000,len(u))); R=lambda k:np.sqrt(S[k].sum()/n.sum()); B=lambda k:np.sqrt(S[k][I].sum(1)/n[I].sum(1)); print(t,z.sum(),len(u),"mean",round(R("mean"),1))
    for k in E:
        if k!="mean": print("   ",k,round(R(k),1),"over mean %.1f [%.1f, %.1f]"%(100*(1-R(k)/R("mean")),*np.quantile(100*(1-B(k)/B("mean")),(.025,.975))),"| ours over it %.1f [%.1f, %.1f]"%(100*(1-R("mean+ours")/R(k)),*np.quantile(100*(1-B("mean+ours")/B(k)),(.025,.975))))
