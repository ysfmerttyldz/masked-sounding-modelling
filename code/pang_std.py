# further networks on the new cruises (explanatory). usage: names
import sys
src=open("pang_score.py").read().split("def rep(")[0]; exec(src); N=sys.argv[1:]
for n in N: E[n]=M-P["Mlow"]+np.load(f"data/pang_{n}.npy")-y
F=ok&(d>=25)&np.isfinite(sum(E.values())); r=np.random.default_rng(0)
for t,z in(("25-400",F),("50-400",F&(d>=50)),("without SO308/1",F&(c!="SO308/1"))):
    u,g=np.unique(b[z],return_inverse=True); S={k:np.bincount(g,v[z]**2) for k,v in E.items()}; n=np.bincount(g); I=r.integers(0,len(u),(4000,len(u))); R=lambda k,j=None:np.sqrt(S[k].sum()/n.sum()) if j is None else np.sqrt(S[k][I].sum(1)/n[I].sum(1))
    for k in["mean+ours","mean+simple0","mean+simple1"]+N: h=100*(1-R(k,1)/R("mean",1)); q=R(k,1)-R("mean+ours",1); print(t,k,round(R(k),1),"m, over the mean %.1f%% [%.1f, %.1f]"%(100*(1-R(k)/R("mean")),*np.quantile(h,(.025,.975))),"minus main %.1f [%.1f, %.1f]"%(R(k)-R("mean+ours"),*np.quantile(q,(.025,.975))))
    if "std0" in E and "std1" in E: p=(R("std0",1)+R("std1",1)-R("mean+simple0",1)-R("mean+simple1",1))/2; print(t,"standard minus hidden (plain U-Net)",round((R("std0")+R("std1")-R("mean+simple0")-R("mean+simple1"))/2,1),np.quantile(p,(.025,.975)).round(1))
