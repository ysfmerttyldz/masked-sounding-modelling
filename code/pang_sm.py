# hiding with equal inputs on the new cruises (rule of 17:36)
import sys; src=open("pang_score.py").read().split("def rep(")[0]; exec(src); N=["smA0","smA1","smB0","smB1"]
for n in N: E[n]=M-P["Mlow"]+np.load(f"data/pang_{n}.npy")-y
F=ok&(d>=25)&np.isfinite(sum(E.values())); r=np.random.default_rng(0)
for t,z in(("25-400",F),("50-400",F&(d>=50)),("without SO308/1",F&(c!="SO308/1"))):
    u,g=np.unique(b[z],return_inverse=True); S={k:np.bincount(g,v[z]**2) for k,v in E.items()}; n=np.bincount(g); I=r.integers(0,len(u),(4000,len(u))); R=lambda k,j=None:np.sqrt(S[k].sum()/n.sum()) if j is None else np.sqrt(S[k][I].sum(1)/n[I].sum(1))
    for k in N: print(t,k,round(R(k),1),"over the mean %.1f%% [%.1f, %.1f]"%(100*(1-R(k)/R("mean")),*np.quantile(100*(1-R(k,1)/R("mean",1)),(.025,.975))))
    for A,B,l in((("smA0","smA1"),("smB0","smB1"),"nothing hidden minus hidden"),(("smB0","smB1"),("mean+simple0","mean+simple1"),"hidden smooth map minus plain")): p=sum(R(a,1) for a in A)/2-sum(R(a,1) for a in B)/2; print("  ",t,l,round(sum(R(a) for a in A)/2-sum(R(a) for a in B)/2,1),np.quantile(p,(.025,.975)).round(1))
