# spline and kriging in place of our regional depth, public half B
import numpy as np
xy=np.load("bench/gebco.npy"); d=np.load("bench/dist.npy"); M=np.load("data/mean_pub.npz")["p"]; T=np.load("data/full_low.npy"); U=np.load("bench/at_UON_DNN.npz")["UON_DNN"]; half=np.load("data/halfA.npy")
for v,R in(("",((25,400),(25,50),(50,400),(100,400))),("2",((10,25),))):
    p=np.concatenate([np.load(f"data/bpred{v}_{x}.npy") for x in range(4)]); k=p[:,1].astype(int); k,ii=np.unique(k,return_index=True); p=p[ii]; lo,la,y=xy[k].T.astype("f8"); a=np.floor((la+80)/3).astype(int); b=a*1000+np.floor((lo+180)/(3/np.cos(np.radians((a+.5)*3-80)))).astype(int); B=~np.isin(b,half); dd=d[k]
    E={"mean":M[k]-y,"mean + ours":M[k]-T[1][k]+T[0][k]-y,"mean + spline":M[k]-T[1][k]+p[:,5]-y,"mean + kriging":M[k]-T[1][k]+p[:,6]-y,"UON + spline":U[k]-p[:,4]+p[:,5]-y,"UON + kriging":U[k]-p[:,4]+p[:,6]-y}
    ok=np.isfinite(np.stack(list(E.values()))).all(0)&B&(abs(la)<75); print("columns",p.shape,"not finite",(~np.isfinite(np.stack(list(E.values())))).sum(1))
    for r0,r1 in R:
        z=ok&(dd>=r0)&(dd<r1); ub,bi=np.unique(b[z],return_inverse=True); I=np.random.default_rng(0).integers(0,len(ub),(2000,len(ub))); S={m:np.bincount(bi,e[z]**2) for m,e in E.items()}; print(f"{r0}-{r1} km",z.sum(),"points",len(ub),"blocks",{m:round(float(np.sqrt(s.sum()/z.sum())),1) for m,s in S.items()})
        for q in("mean + spline","mean + kriging"): h=100*(1-np.sqrt(S["mean + ours"][I].sum(1)/S[q][I].sum(1))); print("   ours against",q,f"{100*(1-np.sqrt(S['mean + ours'].sum()/S[q].sum())):.1f}% [{np.quantile(h,.025):.1f}, {np.quantile(h,.975):.1f}]")
