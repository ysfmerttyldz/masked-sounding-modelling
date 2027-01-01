# six versions of regression kriging with SWOT: choice on half A, result on half B (planned cells) and on the blind test
import numpy as np
xy=np.load("bench/gebco.npy"); dd=np.load("bench/dist.npy"); M=np.load("data/mean_pub.npz")["p"]; T=np.load("data/full_low.npy"); V=["RK old","RK new","shore old","shore new","slope old","slope new"]
def get(n): R=[np.load(f"data/rks_{n}_{p}.npz") for p in range(5)]; return np.concatenate([r["k"] for r in R]),np.concatenate([r["v"] for r in R],1)
blk=lambda la,lo:np.floor((la+80)/3).astype(int)*1000+np.floor((lo+180)/(3/np.cos(np.radians((np.floor((la+80)/3)+.5)*3-80)))).astype(int)
def rep(n,E,b,d,R):
    for a,c in R:
        z=(d>=a)&(d<c)&np.isfinite(np.stack(list(E.values()))).all(0); ub,bi=np.unique(b[z],return_inverse=True); I=np.random.default_rng(0).integers(0,len(ub),(2000,len(ub))); S={m:np.bincount(bi,e[z]**2) for m,e in E.items()}; print(f"{n} {a}-{c} km",z.sum(),"points",len(ub),"blocks",{m:round(float(np.sqrt(s.sum()/z.sum())),1) for m,s in S.items()})
        for m in V: h=100*(1-np.sqrt(S["ours"][I].sum(1)/S[m][I].sum(1))); print(f"     ours against {m}: {100*(1-np.sqrt(S['ours'].sum()/S[m].sum())):.1f}% [{np.quantile(h,.025):.1f}, {np.quantile(h,.975):.1f}]")
for n in("A","B"):
    k,v=get(n); la,lo,y=xy[k,1].astype("f8"),xy[k,0].astype("f8"),xy[k,2].astype("f8"); b0=M[k]-T[1][k]-y; E={"mean":M[k]-y,"ours":b0+T[0][k],**{m:b0+v[i] for i,m in enumerate(V)}}
    rep("half "+n,E,blk(la,lo),dd[k],((25,400),) if n=="A" else ((10,25),(25,50),(50,400),(100,400),(25,400)))
Z=np.load("data/new26_cells.npz"); K=np.load("data/new26_blind.npy"); la,lo,d=(Z[q][K].astype("f8") for q in("la","lo","d")); y=np.load("data/blind_y.npz")["y"]; Q=np.load("data/blind_pub.npz"); T=np.load("data/blind_low.npy"); k,v=get("blind"); ok=(y<0)&np.isfinite(Q["U"]); g=ok[k]; k,v=k[g],v[:,g]; b0=Q["M"][k]-T[1][k]-y[k]; rep("blind",{"mean":Q["M"][k]-y[k],"ours":b0+T[0][k],**{m:b0+v[i] for i,m in enumerate(V)}},blk(la,lo)[k],d[k],((25,50),(50,400),(25,400)))
