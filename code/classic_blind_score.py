import numpy as np
Z=np.load("data/new26_cells.npz"); K=np.load("data/new26_blind.npy"); la,lo,d=(Z[k][K].astype("f8") for k in("la","lo","d")); T=np.load("data/blind_low.npy"); y=np.load("data/blind_y.npz")["y"]; Q=np.load("data/blind_pub.npz"); M,U=Q["M"],Q["U"]; C=np.full((2,len(la)),np.nan)
for p in range(4): r=np.load(f"data/classic_blind_{p}.npz"); C[:,r["k"]]=r["v"]
r=np.floor((la+80)/3).astype(int); b=r*1000+np.floor((lo+180)/(3/np.cos(np.radians((r+.5)*3-80)))).astype(int); ok=np.isfinite(M)&np.isfinite(U)&np.isfinite(y)&(y<0)&np.isfinite(T).all(0); print("points",ok.sum(),"finite spline, kriging",np.isfinite(C[:,ok]).mean(1)); E={"mean":M-y,"mean + ours":M-T[1]+T[0]-y,"mean + spline":M-T[1]+C[0]-y,"mean + kriging":M-T[1]+C[1]-y}
for a,c in((10,25),(25,50),(50,400),(25,400)):
    z=ok&(d>=a)&(d<c); ub,bi=np.unique(b[z],return_inverse=True); I=np.random.default_rng(0).integers(0,len(ub),(2000,len(ub))); S={m:np.bincount(bi,e[z]**2) for m,e in E.items()}; print(f"{a}-{c} km",z.sum(),"cells",len(ub),"blocks",{m:round(float(np.sqrt(s.sum()/z.sum())),1) for m,s in S.items()})
    for q in("mean + spline","mean + kriging"): h=100*(1-np.sqrt(S["mean + ours"][I].sum(1)/S[q][I].sum(1))); print("   ours against",q,f"{100*(1-np.sqrt(S['mean + ours'].sum()/S[q].sum())):.1f}% [{np.quantile(h,.025):.1f}, {np.quantile(h,.975):.1f}]")
