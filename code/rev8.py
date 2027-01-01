import numpy as np; from scipy.spatial import cKDTree
Z=np.load("data/new26_cells.npz"); K=np.load("data/new26_blind.npy"); la,lo,d=(Z[k][K].astype("f8") for k in("la","lo","d")); T=np.load("data/blind_low.npy"); y=np.load("data/blind_y.npz")["y"]; Q=np.load("data/blind_pub.npz"); M,U=Q["M"],Q["U"]
V=lambda la,lo:np.c_[np.cos(np.radians(la))*np.cos(np.radians(lo)),np.cos(np.radians(la))*np.sin(np.radians(lo)),np.sin(np.radians(la))]
xy=np.load("bench/gebco.npy"); dd=np.load("bench/dist.npy"); k=(dd>=25)&(abs(xy[:,1])<75)
a=np.floor((la+80)/3).astype(int); b=a*1000+np.floor((lo+180)/(3/np.cos(np.radians((a+.5)*3-80)))).astype(int); ok=np.isfinite(M)&np.isfinite(U)&(y<0)&(d>=25); e0,e1=M-y,M-T[1]+T[0]-y
for nm,P in(("all public points",xy),("public points beyond 25 km",xy[k])):
    q=np.full(len(la),np.nan); q[ok]=2*6371*np.arcsin(np.clip(cKDTree(V(P[:,1],P[:,0])).query(V(la[ok],lo[ok]))[0]/2,0,1)); print(nm,"median distance",np.median(q[ok]).round(1),"km")
    for m in(0,50,100,200):
        z=ok&(q>=m); ub,bi=np.unique(b[z],return_inverse=True); I=np.random.default_rng(0).integers(0,len(ub),(2000,len(ub))); s0,s1=np.bincount(bi,e0[z]**2),np.bincount(bi,e1[z]**2); h=100*(1-np.sqrt(s1[I].sum(1)/s0[I].sum(1))); print(f"  >= {m} km: {z.sum()} cells {len(ub)} blocks {np.sqrt(s0.sum()/z.sum()):.1f} -> {np.sqrt(s1.sum()/z.sum()):.1f} {100*(1-np.sqrt(s1.sum()/s0.sum())):.1f}% [{np.quantile(h,.025):.1f}, {np.quantile(h,.975):.1f}]")
R=[np.load(f"data/real_dev_{p}.npz") for p in range(10)]; D=np.concatenate([r["D"] for r in R]); s=np.concatenate([r["s"] for r in R]).astype(int); i=np.load("data/dev4_main.npz")["i"]; R=[np.load(f"data/real_new_{p}.npz") for p in range(10)]; D2=np.concatenate([r["D"] for r in R]); s2=np.concatenate([r["s"] for r in R]).astype(int); j=np.load("data/conf4n.npz")["i"]
for n,D_,s_,i_ in(("dev",D,s,i),("new",D2,s2,j)): print(n,[(int(((D_[i_]>=a)&(D_[i_]<b)).sum()),len(np.unique(s_[i_][(D_[i_]>=a)&(D_[i_]<b)]))) for a,b in((0,15),(15,25),(25,50),(50,1e5))],"gaps, sites")
