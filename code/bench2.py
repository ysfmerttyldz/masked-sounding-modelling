import numpy as np
xy=np.load("bench/gebco.npy"); d=np.load("bench/dist.npy"); y=xy[:,2]; P={**np.load("bench/at_UON_DNN.npz"),**np.load("bench/at_SIO_DNN_topo_low.npz")}
ok=np.isfinite(y)&np.all([np.isfinite(p) for p in P.values()],0)&(y<0); cl=np.cos(np.radians(xy[:,1])); r=.6   # about 67 km cells
a=np.floor((xy[:,1]+80)/r).astype(int); b=np.floor((xy[:,0]+180)/(r/np.maximum(np.cos(np.radians((a+.5)*r-80)),.15))).astype(int); key=a*10000+b
A=np.floor((xy[:,1]+80)/3).astype(int); B=np.floor((xy[:,0]+180)/(3/np.maximum(np.cos(np.radians((A+.5)*3-80)),.15))).astype(int); blk=A*1000+B
E=[4,10,15,25,50,75,100,400]; rng=np.random.default_rng(0); print("RMSE (m) [95% interval over 3 degree blocks]; regional = mean error of a ~67 km cell with at least 20 points")
rows=[]
for lo,hi in zip([0]+E[:-1],E):
    k=ok&(d>=lo)&(d<hi); u,inv,n=np.unique(key[k],return_inverse=True,return_counts=True); good=n[inv]>=20; ub,bi=np.unique(blk[k][good],return_inverse=True); I=rng.integers(0,len(ub),(1000,len(ub))); nb=np.bincount(bi)
    q=lambda x:(np.sqrt((x).mean()),np.sqrt(np.quantile((np.bincount(bi,x)[I].sum(1)/nb[I].sum(1)),[.025,.975])))
    print(f"\n{lo}-{hi} km: {k.sum()} points, {good.sum()} used, {len(ub)} blocks, {(n>=20).sum()} cells")
    for m,p in P.items():
        e=(p-y)[k]; g=(np.bincount(inv,e)/n)[inv][good]; e=e[good]; t,tc=q(e**2); R,rc=q(g**2); D,dc=q((e-g)**2); print(f"  {m:9} total {t:4.0f} [{tc[0]:.0f}, {tc[1]:.0f}]  regional {R:4.0f} [{rc[0]:.0f}, {rc[1]:.0f}]  detail {D:4.0f} [{dc[0]:.0f}, {dc[1]:.0f}]  regional share of MSE {100*R*R/t/t:.0f}%"); rows.append((lo,hi,t,R,D))
