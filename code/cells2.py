# 1,500 cells of the shared test at 10-25 km that were never used (same rules as bmodel.py)
import numpy as np
xy=np.load("bench/gebco.npy"); d=np.load("bench/dist.npy"); k=np.where((d>=10)&(xy[:,2]<0)&(abs(xy[:,1])<75))[0]; r=.6; x=xy[k]
a=np.floor((x[:,1]+80)/r).astype(int); b=np.floor((x[:,0]+180)/(r/np.cos(np.radians((a+.5)*r-80)))).astype(int); u,inv,n=np.unique(a*10000+b,return_inverse=True,return_counts=True); far=np.bincount(inv,d[k]>=25)
old=np.load("data/bench_cells.npz")["key"]; Bn=np.where((far==0)&(n>=20)&~np.isin(u,old))[0]; use=np.random.default_rng(4).choice(Bn,1500,replace=False); lat=u//10000; la=(lat+.5)*r-80; lo=(u%10000+.5)*r/np.cos(np.radians(la))-180
assert not np.isin(u[use],old).any(); np.savez("data/bench_cells2.npz",la=la[use],lo=lo[use],key=u[use]); o=np.argsort(inv,kind="stable"); st=np.r_[0,np.cumsum(n)]; np.savez("data/bench_pts2.npz",pts=k[o],start=st[:-1][use],end=st[1:][use]); print(len(Bn),"unused cells,",len(use),"taken")
