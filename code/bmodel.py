# input model on the shared training soundings only (no test point is ever used)
from core import *; import lightgbm as lgb
ship=Z["ship"]; oc=np.isfinite(ship)&(ship<0); I,J=np.where(oc); COL=["g25","g50","g100","g200","g400","sed","age","coast"]; F=np.stack([Z[k][I,J] for k in COL],1); w=np.cos(np.radians(-80+(I+.5)/12))
tr=np.random.default_rng(7).choice(len(I),400000,replace=False,p=w/w.sum())
lgb.LGBMRegressor(n_estimators=400,learning_rate=.05,num_leaves=63,min_child_samples=200,subsample=.7,subsample_freq=1,n_jobs=5,verbose=-1,random_state=0).fit(F[tr],ship[I,J][tr]).booster_.save_model("data/m_bench.txt")
import netCDF4 as nc
v=nc.Dataset("bench/UON_DNN.nc")["z"]; out=np.full((1920,4320),np.nan,"f4")
for i in range(0,9600,480):
    a=np.ma.filled(v[i:i+480],np.nan).reshape(96,5,4320,5); n=np.isfinite(a).sum((1,3)); out[i//5:i//5+96]=np.where(n>0,np.nansum(a,(1,3))/np.maximum(n,1),np.nan)
np.save("data/uon5.npy",out)
xy=np.load("bench/gebco.npy"); d=np.load("bench/dist.npy"); k=np.where((d>=10)&(xy[:,2]<0)&(abs(xy[:,1])<75))[0]; r=.6; x=xy[k]
a=np.floor((x[:,1]+80)/r).astype(int); b=np.floor((x[:,0]+180)/(r/np.cos(np.radians((a+.5)*r-80)))).astype(int); u,inv,n=np.unique(a*10000+b,return_inverse=True,return_counts=True); far=np.bincount(inv,d[k]>=25)
rng=np.random.default_rng(3); A=np.where(far>=20)[0]; Bn=np.where((far==0)&(n>=20))[0]; use=np.r_[A,rng.choice(Bn,1500,replace=False)]; lat=u//10000; la=(lat+.5)*r-80; lo=(u%10000+.5)*r/np.cos(np.radians(la))-180
np.savez("data/bench_cells.npz",la=la[use],lo=lo[use],key=u[use]); o=np.argsort(inv,kind="stable"); st=np.r_[0,np.cumsum(n)]; np.savez("data/bench_pts.npz",pts=k[o],start=st[:-1][use],end=st[1:][use]); print(len(A),"cells with points beyond 25 km,",len(use),"in total")
