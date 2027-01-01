import sys,time; from core import *; import lightgbm as lgb
from scipy.spatial import cKDTree
part=int(sys.argv[1]); ship=Z["ship"]; oc=np.isfinite(ship)&(ship<0); I,J=np.where(oc); la=-80+(I+.5)/12; lo=-180+(J+.5)/12
xyz=lambda a,b:np.stack([np.cos(np.radians(a))*np.cos(np.radians(b)),np.cos(np.radians(a))*np.sin(np.radians(b)),np.sin(np.radians(a))],-1)
P3=xyz(la,lo).astype("f4"); y=ship[I,J]; COL=["g25","g50","g100","g200","g400","sed","age","coast"]; F=np.stack([Z[k][I,J] for k in COL],1)
jobs=[(s,f) for s in("old","new") for f in range(10)][part::4]
for s,f in jobs:
    S=np.load("data/sites.npy" if s=="old" else "data/sites_new.npy"); fo=np.load("data/fold0.npy" if s=="old" else "data/fold_new.npy"); q=fo==f
    d,_=cKDTree(xyz(S[q,0],S[q,1])).query(P3,workers=4); far=np.where(d>2*np.sin(600/6371/2))[0]; w=np.cos(np.radians(la[far]))
    tr=np.random.default_rng(100+f).choice(far,400000,replace=False,p=w/w.sum())
    m=lgb.LGBMRegressor(n_estimators=400,learning_rate=.05,num_leaves=63,min_child_samples=200,subsample=.7,subsample_freq=1,n_jobs=4,verbose=-1,random_state=0).fit(F[tr],y[tr])
    m.booster_.save_model(f"data/m_{s}_{f}.txt")
print(part,"done")
