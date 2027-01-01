import sys,time; from core import *; import lightgbm as lgb
from scipy.spatial import cKDTree
part=int(sys.argv[1]); t=time.time(); S=np.load("data/sites.npy"); fold=np.random.default_rng(5).permutation(len(S))%10; np.save(f"data/fold{part}.npy",fold)
ship=Z["ship"]; oc=np.isfinite(ship)&(ship<0); I,J=np.where(oc); la=-80+(I+.5)/12; lo=-180+(J+.5)/12
xyz=lambda a,b:np.stack([np.cos(np.radians(a))*np.cos(np.radians(b)),np.cos(np.radians(a))*np.sin(np.radians(b)),np.sin(np.radians(a))],-1)
Q=xyz(S[:,0],S[:,1]); P3=xyz(la,lo).astype("f4"); y=ship[I,J]
G=["g25","g50","g100","g200","g400"]; sets=dict(grav=G,geo=["sed","age","coast"],all=G+["sed","age","coast"])
F={k:Z[k] for k in sets["all"]}; W=[window(*s[:2]) for s in S]
for f in range(part,10,3):
    q=np.where(fold==f)[0]; d,_=cKDTree(Q[q]).query(P3,workers=5); far=np.where(d>2*np.sin(600/6371/2))[0]
    rng=np.random.default_rng(100+f); w=np.cos(np.radians(la[far])); tr=rng.choice(far,400000,replace=False,p=w/w.sum())
    for name,cols in sets.items():
        m=lgb.LGBMRegressor(n_estimators=400,learning_rate=.05,num_leaves=63,min_child_samples=200,subsample=.7,subsample_freq=1,n_jobs=5,verbose=-1,random_state=0)
        m.fit(np.stack([F[k][I[tr],J[tr]] for k in cols],1),y[tr])
        out=[m.predict(np.stack([F[k][W[s][0],W[s][1]].ravel() for k in cols],1)).reshape(N,N).astype("f4") for s in q]
        np.savez(f"data/pred_{name}_{f}.npz",sites=q,p=np.array(out))
    print(f,len(q),len(far),round(time.time()-t),"s",flush=True)
