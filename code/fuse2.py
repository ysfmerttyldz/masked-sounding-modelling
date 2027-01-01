import numpy as np; import fuse1 as F; from fuse1 import P,A,fit,weight
M=fit(P,A&(P["d"]>=10),4); xy=np.load("bench/gebco.npy",mmap_mode="r"); d=np.load("bench/dist.npy"); K=np.where(d>=10)[0][P["keep"]]; pos=np.full(len(d),-1); pos[K]=np.arange(len(K)); hi=P["pla"]>=75; lo=P["plo"]; cb=(lo>-160)&(lo<-120)
from copy import copy
for n in("main",)+tuple("simple0 loc2000_0 loc500_0 smap5k_0".split()):
    D=copy(P); pc=P["pc"].copy(); X=P["X"].copy(); z=hi&(P["pd"]>=25)
    if n!="main":
        a=np.load(f"data/arc_{n}.npz"); T1=np.load("data/full_low.npy",mmap_mode="r")[1][a["k"]]; q=pos[a["k"]]; w=q>=0; v=np.full(len(K),np.nan,"f4"); v[q[w]]=(a["t"]-T1)[w]; z&=np.isfinite(v); pc[z,0]=v[z]; g=P["g"][z]; m=len(X); N=np.bincount(g,minlength=m); c=np.bincount(g,pc[z,0].astype("f8"),m)/np.maximum(N,1); old=np.bincount(g,P["pc"][z,0].astype("f8"),m)/np.maximum(N,1); h=N>0; X[h,7]+=((c-old)/100)[h]; X[h,9]-=((c-old)/100)[h]
    D["pc"]=pc; W=weight(M,X,[0,2],4); print(n); F.score(D,W,z,"  north of 75"); F.score(D,W,z&cb,"  Canada Basin"); F.score(D,W,z&~cb,"  rest"); print("    weight of ours: Canada Basin",W[np.unique(P["g"][z&cb]),0].mean().round(2),"rest",W[np.unique(P["g"][z&~cb]),0].mean().round(2))
