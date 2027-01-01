# mean error of the two repeats in the Arctic, weights fixed, trainings drawn with the blocks
import numpy as np; import fuse1 as F; from fuse1 import P,A,fit,weight,blk
M=fit(P,A&(P["d"]>=10),4); d=np.load("bench/dist.npy"); K=np.where(d>=10)[0][P["keep"]]; pos=np.full(len(d),-1); pos[K]=np.arange(len(K)); g=P["g"]; m=len(P["X"]); T1=np.load("data/full_low.npy",mmap_mode="r")[1]; R=[]
for n in("loc2000_0","loc2000_1"):
    a=np.load(f"data/arc_{n}.npz"); q=pos[a["k"]]; w=(q>=0)&np.isfinite(a["t"]); z=q[w]; c=(a["t"]-np.asarray(T1[a["k"]]))[w]; N=np.bincount(g[z],minlength=m); dc=(np.bincount(g[z],c.astype("f8"),m)-np.bincount(g[z],P["pc"][z,0].astype("f8"),m))/np.maximum(N,1); X=P["X"].copy(); X[:,7]+=dc/100; X[:,9]-=dc/100; W=weight(M,X,[0,2],4)[g[z]]; R.append(P["pe"][z]+W[:,0]*c+W[:,2]*P["pc"][z,1])
e0=P["pe"][z]; _,b=np.unique(blk(P["pla"][z].astype("f8"),P["plo"][z].astype("f8")),return_inverse=True); n=np.bincount(b); S=[np.bincount(b,e.astype("f8")**2) for e in(e0,*R)]; r=np.random.default_rng(0); f=lambda s,I:np.sqrt(s[I].sum()/n[I].sum()); al=np.arange(len(n)); print("mean of five",f(S[0],al).round(1),"repeats",[f(s,al).round(1) for s in S[1:]],"difference of the mean",round(np.mean([f(s,al) for s in S[1:]])-f(S[0],al),1)); v=[]
for _ in range(4000): I=r.integers(0,len(n),len(n)); v.append(np.mean([f(S[1+t],I) for t in r.integers(0,2,2)])-f(S[0],I))
print(np.quantile(v,(.025,.975)).round(1))
