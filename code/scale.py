import numpy as np
from scipy.spatial import cKDTree
xy=np.load("bench/gebco.npy",mmap_mode="r"); d=np.load("bench/dist.npy"); q=np.where(d>=50)[0]; lo,la,y=np.asarray(xy[q]).T.astype("f8"); M=np.load("data/mean_pub.npz")["p"][q]; T=np.load("data/full_low.npy",mmap_mode="r")[:,q]; ok=np.isfinite(M)&np.isfinite(T).all(0)&(abs(la)<75); la,lo,y,M=la[ok],lo[ok],y[ok],M[ok]; T=np.asarray(T[:,ok]); e0=(M-y).astype("f8"); e1=e0-T[1]+T[0]
r=np.floor((la+80)/3); b=(r*1000+np.floor((lo+180)/(3/np.cos(np.radians((r+.5)*3-80))))).astype(int); ub,bi=np.unique(b,return_inverse=True); g=np.random.default_rng(0); print("points",len(la),"blocks",len(ub))
X=6371*np.c_[np.cos(np.radians(la))*np.cos(np.radians(lo)),np.cos(np.radians(la))*np.sin(np.radians(lo)),np.sin(np.radians(la))]; w=1/np.bincount(bi)[bi]**.5; s=g.choice(len(la),6000,replace=False,p=w/w.sum()); E=np.array([1.5,3,6,12,25,50,75,100,150,200,300,400]); S=np.zeros((2,len(ub),len(E)-1)); N=np.zeros((len(ub),len(E)-1)); t=cKDTree(X)
sub=g.choice(len(la),min(len(la),30000),replace=False); t2=cKDTree(X[sub])
for near,tr,ids in((True,t,np.arange(len(la))),(False,t2,sub)):
    for i,nb in zip(s,tr.query_ball_point(X[s],25 if near else 400)):
        j=ids[np.array(nb,int)]; h=np.linalg.norm(X[j]-X[i],axis=1); k=np.searchsorted(E,h)-1; z=(k>=0)&(k<len(E)-1)&((h<25) if near else (h>=25)); j,k=j[z],k[z]; n=np.bincount(k,minlength=len(E)-1); f=1/np.maximum(n,1)**.5; N[bi[i]]+=n*f
        for c,e in enumerate((e0,e1)): S[c,bi[i]]+=np.bincount(k,.5*(e[j]-e[i])**2,len(E)-1)*f
I=g.integers(0,len(ub),(2000,len(ub))); out=[]
for k in range(len(E)-1):
    a,c=[np.sqrt(S[m,:,k].sum()/N[:,k].sum()) for m in(0,1)]; A,C=[np.sqrt(S[m,I,k].sum(1)/N[I,k].sum(1)) for m in(0,1)]; dr=100*(1-C/A); row=[E[k],E[k+1],a,*np.quantile(A,[.025,.975]),c,*np.quantile(C,[.025,.975]),100*(1-c/a),*np.quantile(dr,[.025,.975]),(N[:,k]>0).sum()]; out.append(row); print("%5.1f-%5.1f km  mean %5.0f [%4.0f,%4.0f]  +ours %5.0f [%4.0f,%4.0f]  lower by %5.1f%% [%5.1f,%5.1f]  blocks %d"%tuple(row))
np.save("data/scale.npy",np.array(out))
