import numpy as np, json; from scipy.optimize import least_squares
s=np.load("data/g5.npz")["ship"]; g=np.load("data/mean_pub.npz")["g"]; I,J=np.where((s<0)&np.isfinite(g)); e=np.clip(s[I,J]-g[I,J],-3000,3000).astype("f8"); la,lo=-80+(I+.5)/12,-180+(J+.5)/12; r=np.random.default_rng(0); q=r.permutation(len(e))[:400000]; q=q[r.random(len(q))<np.cos(np.radians(la[q]))]; e,la,lo=e[q],la[q],lo[q]; print(len(e),"rms",e.std(),"mean",e.mean())
V=np.c_[np.cos(np.radians(la))*np.cos(np.radians(lo)),np.cos(np.radians(la))*np.sin(np.radians(lo)),np.sin(np.radians(la))]; ed=np.r_[0,10,15,20,30,40,60,80,120,160,240,320,480,640,900]; S=np.zeros(len(ed)-1); N=S.copy()
for p in np.array_split(r.choice(len(e),4000,replace=False),40):
    d=6371*np.arccos(np.clip(V[p]@V.T,-1,1)); G=.5*(e[p][:,None]-e[None])**2; k=np.digitize(d,ed)-1; k[d<1e-3]=99; o=k<len(S); S+=np.bincount(k[o],G[o],len(S)); N+=np.bincount(k[o],minlength=len(S))
G=S/N; h=.5*(ed[1:]+ed[:-1]); f=lambda x:np.exp(x[4])+np.exp(x[0])*(1-np.exp(-h/np.exp(x[1])))+np.exp(x[2])*(1-np.exp(-h/np.exp(x[3])))
R=least_squares(lambda x:np.log(f(x)/G),np.log([3e3,25,2e3,200,3e3]),bounds=(np.log([10,5,10,60,1]),np.log([1e6,80,1e6,3000,1e5]))); q=np.exp(R.x); print("semivariance",G.round(),"fit",f(R.x).round(),"variogram",q.round(1)); json.dump(list(q),open("data/reskrig.json","w"))
