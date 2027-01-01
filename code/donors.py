import numpy as np; from scipy.spatial import cKDTree
Z=np.load("data/g5.npz"); s=Z["ship"]; la=-80+(np.arange(1920)+.5)/12; lo=-180+(np.arange(4320)+.5)/12; LA,LO=np.meshgrid(np.radians(la),np.radians(lo),indexing="ij")
V=np.stack([np.cos(LA)*np.cos(LO),np.cos(LA)*np.sin(LO),np.sin(LA)],-1); shp=np.isfinite(s)&(s<0); oc=~(s>0)&(abs(np.degrees(LA))<75); d=np.full(s.shape,-1.)
d[oc]=6371*2*np.arcsin(np.clip(cKDTree(V[shp]).query(V[oc],workers=6)[0]/2,0,1)); rng=np.random.default_rng(11); w=np.cos(LA); out=[]; n=12000
for lo_,hi,f in((0,8,.1),(8,15,.25),(15,25,.25),(25,50,.25),(50,100,.1),(100,400,.05)):
    I=np.where((d>=lo_)&(d<hi)); k=rng.choice(len(I[0]),int(n*f),p=w[I]/w[I].sum()); out.append(np.c_[np.degrees(LA[I][k]),np.degrees(LO[I][k]),d[I][k]])
o=np.concatenate(out); np.save("data/donors.npy",o[rng.permutation(len(o))]); print(len(o))
