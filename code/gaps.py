import numpy as np; from scipy.spatial import cKDTree
Z=np.load("data/g5.npz"); s=Z["ship"]; la=-80+(np.arange(1920)+.5)/12; lo=-180+(np.arange(4320)+.5)/12; LA,LO=np.meshgrid(np.radians(la),np.radians(lo),indexing="ij")
V=np.stack([np.cos(LA)*np.cos(LO),np.cos(LA)*np.sin(LO),np.sin(LA)],-1); shp=np.isfinite(s)&(s<0); oc=~(s>0); w=np.cos(LA)
d=np.zeros(s.shape); d[oc]=6371*2*np.arcsin(np.clip(cKDTree(V[shp]).query(V[oc],workers=4)[0]/2,0,1)); un=oc&~shp; t=np.load("bench/dist.npy")
print("share of the ocean without a sounding in its 5' cell",round((w*un).sum()/(w*oc).sum(),3))
for k in(15,25,50,75,100,200): print(f"> {k} km: unsounded ocean {100*(w*(un&(d>k))).sum()/(w*un).sum():.1f}%  whole ocean {100*(w*(oc&(d>k))).sum()/(w*oc).sum():.1f}%  shared test {100*(t>k).mean():.2f}%")
