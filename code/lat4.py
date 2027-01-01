import numpy as np
exec(open("band.py").read().split("Z=np.load")[0])
xy=np.load("bench/gebco.npy"); d=np.load("bench/dist.npy"); lo,la,y=xy.T; M=np.load("data/mean_pub.npz")["p"]; import glob; print(glob.glob("data/full*"))
T=np.load("data/full_low.npy"); print("finite beyond 75:",np.isfinite(T).all(0)[abs(la)>75].mean())
for a in(25,50): k=np.isfinite(M)&np.isfinite(T).all(0)&(d>=a); e=(M[k]-y[k]).astype("f8"); rep(la[k],lo[k],e,e-T[1][k]+T[0][k],f"ALL LATITUDES beyond {a} km")
