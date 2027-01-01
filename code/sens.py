# regional and detail error of UON and of the five-model mean for four cell sizes and minimum counts
import numpy as np
xy=np.load("bench/gebco.npy"); d=np.load("bench/dist.npy"); lo,la,y=xy.T; U=np.load("bench/at_UON_DNN.npz")["UON_DNN"]; M=np.load("data/mean_pub.npz")["p"]; T=np.load("data/full_low.npy"); ok=np.isfinite(U)&np.isfinite(M)&np.isfinite(T).all(0)&(abs(la)<75); la,lo,y,d=la[ok],lo[ok],y[ok],d[ok]; E={"UON":(U[ok]-y),"MEAN":(M[ok]-y),"MEAN+ours":(M[ok]-T[1][ok]+T[0][ok]-y)}
R=((0,4),(4,10),(10,25),(25,50),(50,400)); print("regional / detail RMSE (m), unbiased split: sum of squares within cells divided by (n-1); points used %")
for km in(33,67,100,135):
    s=km/111.19; a=np.floor((la+80)/s).astype("i8"); c=a*100000+np.floor((lo+180)/(s/np.cos(np.radians((a+.5)*s-80)))).astype("i8")
    for mn in(2,10,30):
        for k,e in E.items():
            if k!="MEAN" and mn!=10: continue
            t=[]
            for r0,r1 in R:
                z=(d>=r0)&(d<r1); u,i,n=np.unique(c[z],return_inverse=True,return_counts=True); g=n>=mn; w=e[z].astype("f8"); m=np.bincount(i,w)/n; ss=np.bincount(i,w*w)-n*m*m; det=ss[g].sum()/(n[g]-1).sum(); reg=max((n[g]*m[g]**2).sum()/n[g].sum()-det*g.sum()/n[g].sum(),0); t.append(f"{reg**.5:5.0f} /{det**.5:4.0f} ({100*n[g].sum()/n.sum():3.0f}%)")
            print(f"{km:4} km  min {mn:2}  {k:10}","  ".join(t),flush=True)
