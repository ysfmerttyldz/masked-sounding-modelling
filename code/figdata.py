# numbers behind the candidate figures; every value comes from saved predictions
import numpy as np
xy=np.load("bench/gebco.npy"); d=np.load("bench/dist.npy"); lo,la,y=xy.T; M=np.load("data/mean_pub.npz")["p"]; T=np.load("data/full_low.npy"); ok=np.isfinite(M)&np.isfinite(T).all(0)&(abs(la)<75); la,lo,d=la[ok],lo[ok],d[ok]; e0=(M[ok]-y[ok]).astype("f8"); e1=e0-T[1][ok]+T[0][ok]; out={}
R=((0,4),(4,10),(10,25),(25,50),(50,75),(75,400)); s=67/111.19; a=np.floor((la+80)/s).astype("i8"); c=a*100000+np.floor((lo+180)/(s/np.cos(np.radians((a+.5)*s-80)))).astype("i8"); r=np.floor((la+80)/3).astype(int); b=r*1000+np.floor((lo+180)/(3/np.cos(np.radians((r+.5)*3-80)))).astype(int); A=[]
for r0,r1 in R:
    z=(d>=r0)&(d<r1); u,i,n=np.unique(c[z],return_inverse=True,return_counts=True); bc=np.zeros(len(u),int); bc[i]=b[z]; ub,bi=np.unique(bc,return_inverse=True); g=n>=2; I=np.random.default_rng(0).integers(0,len(ub),(2000,len(ub))); w=lambda v:np.bincount(bi[g],v[g],len(ub)); row=[]
    for e in(e0,e1):
        m=np.bincount(i,e[z])/n; ss=np.maximum(np.bincount(i,e[z]**2)-n*m*m,0); S=[w(ss),w(n-1.),w(n*m*m),w(n*1.),w(np.ones(len(n)))]
        def f(q): det=q[0]/q[1]; return np.sqrt(np.maximum(q[2]/q[3]-det*q[4]/q[3],0)),np.sqrt(det)
        p=f([v.sum() for v in S]); q=f([v[I].sum(1) for v in S]); row+=[(p[k],*np.quantile(q[k],[.025,.975])) for k in(0,1)]
    A.append(row); print(r0,r1,len(ub),np.round([x[0] for x in row]),flush=True)
out["split"]=np.array(A)   # range, (regional0,detail0,regional1,detail1), (value, low, high)
def regions(la,lo,e0,e1,step=5,mn=50):
    r=np.floor((la+80)/step); w=step/np.cos(np.radians((r+.5)*step-80)); k=np.floor((lo+180)/w); u,i,n=np.unique(r*1000+k,return_inverse=True,return_counts=True); a=u//1000; q=(a+.5)*step-80; w=step/np.cos(np.radians(q)); L0=(u%1000)*w-180; f=lambda e:np.sqrt(np.bincount(i,e**2)/n); g=n>=mn; return np.c_[a*step-80,L0,np.minimum(L0+w,180),f(e0),f(e1),n][g]
z=d>=25; out["pub"]=regions(la[z],lo[z],e0[z],e1[z]); Z=np.load("data/new26_cells.npz"); K=np.load("data/new26_blind.npy"); bla,blo,bd=(Z[k][K].astype("f8") for k in("la","lo","d")); BT=np.load("data/blind_low.npy"); BM=np.load("data/blind_pub.npz")["M"]; by=np.load("data/blind_y.npz")["y"]; k=(bd>=25)&np.isfinite(BM)&np.isfinite(by); be0=(BM-by)[k]; be1=(BM-BT[1]+BT[0]-by)[k]; out["blind"]=regions(bla[k],blo[k],be0,be1)
for n in("pub","blind"): q=out[n]; print(n,len(q),"regions, lower error in",(q[:,4]<q[:,3]).mean().round(3),"median change m",np.median(q[:,4]-q[:,3]).round(1))
# example regions of the blind test: 25th, 50th, 75th percentile of the change in RMSE among 6 degree regions with 400+ cells
q=regions(bla[k],blo[k],be0,be1,6,400); ch=(q[:,4]-q[:,3])/q[:,3]; o=np.argsort(ch); pick=[o[int(round(p*(len(o)-1)))] for p in(.25,.5,.75)]; print("example regions among",len(q),[(q[j].round(1).tolist(),round(100*ch[j])) for j in pick]); out["ex"]=q[pick]
for h,j in enumerate(pick): g=(bla[k]>=q[j,0])&(bla[k]<q[j,0]+6)&(blo[k]>=q[j,1])&(blo[k]<q[j,2]); out[f"ex{h}"]=np.c_[bla[k][g],blo[k][g],be0[g],be1[g]]
np.savez("data/figdata.npz",**out)
