import numpy as np; from core import *; from scipy.spatial import cKDTree
xy=np.load("bench/gebco.npy",mmap_mode="r"); d=np.load("bench/dist.npy"); k=np.where((d>=50)&(xy[:,2]<0))[0]; p=np.asarray(xy[k]).astype("f8"); M=np.load("data/mean_pub.npz")["p"][k]; TL=np.asarray(np.load("data/full_low.npy",mmap_mode="r")[:,k]); ok=np.isfinite(M)&np.isfinite(TL).all(0); k,p,M,TL=k[ok],p[ok],M[ok],TL[:,ok]
r=.6; a=np.floor((p[:,1]+80)/r).astype(int); b=np.floor((p[:,0]+180)/(r/np.cos(np.radians((a+.5)*r-80)))).astype(int); u,inv=np.unique(a.astype(np.int64)*10000+b,return_inverse=True); la=(u//10000+.5)*r-80; lo=(u%10000+.5)*r/np.cos(np.radians(la))-180; n=np.bincount(inv); ce=lambda v:np.bincount(inv,v)/n; e0,e1=ce(M-p[:,2]),ce(M-TL[1]+TL[0]-p[:,2]); g=n>=10
W=np.load("data/swot5.npz")["sg"]; ship=Z["ship"]; S=int(400/H); R=RAD<=400; out=np.full((len(u),4),np.nan)
def hp(z):   # remove the wide part with weights of the known cells
    k=np.isfinite(z); w=gaussian_filter(k.astype(float),75/H,mode="nearest"); return np.where(k,z-gaussian_filter(np.where(k,z,0),75/H,mode="nearest")/np.maximum(w,1e-6),np.nan)
for s in np.where(g)[0]:
    i,j,o=window(la[s],lo[s]); h=np.where(o,ship[i,j],np.nan).astype("f8"); h[h>=0]=np.nan; q=np.isfinite(h)&R
    if q.sum()<60: continue
    G=np.where(o,W[i,j],np.nan).astype("f8"); Gk=np.where(np.isfinite(h),G,np.nan); x,y=hp(h)[q],hp(Gk)[q]; m=np.isfinite(x)&np.isfinite(y); out[s]=np.corrcoef(x[m],y[m])[0,1],q.sum(),np.polyfit(y[m],x[m],1)[0],np.nanmedian(Z["sed"][i,j][R])
N_=la>=75; f=lambda v,z:np.sqrt((n[z]*v[z]**2).sum()/n[z].sum()); fin=np.isfinite(out[:,0]); print("cells with correlation: Arctic",(fin&N_).sum(),"of",(g&N_).sum(),"elsewhere",(fin&(abs(la)<75)).sum(),"of",(g&(abs(la)<75)).sum())
for t,z in(("Arctic",N_),("elsewhere",abs(la)<75),("Canada Basin 72-80N 160-120W",(la>72)&(lo<-120)&(lo>-160))): z=z&fin; print(t,z.sum(),"correlation quartiles",np.quantile(out[z,0],(.1,.25,.5,.75,.9)).round(2),"slope",np.median(out[z,2]).round(1),"soundings",np.median(out[z,1]),"sediment",np.nanmedian(out[z,3]).round())
for t,z in(("elsewhere",abs(la)<75),("Arctic",N_)):
    for A,B in((-1,.1),(.1,.3),(.3,.5),(.5,.7),(.7,1)):
        q=z&fin&(out[:,0]>=A)&(out[:,0]<B)
        if q.sum()>4: print(f"  {t} correlation {A} to {B}: {q.sum()} cells, regional error mean {f(e0,q):.0f} ours {f(e1,q):.0f}")
np.savez("data/corr_arctic.npz",la=la,lo=lo,n=n,e0=e0,e1=e1,out=out)
