import numpy as np, netCDF4 as nc, sys, os
xy=np.load("bench/gebco.npy"); d=np.load("bench/dist.npy"); y=xy[:,2]; i=np.clip(np.floor((xy[:,1]+80)*60).astype(int),0,9599); j=np.clip(np.floor((xy[:,0]+180)*60).astype(int),0,21599)
def grid(f):
    D=nc.Dataset(f); n=[k for k in D.variables if D[k].ndim==2][0]; v=D[n]; la=D[[k for k in D.variables if k in("lat","y","latitude")][0]][:]; print(f,n,v.shape,float(la[0]),float(la[-1]),v.dtype); la=np.asarray(la); up=la[0]<la[-1]; L=la if up else la[::-1]; q=np.searchsorted((L[1:]+L[:-1])/2,xy[:,1]); return v,q if up else len(la)-1-q
def at(f):
    v,ii=grid(f); out=np.full(len(i),np.nan,"f4"); assert v.shape[1]==21600
    for a in range(0,v.shape[0],1200): k=(ii>=a)&(ii<a+1200); b=np.ma.filled(v[a:a+1200],np.nan); out[k]=b[ii[k]-a,j[k]]
    return out
P={n:at(f"bench/{n}.nc") for n in sys.argv[1:]}; np.savez("bench/at_"+"_".join(sys.argv[1:])+".npz",**P)
ok=np.all([np.isfinite(p) for p in P.values()],0); print("points used",ok.mean().round(4))
for n,p in P.items():
    e=(p-y)[ok]; print(n,"mean",round(e.mean(),1),"SD",round(e.std(),1),"60%",round(np.quantile(abs(e),.6),1),"RMSE",round(np.sqrt((e**2).mean()),1))
