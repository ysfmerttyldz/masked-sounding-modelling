import numpy as np, netCDF4 as nc, sys   # values of a published grid at the test points (nearest cell) and its 5' average
n=sys.argv[1]; out=sys.argv[2]; xy=np.load("bench/gebco.npy"); D=nc.Dataset(f"bench/{n}.nc"); v=D[[k for k in D.variables if D[k].ndim==2][0]]; g=lambda *a:np.asarray(D[[k for k in D.variables if k in a][0]][:]); la,lo=g("lat","y","latitude"),g("lon","x","longitude"); print(n,v.shape,v.dtype,la[[0,-1]],lo[[0,-1]],flush=True)
assert la[0]<la[-1] and lo[0]<lo[-1]; sh=360 if lo[0]>=-1 else 0; x=xy[:,0]+np.where(xy[:,0]<lo[0]-.02,360,0) if sh else xy[:,0]; near=lambda a,q:np.searchsorted((a[1:]+a[:-1])/2,q); I,J=near(la,xy[:,1]),near(lo,x); P=np.full(len(xy),np.nan,"f4"); S=np.zeros((1920,4320)); C=np.zeros((1920,4320)); jj=np.floor(((lo+180)%360)*12).astype(int)%4320; B=600; o=np.argsort(I,kind="stable"); Is=I[o]
for a in range(0,len(la),B):
    b=np.ma.filled(v[a:a+B],np.nan).astype("f4"); k=o[np.searchsorted(Is,a):np.searchsorted(Is,a+B)]; P[k]=b[I[k]-a,J[k]]; i5=np.floor((la[a:a+B]+80)*12).astype(int); f=np.isfinite(b)
    for r in np.unique(i5):
        if 0<=r<1920: q=i5==r; S[r]+=np.bincount(jj,np.where(f[q],b[q],0).sum(0),4320); C[r]+=np.bincount(jj,f[q].sum(0),4320)
np.savez(out,p=P,g=np.where(C>0,S/np.maximum(C,1),np.nan).astype("f4")); e=P-xy[:,2]; k=np.isfinite(e); print("points",k.mean().round(4),"RMSE on all test points",np.sqrt((e[k]**2).mean()).round(1),"SD",e[k].std().round(1))
