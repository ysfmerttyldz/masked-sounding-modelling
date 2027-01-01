import numpy as np, netCDF4 as nc
Z=np.load("data/new26_cells.npz"); K=np.load("data/new26_blind.npy"); la,lo,d=(Z[k][K].astype("f8") for k in("la","lo","d"))
def at(f):
    D=nc.Dataset(f); v=D[[k for k in D.variables if D[k].ndim==2][0]]; A=np.asarray(D[[k for k in D.variables if k in("lat","y","latitude")][0]][:]); O=np.asarray(D[[k for k in D.variables if k in("lon","x","longitude")][0]][:]); assert A[0]<A[-1] and O[0]<-179; nr=lambda a,q:np.searchsorted((a[1:]+a[:-1])/2,q); I,J=nr(A,la),nr(O,lo); p=np.full(len(la),np.nan)
    for a in range(0,len(A),600): k=(I>=a)&(I<a+600); b=np.ma.filled(v[a:a+600],np.nan); p[k]=b[I[k]-a,J[k]]
    return p
M=at("bench/MEAN.nc"); U=at("bench/UON_DNN.nc"); np.savez("data/blind_pub.npz",M=M,U=U); print("MEAN and UON at the blind points",np.isfinite(M).mean(),np.isfinite(U).mean())
