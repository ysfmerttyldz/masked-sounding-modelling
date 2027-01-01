# table of cells (0.6 degrees) with regional errors of the three maps and features; no model is fitted here
import numpy as np, netCDF4; from scipy.spatial import cKDTree
Z=np.load("data/g5.npz"); S=Z["ship"]; I,J=np.where(S<0); V=lambda la,lo:np.c_[np.cos(np.radians(la))*np.cos(np.radians(lo)),np.cos(np.radians(la))*np.sin(np.radians(lo)),np.sin(np.radians(la))].astype("f4"); q=np.random.default_rng(0).choice(len(I),len(I)//4,replace=False); t=cKDTree(V(-80+(I[q]+.5)/12,-180+(J[q]+.5)/12)); sed=Z["sed"]; na=~np.isfinite(Z["age"])
W=netCDF4.Dataset("bench/topo_low.nc"); print({k:(v.shape,v.dtype) for k,v in W.variables.items()}); ny,nx=W["z"].shape; la0=np.asarray(W["lat"][:]) if "lat" in W.variables else np.asarray(W["y"][:]); lo0=np.asarray(W["lon"][:]) if "lon" in W.variables else np.asarray(W["x"][:]); G=np.asarray(W["z"][:],"f4")
from scipy.ndimage import map_coordinates
w=lambda la,lo:map_coordinates(G,[(la-la0[0])/(la0[1]-la0[0]),((lo-lo0[0])%360)/(lo0[1]-lo0[0])],order=1,mode="nearest")
def table(name,la,lo,y,d,M,T,Wp=None,A=None):
    if Wp is None: Wp=w(la,lo)
    f=np.isfinite(M+T[0]+T[1]+T[2]+Wp+y)&(y<0); la,lo,y,d,M,Wp=(x[f] for x in(la,lo,y,d,M,Wp)); T=T[:,f]
    a=np.floor((la+80)/.6).astype(int); b=np.floor((lo+180)/(.6/np.cos(np.radians((a+.5)*.6-80)))).astype(int); u,g=np.unique(a.astype(np.int64)*10000+b,return_inverse=True); n=np.bincount(g); m=lambda x:np.bincount(g,x)/n
    cl,co=m(la),np.zeros(len(u)); s_,c_=m(np.sin(np.radians(lo))),m(np.cos(np.radians(lo))); co=np.degrees(np.arctan2(s_,c_)); k=t.query(V(cl,co),k=[1,5,50,500])[0]*6371; i=np.clip(((cl+80)*12).astype(int),0,1919); j=((co+180)*12).astype(int)%4320
    X=np.c_[np.log(m(d)+1),np.log(k[:,1:]+1),np.log1p(np.nan_to_num(sed[i,j])),np.isfinite(sed[i,j]),na[i,j],m(M)/1000,m(T[0]-T[1])/100,m(Wp-T[1])/100,m(Wp-T[0])/100,m(T[2]-T[1])/100]
    np.savez(f"data/fuse_{name}.npz",X=X.astype("f4"),la=cl,lo=co,n=n,d=m(d),e=np.c_[m(M-T[1]+T[0]-y),m(M-y),m(M-T[1]+Wp-y)],g=g.astype("i4"),pe=(M-y).astype("f4"),pc=np.c_[T[0]-T[1],Wp-T[1]].astype("f4"),pla=la.astype("f4"),plo=lo.astype("f4"),pd=d.astype("f4"),keep=np.where(f)[0]); print(name,len(u),"cells",len(y),"points","max lat",la.max().round(1))
d=np.load("bench/dist.npy"); k=np.where(d>=10)[0]; p=np.asarray(np.load("bench/gebco.npy",mmap_mode="r")[k]).astype("f8"); T=np.asarray(np.load("data/full_low.npy",mmap_mode="r")[:,k]); tl=np.load("bench/at_SIO_DNN_topo_low.npz")["topo_low"][k]; chk=w(p[:,1],p[:,0]); print("topo_low: own reading against stored",np.nanquantile(abs(chk-tl),(.5,.99)).round(1)); table("pub",p[:,1],p[:,0],p[:,2],d[k],np.load("data/mean_pub.npz")["p"][k],T,chk)
B=np.load("data/new26_cells.npz"); K=np.load("data/new26_blind.npy"); la,lo,dd=(B[c][K].astype("f8") for c in("la","lo","d")); table("blind",la,lo,np.load("data/blind_y.npz")["y"],dd,np.load("data/blind_pub.npz")["M"],np.load("data/blind_low.npy"))
P=np.load("data/pang_cells.npz"); Q=np.load("data/pang_pred.npz"); table("cruise",*(P[c].astype("f8") for c in("la","lo","y","d")),Q["M"],np.stack([Q["ours"],Q["Mlow"],Q["Ulow"]]))
