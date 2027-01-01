import numpy as np, netCDF4 as nc, time
from scipy.spatial import cKDTree
t=time.time(); xy=np.loadtxt("bench/GEBCO.xyz",dtype="f8"); np.save("bench/gebco.npy",xy)
def xyz(lo,la): lo,la=np.radians(lo),np.radians(la); return np.stack([np.cos(la)*np.cos(lo),np.cos(la)*np.sin(lo),np.sin(la)],1).astype("f4")
v=nc.Dataset("data/topo_ship.nc"); L=[]
for i in range(0,9600,800):
    a=np.ma.filled(v["z"][i:i+800],np.nan); I,J=np.where(a<0); L.append(xyz(-180+(J+.5)/60,-80+(I+i+.5)/60))
P=np.concatenate(L); print("training soundings (1')",len(P),"test",len(xy),round(time.time()-t))
d=2*6371*np.arcsin(np.clip(cKDTree(P,balanced_tree=False,compact_nodes=False).query(xyz(xy[:,0],xy[:,1]),workers=4)[0]/2,0,1)); np.save("bench/dist.npy",d.astype("f4"))
print("percentiles km",np.percentile(d,[0,5,25,50,75,95,99,99.9,100]).round(1)); print({k:int((d>k).sum()) for k in(4,10,15,25,50,75,100,200)},round(time.time()-t),"s")
