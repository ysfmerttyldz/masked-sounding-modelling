# GEBCO_2026 direct soundings (type grid only, no depths): distance to training soundings and to old test points
import numpy as np, netCDF4 as nc, rasterio, zipfile, time
from scipy.spatial import cKDTree
t=time.time(); xyz=lambda lo,la:(lambda a,b:np.stack([np.cos(b)*np.cos(a),np.cos(b)*np.sin(a),np.sin(b)],1).astype("f4"))(np.radians(lo),np.radians(la))
N=np.zeros((10800,21600),"u1")   # 1' cells, south to north: number of direct 15" cells; M: multibeam or mixed direct
for n in zipfile.ZipFile("gebco26/tid.zip").namelist():
    if not n.endswith(".tif"): continue
    f=rasterio.open("zip://gebco26/tid.zip!"+n); a=f.read(1); k=((a==11)|(a==17)).reshape(5400,4,5400,4).sum((1,3)).astype("u1")[::-1]; i=round((f.bounds.bottom+90)*60); j=round((f.bounds.left+180)*60); N[i:i+5400,j:j+5400]=k
print("1' cells with multibeam or mixed direct data",(N>0).sum(),round(time.time()-t),"s",flush=True)
s=nc.Dataset("data/topo_ship.nc")["z"]; S=np.zeros((9600,21600),bool)
for i in range(0,9600,1200): S[i:i+1200]=np.ma.filled(s[i:i+1200],np.nan)<0
c5=S.reshape(1920,5,4320,5).any((1,3)); C=(N[600:10200]>=8)&~np.repeat(np.repeat(c5,5,0),5,1); I,J=np.where(C); la,lo=-80+(I+.5)/60,-180+(J+.5)/60; print("candidates outside 5' cells with training data",len(I),round(time.time()-t),"s",flush=True)
A,B=np.where(S); p=xyz(-180+(B+.5)/60,-80+(A+.5)/60); q=xyz(lo,la); D=lambda P:2*6371*np.arcsin(np.clip(cKDTree(P,balanced_tree=False,compact_nodes=False).query(q,workers=6)[0]/2,0,1))
d=D(p); print("training distance",round(time.time()-t),"s",flush=True); xy=np.load("bench/gebco.npy"); o=D(xyz(xy[:,0],xy[:,1])); print("old test distance",round(time.time()-t),"s",flush=True)
np.savez("data/new26_cells.npz",la=la.astype("f4"),lo=lo.astype("f4"),d=d.astype("f4"),o=o.astype("f4"),n=N[600:10200][I,J]); r=np.floor((la+80)/3).astype(int); b=r*1000+np.floor((lo+180)/(3/np.cos(np.radians((r+.5)*3-80)))).astype(int)
print("\nabs(lat)<75, cells / 3-degree blocks, by distance to the nearest OLD TEST POINT"); g=abs(la)<75
for a0,a1 in((10,25),(25,50),(50,100),(100,999),(25,999)):
    z=g&(d>=a0)&(d<a1); print(f"{a0}-{a1} km:"+"".join(f"  >{m} km: {(z&(o>m)).sum()} / {len(np.unique(b[z&(o>m)]))}" for m in(0,2,10,25)),flush=True)
z=g&(d>=25)&(o>10); u,c=np.unique(b[z],return_counts=True); print("\nlargest blocks beyond 25 km, >10 km from old points"); [print(round(la[z][b[z]==u[k]].mean(),1),round(lo[z][b[z]==u[k]].mean(),1),c[k]) for k in np.argsort(-c)[:15]]; print(round(time.time()-t),"s")
