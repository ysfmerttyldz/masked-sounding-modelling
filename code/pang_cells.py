# one arc-minute cells from the raw soundings, distance to training, check of the reader near training soundings (rule fixed before the depths were read). No published map is read.
import numpy as np, glob, os, re, json, time, netCDF4 as nc, rawmb
from scipy.spatial import cKDTree
t0=time.time(); N={o[1]:o[0] for o in json.load(open("data/pang_files.json"))}; Q={}
for f in sorted(glob.glob("pangaea_raw/*.all")+glob.glob("pangaea_raw/*.s7k")):
    c=N[os.path.basename(f).split("__")[0]]; a=rawmb.all_(f)[0] if f.endswith(".all") else rawmb.s7k_xyz(f)
    if len(a): Q.setdefault(c,[]).append(a.astype("f8"))
xyz=lambda la,lo:(lambda a,b:np.stack([np.cos(b)*np.cos(a),np.cos(b)*np.sin(a),np.sin(b)],1).astype("f4"))(np.radians(lo),np.radians(la)); O=[]
for c,v in Q.items():
    v=np.concatenate(v); i=np.floor((v[:,0]+90)*60).astype(np.int64); j=np.floor((v[:,1]+180)*60).astype(np.int64)%21600; k=i*21600+j; o=np.lexsort((v[:,2],k)); k=k[o]; z=v[o,2]; u,s,n=np.unique(k,return_index=True,return_counts=True); g=n>=20
    for a,b,m in zip(u[g],s[g],n[g]): w=z[b:b+m]; q=np.median(w); O.append((c,(a//21600+.5)/60-90,(a%21600+.5)/60-180,q,np.median(abs(w-q))/abs(q),m))
c=np.array([o[0] for o in O]); la,lo,y,mad,n=(np.array([o[k] for o in O]) for k in range(1,6)); bad=mad>.05; print("cells",len(y),"dropped for spread",bad.sum(),round(time.time()-t0),"s"); g=~bad&(abs(la)<75)&(la>-80); c,la,lo,y,n=c[g],la[g],lo[g],y[g],n[g]
s=nc.Dataset("data/topo_ship.nc")["z"]; S=np.concatenate([np.ma.filled(s[i:i+1200],np.nan).astype("f4") for i in range(0,9600,1200)]); A,B=np.where(S<0); e,h=cKDTree(xyz(-80+(A+.5)/60,-180+(B+.5)/60),balanced_tree=False,compact_nodes=False).query(xyz(la,lo),workers=4); d=2*6371*np.arcsin(np.clip(e/2,0,1)); T=S[A[h],B[h]]; print("distances",round(time.time()-t0),"s")
for x in np.unique(c): k=(c==x)&(d<5); r=(y-T)[k]/abs(T[k]) if k.any() else np.array([np.nan]); print(f"{x}: cells {(c==x).sum()}, beyond 25 km {((c==x)&(d>=25)).sum()}; check within 5 km: {k.sum()} cells, median difference {100*np.median(r):.2f}% of the depth, median absolute {100*np.median(abs(r)):.2f}%")
np.savez("data/pang_cells.npz",c=c,la=la,lo=lo,y=y,n=n,d=d)
