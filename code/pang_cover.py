import numpy as np, json, re, netCDF4 as nc
from scipy.spatial import cKDTree
O=json.load(open("data/pang_files.json"))
def xyz(la,lo): la,lo=np.radians(la),np.radians(lo); return np.stack([np.cos(la)*np.cos(lo),np.cos(la)*np.sin(lo),np.sin(la)],1)
C=[]; la=[]; lo=[]; F=[]; drop=0; names=sorted({o[0] for o in O})
for n,(c,_,t,a0,o0,a1,o1,s,_) in enumerate(O):
    if t<"2024-10-11": drop+=1; continue
    D=2*6371*np.arcsin(np.linalg.norm(xyz(np.array([a0]),np.array([o0]))-xyz(np.array([a1]),np.array([o1])))/2)
    if D>100: a1,o1,D=a0,o0,0
    m=max(1,int(round(D/2))); w=(np.arange(m)+.5)/m; la+=list(a0*(1-w)+a1*w); lo+=list(o0*(1-w)+((o1-o0+180)%360-180+o0)*w); C+=[names.index(c)]*m; F+=[n]*m
la,lo,C,F=map(np.array,(la,lo,C,F)); lo=(lo+180)%360-180; k=(abs(la)<75); la,lo,C,F=la[k],lo[k],C[k],F[k]
q=np.load("data/g5.npz"); sh=np.nan_to_num(q["ship"],nan=9e4)<0; a,b=np.where(sh); d=2*6371*np.arcsin(np.clip(cKDTree(xyz(-80+(a+.5)/12,-180+(b+.5)/12)).query(xyz(la,lo),workers=4)[0]/2,0,1))
xy=np.load("bench/gebco.npy",mmap_mode="r"); pp=np.asarray(xy[::5,:2],"f8"); dp=2*6371*np.arcsin(np.clip(cKDTree(xyz(pp[:,1],pp[:,0]),balanced_tree=False).query(xyz(la,lo),workers=4)[0]/2,0,1))
Z=np.load("data/new26_cells.npz"); db=2*6371*np.arcsin(np.clip(cKDTree(xyz(Z["la"].astype("f8"),Z["lo"].astype("f8"))).query(xyz(la,lo),workers=4)[0]/2,0,1))
R=np.floor((la+80)/3).astype(int); B=R*1000+np.floor((lo+180)/(3/np.cos(np.radians((R+.5)*3-80)))).astype(int)
print("files before 11 Oct 2024 dropped",drop,"track km",2*len(la)); S=(la<20)&(la>-75)
for x in(10,25,50,100):
    w=d>x+5; print(f"> {x} km: {2*w.sum()} km, {len(np.unique(B[w]))} blocks, {len(np.unique(C[w]))} cruises | south of 20 N: {2*(w&S).sum()} km, {len(np.unique(B[w&S]))} blocks | also > 25 km from public points and blind cells: {2*(w&(dp>25)&(db>25)).sum()} km, {len(np.unique(B[w&(dp>25)&(db>25)]))} blocks")
w=d>30; size=[]
for i,c in enumerate(names):
    m=w&(C==i)
    if m.any():
        f=np.unique(F[m]); mb=sum(float(re.findall(r"[\d.]+",O[j][7])[0])*(1000 if "G" in O[j][7] else .001 if "k" in O[j][7] else 1) for j in f if re.findall(r"[\d.]+",O[j][7])); print(c,2*m.sum(),"km",len(np.unique(B[m])),"blocks | files",len(f),round(mb/1000,1),"GB | lat",la[m].min().round(),la[m].max().round(),"lon",lo[m].min().round(),lo[m].max().round())
np.savez("data/pang_track.npz",la=la,lo=lo,C=C,F=F,d=d,B=B,names=names)
