import numpy as np, json, glob, netCDF4 as nc
from scipy.spatial import cKDTree
F=[f for p in sorted(glob.glob("ncei_list/all_*.json")) for f in json.load(open(p,encoding="utf8"))["features"]]; print("surveys",len(F),"different",len({f["attributes"]["OBJECTID"] for f in F}))
def xyz(la,lo): la,lo=np.radians(la),np.radians(lo); return np.stack([np.cos(la)*np.cos(lo),np.cos(la)*np.sin(lo),np.sin(la)],1).astype("f4")
P=[]; I=[]
for n,f in enumerate(F):
    for a in (f.get("geometry") or {}).get("paths",[]):
        a=np.array(a,float)[:,:2]
        if len(a)<2: continue
        s=2*6371*np.arcsin(np.clip(np.linalg.norm(np.diff(xyz(a[:,1],a[:,0]),axis=0),axis=1)/2,0,1)); g=np.where((s<300)&(abs(np.diff(a[:,0]))<90))[0]
        if not len(g): continue
        m=np.maximum(1,np.round(s[g]/4)).astype(int); k=np.repeat(g,m); t=((np.arange(m.sum())-np.repeat(np.cumsum(m)-m,m))+.5)/np.repeat(m,m); P.append((a[k]*(1-t)[:,None]+a[k+1]*t[:,None]).astype("f4")); I.append(np.full(len(k),n,"i4"))
P=np.concatenate(P); I=np.concatenate(I); lo=(P[:,0]+180)%360-180; la=P[:,1]; k=abs(la)<79; lo,la,I=lo[k],la[k],I[k]; print("track points",len(la),flush=True)
v=nc.Dataset("data/topo_ship.nc")["z"]; M=np.zeros((9600,21600),bool)
for i in range(0,9600,800): M[i:i+800]=np.ma.filled(v[i:i+800],np.nan)<0
r=np.floor((la+80)*60).astype(int); c=np.floor((lo+180)*60).astype(int)%21600; near=np.zeros(len(la),bool)
for a in range(-2,3):
    for b in range(-2,3): near|=M[np.clip(r+a,0,9599),(c+b)%21600]
n=np.bincount(I,minlength=len(F)); f=np.bincount(I,near,len(F))/np.maximum(n,1); L=n>=12; print("surveys with 50 km of track",L.sum(),"share with training soundings at least 90 / 50%:",(f[L]>=.9).mean().round(3),(f[L]>=.5).mean().round(3),"at most 5%:",(f[L]<=.05).sum())
Z=np.load("data/new26_cells.npz"); K=np.load("data/new26_blind.npy"); bla,blo,bd=(Z[x][K].astype("f8") for x in("la","lo","d")); T=np.load("data/blind_low.npy"); Q=np.load("data/blind_pub.npz")["M"]; y=np.load("data/blind_y.npz")["y"]; ok=(bd>=25)&np.isfinite(Q)&np.isfinite(y); e0=(Q-y)[ok]; e1=(Q-T[1]+T[0]-y)[ok]; la_,lo_=bla[ok],blo[ok]
u=np.where(f[I]>=.5)[0]; R_=2*np.sin(5/6371/2); tr=cKDTree(xyz(la[u],lo[u]),balanced_tree=False,compact_nodes=False); on=np.isfinite(tr.query(xyz(la_,lo_),distance_upper_bound=R_,workers=3)[0]); o=np.where(f[I]<.5)[0]; on2=np.isfinite(cKDTree(xyz(la[o],lo[o])).query(xyz(la_,lo_),distance_upper_bound=R_,workers=3)[0])
print("blind cells beyond 25 km",len(la_),"| on a survey used in training",on.sum(),round(100*on.mean(),2),"% | on another listed survey",on2.sum(),round(100*on2.mean(),2),"%")
a=np.floor((la_+80)/3).astype(int); b=a*1000+np.floor((lo_+180)/(3/np.cos(np.radians((a+.5)*3-80)))).astype(int)
def imp(k):
    ub,i=np.unique(b[k],return_inverse=True); s0=np.bincount(i,e0[k]**2); s1=np.bincount(i,e1[k]**2); J=np.random.default_rng(0).integers(0,len(ub),(4000,len(ub))); h=100*(1-np.sqrt(s1[J].sum(1)/s0[J].sum(1))); return f"{np.sqrt((e0[k]**2).mean()):.1f} -> {np.sqrt((e1[k]**2).mean()):.1f} m, {100*(1-np.sqrt(s1.sum()/s0.sum())):.1f}% [{np.quantile(h,.025):.1f}, {np.quantile(h,.975):.1f}], {len(ub)} blocks"
print("all:",imp(np.ones(len(b),bool))); print("without cells on a used survey:",imp(~on)); print("without cells on any listed survey:",imp(~on&~on2))
