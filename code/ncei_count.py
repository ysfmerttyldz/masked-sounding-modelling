import numpy as np, json, glob, netCDF4 as nc
from scipy.spatial import cKDTree
F=[f for p in sorted(glob.glob("ncei_list/g_*.json")) for f in json.load(open(p,encoding="utf8"))["features"]]; print("surveys",len(F))
def xyz(la,lo): la,lo=np.radians(la),np.radians(lo); return np.stack([np.cos(la)*np.cos(lo),np.cos(la)*np.sin(lo),np.sin(la)],1)
P=[]; I=[]
for n,f in enumerate(F):
    for a in (f.get("geometry") or {}).get("paths",[]):
        a=np.array(a,float)[:,:2]
        if len(a)<2: continue
        s=2*6371*np.arcsin(np.clip(np.linalg.norm(np.diff(xyz(a[:,1],a[:,0]),axis=0),axis=1)/2,0,1)); g=(s<300)&(abs(np.diff(a[:,0]))<90)   # long jumps are gaps in the record
        for k in np.where(g)[0]: m=max(1,int(round(s[k]/2))); t=(np.arange(m)+.5)[:,None]/m; P.append(a[k]*(1-t)+a[k+1]*t); I.append(np.full(m,n))
P=np.concatenate(P); I=np.concatenate(I); lo=(P[:,0]+180)%360-180; la=P[:,1]; q=np.load("data/g5.npz"); land=q["land"] if "land" in q.files else None
k=abs(la)<75; lo,la,I=lo[k],la[k],I[k]; print("track points",len(la))
v=nc.Dataset("data/topo_ship.nc")["z"]; M=np.zeros((9600,21600),bool)
for i in range(0,9600,800): M[i:i+800]=np.ma.filled(v[i:i+800],np.nan)<0
r=np.floor((la+80)*60).astype(int); c=np.floor((lo+180)*60).astype(int)%21600; near=np.zeros(len(la),bool)
for a in range(-2,3):
    for b in range(-2,3): near|=M[np.clip(r+a,0,9599),(c+b)%21600]
sh=np.nan_to_num(q["ship"],nan=9e4)<0; a,b=np.where(sh); T=cKDTree(xyz(-80+(a+.5)/12,-180+(b+.5)/12)); d=np.full(len(la),0.); z=~near; d[z]=2*6371*np.arcsin(np.clip(T.query(xyz(la[z],lo[z]),workers=3)[0]/2,0,1))
n=np.bincount(I,minlength=len(F)); f=np.bincount(I,near,len(F))/np.maximum(n,1); L=n>=25; print("surveys with at least 50 km of track below 75 deg:",L.sum()); print("share of the track with a training sounding, percentiles 5 25 50 75 95:",np.percentile(f[L],[5,25,50,75,95]).round(3))
R=np.floor((la+80)/3).astype(int); B=R*1000+np.floor((lo+180)/(3/np.cos(np.radians((R+.5)*3-80)))).astype(int)
for t in(.01,.05,.1):
    U=L&(f<=t); w=U[I]; print(f"at most {t:.0%}: surveys {U.sum()}, track {2*w.sum()} km",*(f"| beyond {x} km (5' cells): {2*(w&(d>x+5)).sum()} km, {len(np.unique(B[w&(d>x+5)]))} blocks, {len(np.unique(I[w&(d>x+5)]))} surveys" for x in(10,25,50)))
w=d>30; print("all surveys, track beyond 25 km:",2*w.sum(),"km,",len(np.unique(B[w])),"blocks"); U=L&(f<=.05); o=[i for i in np.argsort(-np.bincount(I,(d>30)*1.,len(F))) if U[i]][:12]
for i in o: x=F[i]["attributes"]; print(x["NGDC_ID"],x["PLATFORM"],x["SURVEY_YEAR"],x["SOURCE"],round(f[i],3),2*int((d[I==i]>30).sum()),"km far")
