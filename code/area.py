# share of the ocean by distance to the nearest training cell (5 arc-min grid), depth sign from published mean; half B by range; shift share; scale by block size on both tests
import numpy as np; from scipy.spatial import cKDTree
s=np.load("data/g5.npz")["ship"]; g=np.load("data/mean_pub.npz")["g"]; L=-80+(np.arange(1920)+.5)/12; O=-180+(np.arange(4320)+.5)/12; V=lambda la,lo:np.c_[np.cos(np.radians(la))*np.cos(np.radians(lo)),np.cos(np.radians(la))*np.sin(np.radians(lo)),np.sin(np.radians(la))]
I,J=np.where(s<0); t=cKDTree(V(L[I],O[J])); i,j=np.where((g<0)&~(s>0)); q=np.random.default_rng(0).choice(len(i),1500000,replace=False); i,j=i[q],j[q]; D=6371*2*np.arcsin(t.query(V(L[i],O[j]),workers=6)[0]/2); w=np.cos(np.radians(L[i])); la=L[i]; print("ocean cells",len(q))
for n,z in(("all below 75",abs(la)<75),("75S-20N",(la>-75)&(la<20))): print(n,{a:round(100*w[z&(D>=a)].sum()/w[z].sum(),1) for a in(5,10,25,50,100)},"share of ocean below 75:",round(100*w[z].sum()/w[abs(la)<75].sum()))
blk=lambda la,lo,r=3:np.floor((la+80)/r).astype(int)*1000+np.floor((lo+180)/(r/np.cos(np.radians((np.floor((la+80)/r)+.5)*r-80)))).astype(int)
def rep(n,A,B,b):
    ub,i=np.unique(b,return_inverse=True); I=np.random.default_rng(0).integers(0,len(ub),(2000,len(ub))); a,c=np.bincount(i,A**2),np.bincount(i,B**2); h=100*(1-np.sqrt(c[I].sum(1)/a[I].sum(1))); print(n,len(A),round(np.sqrt((A**2).mean()),1),round(np.sqrt((B**2).mean()),1),round(100*(1-np.sqrt(c.sum()/a.sum())),1),np.quantile(h,(.025,.975)).round(1),flush=True)
def scale(n,A,B,la,lo):
    o=[]; tot=(A**2).sum()-(B**2).sum()
    for r in(.6,1.2,3,6,12):
        c=blk(la,lo,r); u,i=np.unique(c,return_inverse=True); m=np.bincount(i); f=lambda e:np.bincount(i,e)**2/m; x,yy=f(A).sum(),f(B).sum(); o.append((r,round(np.sqrt(x/len(A))),round(np.sqrt(yy/len(A))),round(100*(x-yy)/tot)))
    print(n,"cell size, RMS of cell mean before, after, share of the gain in squared error %",o)
xy=np.load("bench/gebco.npy",mmap_mode="r"); d=np.load("bench/dist.npy"); la,lo,y=(np.asarray(xy[:,i]).astype("f8") for i in(1,0,2)); M=np.load("data/mean_pub.npz")["p"]; T=np.load("data/full_low.npy"); A=M-y; B=A-T[1]+T[0]; b=blk(la,lo); h=~np.isin(b,np.load("data/halfA.npy"))&(abs(la)<75)&np.isfinite(A)&np.isfinite(B)
for a,c in((0,4),(4,10),(10,25),(25,50),(50,400),(0,400)): z=h&(d>=a)&(d<c); rep(f"half B {a}-{c}",A[z],B[z],b[z])
z=h&(d>=25)&(d<400); scale("half B 25-400",A[z],B[z],la[z],lo[z])
Z=np.load("data/new26_cells.npz"); K=np.load("data/new26_blind.npy"); la,lo,d=(Z[q][K].astype("f8") for q in("la","lo","d")); y=np.load("data/blind_y.npz")["y"]; P=np.load("data/blind_pub.npz"); T=np.load("data/blind_low.npy"); z=(y<0)&np.isfinite(P["U"])&(d>=25); A=(P["M"]-y)[z]; B=A+(T[0]-T[1])[z]; scale("blind 25-400",A,B,la[z],lo[z])
