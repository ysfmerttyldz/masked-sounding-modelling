# round 4: improvement by depth, sediment, density, coast; matching of the north; area weights; plain U-Net by distance and latitude
import numpy as np; from scipy.ndimage import gaussian_filter1d; from scipy.spatial import cKDTree
z5=np.load("data/g5.npz"); s=z5["ship"]; Lg=-80+(np.arange(1920)+.5)/12; cs=np.cos(np.radians(Lg)); dy=6371*np.pi/180/12; F=np.fft.rfftfreq(4320); a=((s<0)*cs[:,None]).astype("f8"); a=gaussian_filter1d(a,60/dy,axis=0,mode="constant",truncate=3); a=np.fft.irfft(np.fft.rfft(a,axis=1)*np.exp(-2*(np.pi*F[None]*(60/dy/cs)[:,None])**2),4320,axis=1); DEN=np.maximum(a/cs[:,None],0)
blk=lambda la,lo:np.floor((la+80)/3).astype(int)*1000+np.floor((lo+180)/(3/np.cos(np.radians((np.floor((la+80)/3)+.5)*3-80)))).astype(int)
def feat(la,lo): i=np.clip(np.floor((la+80)*12).astype(int),0,1919); j=np.floor((lo+180)*12).astype(int)%4320; return {k:g[i,j].astype("f8") for k,g in(("sed",z5["sed"]),("coast",z5["coast"]),("den",DEN))}
def rep(t,A,B,b,w=None):
    w=np.ones(len(A)) if w is None else w; u,i=np.unique(b,return_inverse=True); I=np.random.default_rng(0).integers(0,len(u),(2000,len(u))); a,c=np.bincount(i,w*A**2),np.bincount(i,w*B**2); h=100*(1-np.sqrt(c[I].sum(1)/a[I].sum(1))); q=np.quantile(h,(.025,.975)); print(f"  {t:30} n {len(A):7} blocks {len(u):4}  {np.sqrt(a.sum()/w.sum()):6.1f} -> {np.sqrt(c.sum()/w.sum()):6.1f}  {100*(1-np.sqrt(c.sum()/a.sum())):5.1f} [{q[0]:.1f}, {q[1]:.1f}]  median abs {np.median(abs(A)):.0f} -> {np.median(abs(B)):.0f}  blocks better {100*(c<a).mean():.0f}%",flush=True)
xy=np.load("bench/gebco.npy",mmap_mode="r"); d=np.load("bench/dist.npy"); k=np.where((d>=25)&(d<400))[0]; lo,la,y=(np.asarray(xy[k][:,i]).astype("f8") for i in range(3)); q=abs(la)<75; k,la,lo,y=k[q],la[q],lo[q],y[q]; M=np.load("data/mean_pub.npz")["p"][k]; T=np.load("data/full_low.npy")[:,k]; P=dict(la=la,lo=lo,d=d[k],m=M,A=M-y,B=M-T[1]+T[0]-y,k=k,**feat(la,lo)); P={a:v[np.isfinite(P["A"])&np.isfinite(P["B"])] for a,v in P.items()}; P["half"]=~np.isin(blk(P["la"],P["lo"]),np.load("data/halfA.npy"))
Z=np.load("data/new26_cells.npz"); K=np.load("data/new26_blind.npy"); la,lo,dd=(Z[q][K].astype("f8") for q in("la","lo","d")); y=np.load("data/blind_y.npz")["y"]; Q=np.load("data/blind_pub.npz"); T=np.load("data/blind_low.npy"); o=(y<0)&np.isfinite(Q["U"])&(dd>=25); S=dict(la=la,lo=lo,d=dd,m=Q["M"],A=Q["M"]-y,B=Q["M"]-T[1]+T[0]-y,k=np.arange(len(y)),**feat(la,lo)); S={a:v[o] for a,v in S.items()}; S["half"]=np.ones(len(S["la"]),bool)
den=np.quantile(P["den"],(1/3,2/3)); print("density thirds",den)
for n,D in(("public both halves",P),("blind",S)):
    print(n); b=blk(D["la"],D["lo"]); rep("all",D["A"],D["B"],b)
    for v,E in(("m",(0,2000,4000,5000,12000)),("sed",(-1,200,1000,1e9)),("coast",(-1,200,1000,1e9)),("den",(-1,*den,9))):
        x=-D["m"] if v=="m" else D[v]
        for a_,c_ in zip(E,E[1:]):
            z=(x>=a_)&(x<c_)
            if z.sum()>50: rep(f"{v} {a_:.4g}-{c_:.4g}",D["A"][z],D["B"][z],b[z])
        if (~np.isfinite(x)).sum(): print("   missing",v,(~np.isfinite(x)).sum())
    X=np.c_[-D["m"]/1000,np.log10(np.maximum(np.nan_to_num(D["sed"]),20)),np.log10(np.maximum(D["coast"],10)),np.log10(D["den"]+1e-3),np.log(D["d"])]; X/=X.std(0); N=np.where(D["la"]>20)[0]; U=np.where(D["la"]<=20)[0]; t=cKDTree(X[U]).query(X[N],8); ok=t[0].max(1)<.75; mm=U[t[1][ok]].ravel(); nn=N[ok]; print("  north of 20N",len(N),"with southern matches",ok.sum()); rep("north, matched",D["A"][nn],D["B"][nn],b[nn]); rep("southern matches",D["A"][mm],D["B"][mm],b[mm]); w=np.cos(np.radians(D["la"])); h=D["half"]; rep("area weighted (half B/blind)",D["A"][h],D["B"][h],b[h],w[h]); rep("unweighted",D["A"][h],D["B"][h],b[h])
print("PLAIN U-NET"); L2=np.load("data/full_low.npy")[1]; Mp=np.load("data/mean_pub.npz")["p"]
for s_ in(0,1):
    q=np.load(f"data/score_simple{s_}.npz"); k=q["k"]; lo,la,y=np.asarray(xy[k]).astype("f8").T[:3]; A=Mp[k]-y; B=A-L2[k]+q["public"]; b=blk(la,lo); print("half B seed",s_)
    for a_,c_ in((25,50),(50,400),(100,400)): z=(d[k]>=a_)&(d[k]<c_); rep(f"{a_}-{c_} km",A[z],B[z],b[z])
    for a_,c_ in((-75,20),(20,75)): z=(la>a_)&(la<=c_); rep(f"lat {a_}..{c_}",A[z],B[z],b[z])
    la,lo=(Z[x][K].astype("f8") for x in("la","lo")); b=blk(la,lo); y=np.load("data/blind_y.npz")["y"]; A=Q["M"]-y; B=A-np.load("data/blind_low.npy")[1]+q["blind"]; g=(y<0)&np.isfinite(Q["U"])&np.isfinite(B); print("blind seed",s_)
    for a_,c_ in((25,50),(50,400)): z=g&(dd>=a_)&(dd<c_); rep(f"{a_}-{c_} km",A[z],B[z],b[z])
    for a_,c_ in((-75,20),(20,75)): z=g&(dd>=25)&(la>a_)&(la<=c_); rep(f"lat {a_}..{c_}",A[z],B[z],b[z])
