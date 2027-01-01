# further scores from the saved predictions; bands of latitude after both tests were opened
import numpy as np
def rep(la,lo,e0,e1,name,steps=(3,)):
    for st in steps:
        a=np.floor((la+80)/st).astype(int); b=a*1000+np.floor((lo+180)/(st/np.cos(np.radians(np.clip((a+.5)*st-80,-85,85))))).astype(int); u,i=np.unique(b,return_inverse=True); s0=np.bincount(i,e0**2); s1=np.bincount(i,e1**2); J=np.random.default_rng(0).integers(0,len(u),(2000,len(u))); h=100*(1-np.sqrt(s1[J].sum(1)/s0[J].sum(1))); m=np.argmax(s1-s0)
        print(f"{name:34} block {st:2} n {len(la):7} blocks {len(u):4}  {np.sqrt((e0**2).mean()):6.1f} -> {np.sqrt((e1**2).mean()):6.1f} m  {100*(1-np.sqrt(s1.sum()/s0.sum())):6.1f}% [{np.quantile(h,.025):6.1f}, {np.quantile(h,.975):5.1f}]  median |e| {np.median(abs(e0)):.1f} -> {np.median(abs(e1)):.1f}   share of the added squared error from the worst block {(s1-s0)[m]/max(1,np.maximum(s1-s0,0).sum()):.2f}")
Z=np.load("data/new26_cells.npz"); K=np.load("data/new26_blind.npy"); la,lo,d=(Z[k][K].astype("f8") for k in("la","lo","d")); T=np.load("data/blind_low.npy"); M=np.load("data/blind_pub.npz")["M"]; y=np.load("data/blind_y.npz")["y"]; k=(d>=25)&np.isfinite(M)&np.isfinite(y); la,lo,d=la[k],lo[k],d[k]; e0=(M-y)[k]; e1=(M-T[1]+T[0]-y)[k]
rep(la,lo,e0,e1,"BLIND all",(3,10,20,30))
for a,b in((-75,-60),(-60,-40),(-40,-20),(-20,0),(0,20),(20,40),(40,60),(60,75),(0,60),(-75,60)): q=(la>=a)&(la<b); q.sum()>20 and rep(la[q],lo[q],e0[q],e1[q],f"BLIND lat {a}..{b}")
xy=np.load("bench/gebco.npy"); d=np.load("bench/dist.npy"); lo,la,y=xy.T; M=np.load("data/mean_pub.npz")["p"]; T=np.load("data/full_low.npy"); k=np.isfinite(M)&np.isfinite(T).all(0)&(abs(la)<75)&(d>=25); la,lo=la[k],lo[k]; e0=(M[k]-y[k]).astype("f8"); e1=e0-T[1][k]+T[0][k]
rep(la,lo,e0,e1,"PUBLIC all",(3,))
for a,b in((-75,-60),(-60,-40),(-40,-20),(-20,0),(0,20),(20,40),(40,60),(60,75),(-75,60)): q=(la>=a)&(la<b); q.sum()>20 and rep(la[q],lo[q],e0[q],e1[q],f"PUBLIC lat {a}..{b}")
q=(la>=60); 
for n in np.unique(np.floor(lo[q]/30)): z=q&(np.floor(lo/30)==n); print("  public 60-75N lon",int(n*30),"n",z.sum(),"%.0f -> %.0f"%(np.sqrt((e0[z]**2).mean()),np.sqrt((e1[z]**2).mean())))
q=la>=40; rep(la[q],lo[q],e0[q],e1[q],"PUBLIC lat 40..75"); q=la>=20; rep(la[q],lo[q],e0[q],e1[q],"PUBLIC lat 20..75"); q=la<20; rep(la[q],lo[q],e0[q],e1[q],"PUBLIC lat -75..20")
