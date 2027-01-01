import numpy as np
xy=np.load("bench/gebco.npy"); d=np.load("bench/dist.npy"); M=np.load("data/mean_pub.npz")["p"]; T=np.load("data/full_low.npy"); half=np.load("data/halfA.npy"); U=np.load("bench/at_UON_DNN.npz")["UON_DNN"]; lo,la,y=xy.T.astype("f8"); a=np.floor((la+80)/3).astype(int); b=a*1000+np.floor((lo+180)/(3/np.cos(np.radians((a+.5)*3-80)))).astype(int); B=~np.isin(b,half)&(abs(la)<75); e0=M-y; e1=M-T[1]+T[0]-y; fin=np.isfinite(e0)&np.isfinite(e1)
def rep(z,A,C,t):
    ub,bi=np.unique(b[z],return_inverse=True); I=np.random.default_rng(0).integers(0,len(ub),(2000,len(ub))); s0,s1=np.bincount(bi,A[z]**2),np.bincount(bi,C[z]**2); h=100*(1-np.sqrt(s1[I].sum(1)/s0[I].sum(1))); print(f"{t:46} n {z.sum():7} blocks {len(ub):4} {np.sqrt(s0.sum()/z.sum()):6.1f} -> {np.sqrt(s1.sum()/z.sum()):6.1f}  {100*(1-np.sqrt(s1.sum()/s0.sum())):5.1f}% [{np.quantile(h,.025):.1f}, {np.quantile(h,.975):.1f}]  bias {A[z].mean():.0f} -> {C[z].mean():.0f}")
used=np.zeros(len(y),bool); P={}
for v in("","2"): p=np.concatenate([np.load(f"data/bpred{v}_{x}.npy") for x in range(4)]); P[v]=p; k=p[:,1].astype(int); r=(d[k]>=25) if v=="" else (d[k]<25)&(d[k]>=10); used[k[r]]=True
f=B&fin
rep(f&used&(d>=25),e0,e1,"half B 25-400, used points"); rep(f&(d>=25),e0,e1,"half B 25-400, all points"); rep(f&~used&(d>=25),e0,e1,"half B 25-400, points left out"); rep(f&~used&(d>=25)&np.isfinite(U),e0,e1,"  of these, UON has a value")
rep(f&(d>=10)&(d<25),e0,e1,"half B 10-25, all points"); rep(f&used&(d>=10)&(d<25),e0,e1,"half B 10-25, used sample")
for x,c in((25,50),(50,400),(100,400)): rep(f&(d>=x)&(d<c),e0,e1,f"half B {x}-{c}, all points")
z=f&(d>=100); print("100-400 km, error without the mean bias:",e0[z].std().round(),e1[z].std().round())
p=P[""]; k=p[:,1].astype(int); k,ii=np.unique(k,return_index=True); p=p[ii]; J=np.full(len(y),np.nan); N={7:"inputs only",8:"regression kriging",9:"  with shore",10:"  with varying slope"}
for q,n in N.items():
    C=np.full(len(y),np.nan); C[k]=M[k]-T[1][k]+p[:,q]-y[k]
    for x,c in((25,400),(25,50),(50,400),(100,400)): z=f&used&(d>=x)&(d<c)&np.isfinite(C); rep(z,e0,C,f"mean + {n} {x}-{c}"); 
    z=f&used&(d>=25)&np.isfinite(C); rep(z,C,e1,f"   ours against {n} 25-400"); z&=d>=100; rep(z,C,e1,f"   ours against {n} 100-400")
