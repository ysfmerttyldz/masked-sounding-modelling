import numpy as np, glob
R=[np.load(f"data/real_new_{p}.npz") for p in range(10)]; s,y,te,dist,D,C=[np.concatenate([r[k] for r in R]) for k in("s","y","te","dist","D","C")]; w=te&(dist>=10); s=s.astype(int); e=lambda P,i:((P-y[i])**2*w[i]).sum(1)/w[i].sum(1); c=np.load("data/conf4n.npz"); k=c["i"]; E={"spline":e(C[k,0],k),"kriging":e(C[k,1],k)}
for n,t in(("F4","F4_"),("G1","G_")):
    a=np.full(len(s),np.nan)
    for f in glob.glob("data/conf3_?.npz"):
        z=np.load(f)
        for x in z.files:
            if x[:2]=="b_": a[z[x]]=e(z[t+x[2:]],z[x])
    assert np.isfinite(a[k]).all(); E[n]=a[k]
E["MSN"]=e(c["p"],k); d=D[k]; u,si=np.unique(s[k],return_inverse=True); n=len(u); I=np.random.default_rng(0).integers(0,n,(4000,n)); J=np.arange(n)[None]; cn=np.bincount(si); B=((0,15),(15,25),(25,50),(50,1e5)); q=lambda v,J:np.sqrt(np.bincount(si,v,n)[J].sum(1)/cn[J].sum(1))
print(n,"new sites, RMSE (m) of the regional depth: <15, 15-25, 25-50, >50 km, all")
for m,v in E.items(): print(f"{m:8}"+"".join(f"{np.sqrt(v[(d>=a)&(d<b)].mean()):6.0f}" for a,b in B)+f"{np.sqrt(v.mean()):6.0f}")
for b in("F4","G1","spline","kriging"): h=100*(1-q(E["MSN"],I)/q(E[b],I)); print(f"MSN without SWOT vs {b}: {100*(1-q(E['MSN'],J)/q(E[b],J))[0]:.1f}% lower [{np.quantile(h,.025):.1f}, {np.quantile(h,.975):.1f}]")
un=c["u"].mean(1); r_=np.sqrt(E["MSN"]); o=np.argsort(un); print("predicted uncertainty against actual error, five groups:",[(round(float(un[g].mean())),round(float(np.sqrt((r_[g]**2).mean())))) for g in np.array_split(o,5)])
