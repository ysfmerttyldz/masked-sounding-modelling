import numpy as np, glob, sys
R=[np.load(f"data/real_dev_{p}.npz") for p in range(10)]; s,y,te,dist,D,C=[np.concatenate([r[k] for r in R]) for k in("s","y","te","dist","D","C")]; w=te&(dist>=10); s=s.astype(int); e=lambda P,i:((P-y[i])**2*w[i]).sum(1)/w[i].sum(1)
N=sorted(glob.glob("data/dev4_*.npz")); k=np.load(N[0])["i"]; E={m:e(C[k,j],k) for j,m in enumerate(["spline","kriging","in","F0","F1","F2"]) if m in("spline","kriging","F2")}
for n in("F4","G1"):
    # the order of the examples in dev3 is part 0..9, as here
    a=np.full(len(s),np.nan)
    for f in glob.glob("data/dev3_?.npz"):
        z=np.load(f)
        for x in z.files:
            if x.startswith(n+"_"): i=z["i_"+x[3:]]; a[i]=e(z[x],i)
    assert np.isfinite(a[k]).all(); E[n]=a[k]
for f in N: z=np.load(f); assert (z["i"]==k).all(); E[f[10:-4]]=z["e"]
B=((0,15),(15,25),(25,50),(50,1e5)); d=D[k]; u,si=np.unique(s[k],return_inverse=True); n=len(u); I=np.random.default_rng(0).integers(0,n,(4000,n)); J=np.arange(n)[None]
g=lambda x,J:np.exp(np.mean([.5*np.log(np.bincount(si[z],x[z],n)[J].sum(1)/np.bincount(si[z],minlength=n)[J].sum(1)) for z in[(d>=a)&(d<b) for a,b in B]],0)); G={m:(g(v,J)[0],g(v,I)) for m,v in E.items()}
print(n,"sites; RMSE (m) of the regional depth by distance of the centre <15, 15-25, 25-50, >50 km")
for m,v in E.items(): h=100*(1-G[m][1]/G["G1"][1]); print(f"{m:12}"+"".join(f"{np.sqrt(v[(d>=a)&(d<b)].mean()):6.0f}" for a,b in B)+f"  geo {G[m][0]:6.1f}   vs G1 {100*(1-G[m][0]/G['G1'][0]):5.1f}% lower [{np.quantile(h,.025):.1f}, {np.quantile(h,.975):.1f}]")
