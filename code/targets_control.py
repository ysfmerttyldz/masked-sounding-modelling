# target experiment: mean over trainings, intervals over sites and trainings together; run again when more trainings are finished
import numpy as np, glob, re
R=[np.load(f"data/real_dev_{p}.npz") for p in range(10)]; S=np.concatenate([r["s"] for r in R]).astype(int); D=np.concatenate([r["D"] for r in R]); B=((0,15),(15,25),(25,50),(50,1e5))
def runs(v): return [np.load(f) for f in sorted(glob.glob(f"data/dev4_{v}*.npz")) if re.fullmatch(v+r"_?\d?",f.replace("\\","/").split("dev4_")[1][:-4])]
N={"cells 0.1%":"n_c001","cells 0.5%":"n_c005","cells 1.5%":"n_c015","cells 5%":"n_c05","cells 25%":"n_c25","blocks 1.5%":"n_b015","blocks 5%":"n_b05","blocks 10%":"n_b10","blocks 25%":"n_b25","blocks 50%":"n_b50","blocks 75%":"n_b75","control 1.5%":"k_b015","control 5%":"k_b05","centre":"n_center","all":"a_noregional"}
E={k:np.stack([r["e"] for r in runs(v)]) for k,v in N.items()}; i=runs("n_c05")[0]["i"]; s,d=S[i],D[i]; us,g=np.unique(s,return_inverse=True); K=[np.where((d>=a)&(d<b))[0] for a,b in B]
def rng4(e,w): return [np.sqrt((e[k]*w[k]).sum()/w[k].sum()) for k in K]
geo=lambda e,w:np.exp(np.mean(np.log(rng4(e,w)))); one=np.ones(len(i)); print(len(us),"sites")
for k,e in E.items(): G=[geo(x,one) for x in e]; print(f"{k:12} n {len(e)}  ranges",*(f"{x:.0f}" for x in np.mean([rng4(x,one) for x in e],0)),f" mean {np.mean(G):.1f}  each",*(f"{x:.1f}" for x in G))
r=np.random.default_rng(0); W=[np.bincount(r.integers(0,len(us),len(us)),minlength=len(us))[g].astype(float) for _ in range(2000)]
def boot(k): return np.array([np.mean([geo(E[k][t],w) for t in rt.integers(0,len(E[k]),len(E[k]))]) for w in W])
rt=np.random.default_rng(1); Z={k:boot(k) for k in E}
for a,b in(("cells 0.5%","centre"),("cells 1.5%","blocks 1.5%"),("cells 1.5%","control 1.5%"),("blocks 1.5%","control 1.5%"),("cells 5%","blocks 5%"),("cells 5%","control 5%"),("blocks 5%","control 5%"),("cells 25%","blocks 25%"),("cells 0.1%","blocks 1.5%"),("cells 1.5%","blocks 50%"),("all","cells 1.5%"),("all","cells 0.1%")): x=Z[b]-Z[a]; m=np.mean([geo(e,one) for e in E[b]])-np.mean([geo(e,one) for e in E[a]]); print(f"{b} minus {a}: {m:.1f} m [{np.quantile(x,.025):.1f}, {np.quantile(x,.975):.1f}]")
