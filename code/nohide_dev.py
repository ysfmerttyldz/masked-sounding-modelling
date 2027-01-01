exec(open("targets_control.py").read().split("N={")[0])
L=lambda v:[np.load(f"data/dev4_{x}.npz") for x in v]
A=L(("simple5k_0","simple5k_1")); B=L(("gsees5k_0","gsees5k_1")); i=A[0]["i"]; assert all((x["i"]==i).all() for x in A+B); s,d=S[i],D[i]; us,g=np.unique(s,return_inverse=True); K=[np.where((d>=a)&(d<b))[0] for a,b in((0,15),(15,25),(25,50),(50,1e5))]
r4=lambda e,w:np.array([np.sqrt((e[k]*w[k]).sum()/w[k].sum()) for k in K]); geo=lambda e,w:np.exp(np.log(r4(e,w)).mean()); o=np.ones(len(i)); a,b=[[x["e"] for x in y] for y in(A,B)]
for n,q in(("plain",a),("no hiding",b)): print(n,[r4(e,o).round(0).tolist()+[round(float(geo(e,o)),1)] for e in q])
r=np.random.default_rng(0); x=[]
for _ in range(2000): w=np.bincount(r.integers(0,len(us),len(us)),minlength=len(us))[g].astype(float); p,q=r.integers(0,2,2),r.integers(0,2,2); x.append(np.mean([geo(b[t],w) for t in q])-np.mean([geo(a[t],w) for t in p]))
print("no hiding minus plain",round(float(np.mean([geo(e,o) for e in b])-np.mean([geo(e,o) for e in a])),1),np.quantile(x,(.025,.975)).round(1))
