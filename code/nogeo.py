exec(open("targets_control.py").read().split("N={")[0])
def L(v): return [np.load(f"data/dev4_{x}.npz") for x in v]
A=L(("a_full","a_full1")); B=L(("a_nogeology0","a_nogeology1")); i=A[0]["i"]; s,d=S[i],D[i]; us,g=np.unique(s,return_inverse=True); K=[np.where((d>=a)&(d<b))[0] for a,b in globals()["B"]] if False else [np.where((d>=a)&(d<b))[0] for a,b in((0,15),(15,25),(25,50),(50,1e5))]
r4=lambda e,w:np.array([np.sqrt((e[k]*w[k]).sum()/w[k].sum()) for k in K]); geo=lambda e,w:np.exp(np.log(r4(e,w)).mean()); o=np.ones(len(i)); a,b=[[x["e"] for x in y] for y in(A,B)]
for n,q in(("full",a),("no geology",b)): print(n,[r4(e,o).round(0).tolist()+[round(geo(e,o),1)] for e in q],"mean",round(np.mean([geo(e,o) for e in q]),1))
r=np.random.default_rng(0); x=[]; y=[]
for _ in range(2000): w=np.bincount(r.integers(0,len(us),len(us)),minlength=len(us))[g].astype(float); p,q=r.integers(0,2,2),r.integers(0,2,2); x.append(np.mean([geo(b[t],w) for t in q])-np.mean([geo(a[t],w) for t in p])); y.append(np.mean([r4(b[t],w) for t in q],0)-np.mean([r4(a[t],w) for t in p],0))
print("no geology minus full",round(np.mean([geo(e,o) for e in b])-np.mean([geo(e,o) for e in a]),1),np.quantile(x,(.025,.975)).round(1),"by range",np.quantile(y,(.025,.975),axis=0).round(0).tolist())
