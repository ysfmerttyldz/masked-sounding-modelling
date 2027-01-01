import re
s=open("score_rep.py").read(); head=s.split("for f in sorted")[0]; exec(head)
ok=np.isfinite(M)&np.isfinite(U)&(y<0)&(d>=25)
def e(n):
    s=np.load(f"data/score_{n}.npz"); k=s["k"]; a,b,c=xy[k].T.astype("f8"); return M-T[1]+s["blind"]-y, PM[k]-PT[1][k]+s["public"]-c, k
fr=(M-T[1]+T[0]-y,)
for n in("simple0","simple1","gsimple0","gsimple1"):
    B,P,k=e(n); c=xy[k,2].astype("f8"); rep("blind "+n,blk(la,lo),M-y,B,fr[0],ok); rep("half B "+n,blk(xy[k,1].astype("f8"),xy[k,0].astype("f8")),PM[k]-c,P,PM[k]-PT[1][k]+PT[0][k]-c,np.ones(len(k),bool))
    for t,x,q in(("blind",B[ok],d[ok]),("half B",P,dd[k])): print("   ",t,[(a,round(float(np.sqrt(np.nanmean(x[(q>=a)&(q<b)]**2))),1)) for a,b in((25,50),(50,1e5))])
r=np.random.default_rng(0)
for t,g,z in(("blind",0,ok),("half B",1,None)):
    E=[e(n) for n in("simple0","simple1","gsimple0","gsimple1")]; k=E[0][2]; assert all((x[2]==k).all() for x in E)
    b=blk(la,lo)[z] if g==0 else blk(xy[k,1].astype("f8"),xy[k,0].astype("f8")); X=[x[g][z] if g==0 else x[g] for x in E]; f=np.isfinite(sum(X)); ub,bi=np.unique(b[f],return_inverse=True); S=np.array([np.bincount(bi,x[f]**2) for x in X]); N=np.bincount(bi); v=[]
    pt=np.sqrt(S.sum(1)/N.sum())
    for _ in range(2000): I=r.integers(0,len(ub),len(ub)); q=np.sqrt(S[:,I].sum(1)/N[I].sum()); v.append(q[2+r.integers(0,2,2)].mean()-q[r.integers(0,2,2)].mean())
    print(t,"random points without circles minus with circles",round(pt[2:].mean()-pt[:2].mean(),1),np.quantile(v,(.025,.975)).round(1))
