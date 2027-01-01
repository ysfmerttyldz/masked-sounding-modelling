# local training by region against the same network without it
import numpy as np; exec(open("score_rep.py").read().split("for f in sorted")[0]); r=np.random.default_rng(0)
L=np.load("data/reg_loc0.npz"); B=np.load("data/reg_base0.npz"); assert (L["k"]==B["k"]).all(); k=L["k"]; print("missing",[int(np.isnan(L[q]).sum()) for q in("pub","blind","cruise")])
def rpt(t,b,e0,e1,e2,z):
    z=z&np.isfinite(e0+e1+e2)
    if z.sum()<50: print(t,"few points",z.sum()); return
    u,g=np.unique(b[z],return_inverse=True); I=r.integers(0,len(u),(3000,len(u))); n=np.bincount(g); s=[np.bincount(g,e[z].astype("f8")**2) for e in(e0,e1,e2)]; R=[np.sqrt(x.sum()/n.sum()) for x in s]; q=lambda a,c:np.quantile(100*(1-np.sqrt(c[I].sum(1)/a[I].sum(1))),(.025,.975)).round(1); print(f"{t:24} blocks {len(u):4} mean of five {R[0]:6.1f} plain {R[1]:6.1f} ({100*(1-R[1]/R[0]):5.1f}%) local {R[2]:6.1f} ({100*(1-R[2]/R[0]):5.1f}% {q(s[0],s[2])}) local over plain {100*(1-R[2]/R[1]):5.1f}% {q(s[1],s[2])}")
ok=np.isfinite(U)&(y<0); b=blk(la,lo); f=lambda q:M-T[1]+q["blind"]-y
for t,z in(("blind 25+",d>=25),("blind 25+ S of 20N",(d>=25)&(la<20)),("blind 25+ 20N-75N",(d>=25)&(la>=20)),("blind 10-25",(d>=10)&(d<25))): rpt(t,b,M-y,f(B),f(L),ok&z)
a1,b1,c1=np.asarray(xy[k]).T.astype("f8"); dk=np.load("bench/dist.npy")[k]; pm=np.asarray(PM[k]); T1=np.asarray(PT[1][k]); g=lambda q:pm-T1+q["pub"]-c1; b=blk(b1,a1); h=(np.floor(b1/3)+np.floor((a1+180)/3))%2
K8=np.load("data/score_simple0.npz")["k"]; half=np.zeros(int(k.max())+1,bool); half[K8]=True; half=half[k]; print("half B points",half.sum())
for t,z in(("half B 25+",half&(dk>=25)),("half B 25+ S of 20N",half&(dk>=25)&(b1<20)),("half B 25+ 20N-75N",half&(dk>=25)&(b1>=20)&(b1<75)),("half A 25+ below 75",~half&(dk>=25)&(b1<75)),("all public 10-25, <75",(dk<25)&(b1<75)),("north of 75, 25+",(dk>=25)&(b1>=75)),("south of 75S, 25+",(dk>=25)&(b1<-75))): rpt(t,b,pm-c1,g(B),g(L),z)
C=np.load("data/pang_cells.npz"); P=np.load("data/pang_pred.npz"); b=blk(C["la"],C["lo"]); h=lambda q:P["M"]-P["Mlow"]+q["cruise"]-C["y"]; z=(C["d"]>=25)&(C["d"]<400)
rpt("new cruises",b,P["M"]-C["y"],h(B),h(L),z); rpt("  without SO308/1",b,P["M"]-C["y"],h(B),h(L),z&(C["c"]!="SO308/1"))
