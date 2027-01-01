# one system for the whole ocean
import numpy as np; from copy import copy; import fuse1 as F; from fuse1 import P,B,C,A,fit,weight,blk
Lr=np.load("data/reg_loc0.npz"); d=np.load("bench/dist.npy"); K=np.where(d>=10)[0]; assert (K==Lr["k"]).all(); T1=np.asarray(np.load("data/full_low.npy",mmap_mode="r")[1][K]); raw=Lr["pub"]-T1; raw=raw.astype("f8")
pos=np.full(len(d),-1); pos[K]=np.arange(len(K)); arc=[]
for s in(0,1): a=np.load(f"data/arc_loc2000_{s}.npz"); v=np.full(len(K),np.nan); q=pos[a["k"]]; w=q>=0; v[q[w]]=a["t"][w]-T1[q[w]]; arc.append(v)
def put(D,c,kp):
    D=copy(D); c=c[kp]; pc=D["pc"].copy(); ok=np.isfinite(c); pc[ok,0]=c[ok]; m=len(D["X"]); n=np.bincount(D["g"],minlength=m); dc=(np.bincount(D["g"],pc[:,0].astype("f8"),m)-np.bincount(D["g"],D["pc"][:,0].astype("f8"),m))/n; X=D["X"].copy(); X[:,7]+=dc/100; X[:,9]-=dc/100; e=D["e"].copy(); e[:,0]+=dc; D["pc"],D["X"],D["e"]=pc,X,e; return D
def pub(s): c=raw.copy(); z=np.isfinite(arc[s]); c[z]=arc[s][z]; return put(P,c,P["keep"])
D0=[pub(0),pub(1)]; BT=np.load("data/blind_low.npy")[1]; CP=np.load("data/pang_pred.npz"); DB=put(B,(Lr["blind"]-BT).astype("f8"),B["keep"]); DC=put(C,(Lr["cruise"]-CP["Mlow"]).astype("f8"),C["keep"])
bb=blk(P["la"],P["lo"]); ub=np.unique(bb[A]); fo=np.random.default_rng(1).permutation(len(ub))%5; fold=np.full(len(bb),-1); fold[A]=fo[np.searchsorted(ub,bb[A])]; tr=A&(P["d"]>=10)
def W(D,test=None,own=D0[0]):
    w=weight(fit(own,tr,4),D["X"],[0,2],4)
    if test:
        for f in range(5): z=A&(fold==f); w[z]=weight(fit(own,tr&(fold!=f),4),D["X"][z],[0,2],4)
    return w
def err(D,w): g=D["g"]; e0=D["pe"].astype("f8"); ours=e0+D["pc"][:,0]; fu=e0+w[g,0]*D["pc"][:,0]+w[g,2]*D["pc"][:,1]; la=D["pla"]; return dict(mean=e0,ours=ours,S1=np.where(la>=75,fu,ours),S2=np.where(la>=20,fu,ours),S3=fu)
Ep=[err(D,W(D,True)) for D in D0]; Eb=err(DB,W(DB)); Ec=err(DC,W(DC)); rg=np.random.default_rng(0)
def rep(t,D,E,z):
    _,b=np.unique(blk(D["pla"][z].astype("f8"),D["plo"][z].astype("f8")),return_inverse=True); nb=b.max()+1; n=np.bincount(b); I=rg.integers(0,nb,(2000,nb)); E=E if isinstance(E,list) else [E]; o=f"{t:22} blocks {nb:4}"; R={}
    for m in E[0]: S=[np.bincount(b,e[m][z]**2,nb) for e in E]; R[m]=(np.mean([np.sqrt(s.sum()/n.sum()) for s in S]),np.mean([np.sqrt(s[I].sum(1)/n[I].sum(1)) for s in S],0))
    for m in R: o+=f" | {m} {R[m][0]:.1f}"+("" if m=="mean" else f" ({100*(1-R[m][0]/R['mean'][0]):.1f}% {np.quantile(100*(1-R[m][1]/R['mean'][1]),(.025,.975)).round(1)})")
    print(o,flush=True); return R
pA=np.isin(blk(P["pla"].astype("f8"),P["plo"].astype("f8")),np.load("data/halfA.npy")); la,pd=P["pla"],P["pd"]; far=pd>=25
R=rep("CHOICE half A 25+",P,Ep,pA&far); print("chosen:",min(("S1","S2","S3"),key=lambda m:R[m][0]))
for t,z in(("half B 25+ <75",~pA&far&(abs(la)<75)),("half B S of 20N",~pA&far&(la<20)&(la>-75)),("half B 20-75N",~pA&far&(la>=20)&(la<75)),("half A 20-75N",pA&far&(la>=20)&(la<75)),("north of 75",far&(la>=75)),("  of it half B",~pA&far&(la>=75)),("south of 75S",far&(la<-75)),("half B 10-25 <75",~pA&(pd<25)&(pd>=10)&(abs(la)<75)),("north of 75 10-25",(pd<25)&(pd>=10)&(la>=75)),("all half B 25+",~pA&far)): rep(t,P,Ep,z)
l,q=B["pla"],B["pd"]; rep("blind 25+",B,Eb,q>=25); rep("blind 20-75N",B,Eb,(q>=25)&(l>=20)); rep("blind 10-25",B,Eb,(q<25)&(q>=10)); rep("cruises 25-400",C,Ec,(C["pd"]>=25)&(C["pd"]<400))
