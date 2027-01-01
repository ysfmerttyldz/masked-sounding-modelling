# step 1: fused regional depth = weighted mean of ours, the published mean and topo_low. Exploratory.
import numpy as np, itertools; from sklearn.ensemble import HistGradientBoostingRegressor as H; from scipy.optimize import minimize
L=lambda n:dict(np.load(f"data/fuse_{n}.npz")); P,B,C=L("pub"),L("blind"),L("cruise"); blk=lambda la,lo:(lambda a:a*1000+np.floor((lo+180)/(3/np.cos(np.radians((a+.5)*3-80)))).astype(int))(np.floor((la+80)/3).astype(int)); A=np.isin(blk(P["la"],P["lo"]),np.load("data/halfA.npy")); vec=lambda la,lo:np.c_[np.cos(np.radians(la))*np.cos(np.radians(lo)),np.cos(np.radians(la))*np.sin(np.radians(lo)),np.sin(np.radians(la))]
def const(D,z,use):   # constant weights, non-negative, sum one, least squares over points
    e=D["e"][z][:,use]; n=D["n"][z]; f=lambda p:((e@(np.exp(p)/np.exp(p).sum()))**2*n).sum()/n.sum(); r=minimize(f,np.zeros(len(use)),method="Nelder-Mead"); w=np.exp(r.x); o=np.zeros(3); o[use]=w/w.sum(); return o
def fit(D,z,leaf,lrn=.05,it=150): return [H(loss="absolute_error",max_iter=it,learning_rate=lrn,max_leaf_nodes=leaf,min_samples_leaf=60,random_state=0).fit(D["X"][z],np.log(abs(D["e"][z,m])+10),sample_weight=np.sqrt(D["n"][z])) for m in range(3)]
def weight(M,X,use,p): s=np.stack([m.predict(X) for m in M],1); w=np.exp(-p*s); w[:,[k for k in range(3) if k not in use]]=0; return w/w.sum(1,keepdims=True)
def score(D,w,z,t,ref=None,nb=2000):   # point errors; weights by cell
    k=z&(D["pd"]>=25); g=D["g"][k]; e0=D["pe"][k]; e1=e0+D["pc"][k,0]; ef=e0+w[g,0]*D["pc"][k,0]+w[g,2]*D["pc"][k,1]; ew=e0+D["pc"][k,1]; _,b=np.unique(blk(D["pla"][k].astype("f8"),D["plo"][k].astype("f8")),return_inverse=True); nbk=b.max()+1; S=np.array([np.bincount(b,x.astype("f8")**2,nbk) for x in(e0,e1,ef,ew)]); R=np.sqrt(S.sum(1)/k.sum()); I=np.random.default_rng(0).integers(0,nbk,(nb,nbk)); Q=np.sqrt(S[:,I].sum(2)/np.bincount(b)[I].sum(1)); q=lambda a,c:np.quantile(100*(1-Q[c]/Q[a]),(.025,.975)).round(1)
    print(f"  {t:26} blocks {nbk:4} mean {R[0]:6.1f} ours {R[1]:6.1f} topo_low as regional {R[3]:6.1f} FUSED {R[2]:6.1f} | over mean {100*(1-R[2]/R[0]):.1f}% {q(0,2)} | over ours {100*(1-R[2]/R[1]):.1f}% {q(1,2)}",flush=True)
def report(name,wp,wb,wc,half=True):
    print(name); pA=np.isin(blk(P["pla"].astype("f8"),P["plo"].astype("f8")),np.load("data/halfA.npy")); lo=abs(P["pla"])<75; hi=P["pla"]>=75
    if half: score(P,wp,~pA&lo,"half B below 75"); score(P,wp,~pA&hi,"half B north of 75")
    else: score(P,wp,lo,"all public below 75"); score(P,wp,~pA&lo,"  of it half B"); score(P,wp,hi,"all public north of 75")
    score(B,wb,np.ones(len(B["pd"]),bool),"blind"); score(C,wc,np.ones(len(C["pd"]),bool),"new cruises")
if __name__=="__main__":
    tr=P["d"]>=10; print("correlation of cell errors beyond 25 km below 75 (ours, mean, topo_low)\n",np.corrcoef(P["e"][(P["d"]>=25)&(abs(P["la"])<75)].T).round(2))
    full=lambda w:[np.tile(w,(len(D["n"]),1)) for D in(P,B,C)]
    for use,t in(([0,2],"ours + topo_low"),([0,1],"ours + mean"),([0,1,2],"all three")): w=const(P,A&(P["d"]>=25),use); report(f"(a) constant, {t}: weights {w.round(2)}",*full(w))
    # settings by cross-validation over blocks inside half A
    bb=blk(P["la"],P["lo"]); ub=np.unique(bb[A]); fo=np.random.default_rng(1).permutation(len(ub))%5; F=np.full(len(bb),-1); F[A]=fo[np.searchsorted(ub,bb[A])]; best=None
    for leaf in(4,8,16):
        cv=[(f,fit(P,A&tr&(F!=f),leaf)) for f in range(5)]
        for use in([0,2],[0,1],[0,1,2]):
            for p in(1,2,4):
                s=0;n=0
                for f,M in cv: z=A&(F==f)&(P["d"]>=25); w=weight(M,P["X"][z],use,p); s+=((w*P["e"][z]).sum(1)**2*P["n"][z]).sum(); n+=P["n"][z].sum()
                r=np.sqrt(s/n)
                if best is None or r<best[0]: best=(r,leaf,use,p)
                if p==2: print("   CV in half A, leaves",leaf,"maps",use,"cells",round(float(r),1))
    z=A&(P["d"]>=25); print("   ours alone in half A",np.sqrt((P["e"][z,0]**2*P["n"][z]).sum()/P["n"][z].sum()).round(1),"chosen",best); _,leaf,use,p=best; M=fit(P,A&tr,leaf); W=[weight(M,D["X"],use,p) for D in(P,B,C)]; report("(b) learned weights from half A",*W); hi=(P["la"]>=75)&(P["d"]>=25); print("   mean weights north of 75",W[0][hi].mean(0).round(2),"elsewhere beyond 25 km",W[0][(abs(P["la"])<75)&(P["d"]>=25)].mean(0).round(2))
    # second version: cross-fitted over all public blocks, neighbours within 300 km never in the fit
    V=vec(P["la"],P["lo"]); U=np.floor((P["la"]+80)/6).astype(int)*100+np.floor((P["lo"]+180)/12).astype(int); uu=np.unique(U); fo=np.random.default_rng(2).permutation(len(uu))%8; F=fo[np.searchsorted(uu,U)]; wp=np.zeros((len(V),3)); from scipy.spatial import cKDTree
    for f in range(8): te=F==f; dd=cKDTree(V[te]).query(V)[0]*6371; M=fit(P,tr&(dd>300),leaf); wp[te]=weight(M,P["X"][te],use,p)
    M=fit(P,tr,leaf); report("(b2) learned weights, cross-fitted over all public blocks",wp,weight(M,B["X"],use,p),weight(M,C["X"],use,p),half=False); print("   mean weights north of 75",wp[hi].mean(0).round(2))
