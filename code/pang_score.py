# score, run once (rule fixed before the depths were read)
import numpy as np
from scipy.spatial import cKDTree
Z=np.load("data/pang_cells.npz"); w=Z["d"]>=10; c,la,lo,y,d=(Z[k][w] for k in("c","la","lo","y","d")); P=np.load("data/pang_pred.npz"); M,U=P["M"],P["U"]; R=np.floor((la+80)/3).astype(int); b=R*1000+np.floor((lo+180)/(3/np.cos(np.radians((R+.5)*3-80)))).astype(int)
E={"mean":M-y,"mean+ours":M-P["Mlow"]+P["ours"]-y,"UON":U-y,"UON+ours":U-P["Ulow"]+P["ours"]-y,"mean+simple0":M-P["Mlow"]+P["simple0"]-y,"mean+simple1":M-P["Mlow"]+P["simple1"]-y}; ok=(y<0)&np.isfinite(sum(E.values()))
X=lambda a,o:(lambda a,o:np.stack([np.cos(a)*np.cos(o),np.cos(a)*np.sin(o),np.sin(a)],1))(np.radians(a),np.radians(o)); xy=np.load("bench/gebco.npy",mmap_mode="r"); B=np.load("data/new26_cells.npz"); K=np.load("data/new26_blind.npy"); q=X(la,lo); D=lambda t:2*6371*np.arcsin(np.clip(cKDTree(t.astype("f4"),balanced_tree=False,compact_nodes=False).query(q,workers=4)[0]/2,0,1)); new=(D(X(np.asarray(xy[:,1],"f8"),np.asarray(xy[:,0],"f8")))>25)&(D(X(B["la"][K].astype("f8"),B["lo"][K].astype("f8")))>25)
def rep(t,z):
    z=z&ok
    if z.sum()<20: print(t,"cells",z.sum()); return
    u,g=np.unique(b[z],return_inverse=True); I=np.random.default_rng(0).integers(0,len(u),(2000,len(u))); S={k:np.bincount(g,v[z]**2) for k,v in E.items()}; f=lambda a,o:f"{a} over {o} {100*(1-np.sqrt(S[a].sum()/S[o].sum())):.1f}% [{np.quantile(100*(1-np.sqrt(S[a][I].sum(1)/S[o][I].sum(1))),.025):.1f}, {np.quantile(100*(1-np.sqrt(S[a][I].sum(1)/S[o][I].sum(1))),.975):.1f}]"
    print(f"\n{t}: {z.sum()} cells, {len(u)} blocks\n  RMSE "+" ".join(f"{k} {np.sqrt(v.sum()/z.sum()):.1f}" for k,v in S.items())+"\n  median "+" ".join(f"{k} {np.median(abs(v[z])):.1f}" for k,v in E.items())+"\n  "+"; ".join((f("mean+ours","mean"),f("UON+ours","UON"),f("mean+simple0","mean"),f("mean+simple1","mean"))))
F=d>=25; rep("MAIN 25-400 km",F); rep("10-25 km",~F); rep("50-400 km",d>=50); rep("without SO308/1",F&(c!="SO308/1")); rep("far from public points and blind cells",F&new)
for x in np.unique(c): rep(x,F&(c==x))
