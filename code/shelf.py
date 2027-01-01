import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open("system.py").read())
from scipy.spatial import cKDTree
S=np.load("data/g5.npz")["ship"]; V=F.vec; I,J=np.where((S<0)&(S>-500)); t=cKDTree(V(-80+(I+.5)/12,-180+(J+.5)/12)); xy=np.load("bench/gebco.npy",mmap_mode="r")
b=blk(P["pla"].astype("f8"),P["plo"].astype("f8")); yp=np.asarray(xy[K[P["keep"]],2],"f8"); bad=(P["pla"]>59.2)&(P["pla"]<60)&(P["plo"]>171.3)&(P["plo"]<172.4)
def dist(D): return t.query(V(D["pla"].astype("f8"),D["plo"].astype("f8")))[0]*6371
yb=np.load("data/blind_y.npz")["y"][B["keep"]]
for n,D,E,y,base in(("half A",P,Ep[0],yp,pA),("half B",P,Ep[0],yp,~pA),("half B, no Bering block",P,Ep[0],yp,~pA&~bad),("blind",B,Eb,yb,None)):
    s=dist(D); l=D["pla"]; z=(D["pd"]>=25)&(abs(l)<75)&(y<-1000); z=z if base is None else z&base
    for zt,zz in(("S of 20N",l<20),("20-75N",l>=20)):
        for a,c in((0,100),(100,200),(200,1e5)):
            k=z&zz&(s>=a)&(s<c)
            if k.sum()<50: print(n,zt,a,c,"few points",k.sum()); continue
            rep(f"{n} {zt} {a}-{c:.0f} km",D,{m:E[m] for m in("mean","ours")},k); print("      bias mean",E["mean"][k].mean().round(0),"ours",E["ours"][k].mean().round(0))
