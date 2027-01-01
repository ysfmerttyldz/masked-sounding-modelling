import numpy as np
exec(open("band.py").read().split("rep(la,lo,e0,e1,\"BLIND all\"")[0])
def run(la,lo,e0,e1,t):
    st=3; a=np.floor((la+80)/st).astype(int); b=a*1000+np.floor((lo+180)/(st/np.cos(np.radians(np.clip((a+.5)*st-80,-85,85))))).astype(int); u,i=np.unique(b,return_inverse=True); n=np.bincount(i); s0=np.bincount(i,e0**2); s1=np.bincount(i,e1**2); g=s0-s1; o=np.argsort(-g); h=100*(1-np.sqrt(s1/s0)); imp=lambda k:100*(1-np.sqrt(s1[k].sum()/s0[k].sum()))
    print(t,"points",len(la),"blocks",len(u),"improvement %.1f"%imp(o),"| share of the net gain, best 10: %.0f%%, their points %.0f%%"%(100*g[o[:10]].sum()/g.sum(),100*n[o[:10]].sum()/n.sum()),"| without best 10 %.1f, without worst 10 %.1f, without both %.1f"%(imp(o[10:]),imp(o[:-10]),imp(o[10:-10])),"| median block %.1f"%np.median(h),"weighted by points %.1f"%np.interp(.5,np.cumsum(n[np.argsort(h)])/n.sum(),np.sort(h)),"improved %.0f%%"%(100*(g>0).mean()),"| blocks with 50+ points: median %.1f improved %.0f%%"%(np.median(h[n>=50]),100*(g[n>=50]>0).mean()))
run(la,lo,e0,e1,"BLIND")
xy=np.load("bench/gebco.npy"); d=np.load("bench/dist.npy"); lo,la,y=xy.T; M=np.load("data/mean_pub.npz")["p"]; T=np.load("data/full_low.npy"); k=np.isfinite(M)&np.isfinite(T).all(0)&(abs(la)<75)&(d>=25); e0=(M[k]-y[k]).astype("f8"); run(la[k],lo[k],e0,e0-T[1][k]+T[0][k],"PUBLIC both halves")
