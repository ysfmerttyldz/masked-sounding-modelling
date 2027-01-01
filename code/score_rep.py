import numpy as np, glob
Z=np.load("data/new26_cells.npz"); K=np.load("data/new26_blind.npy"); la,lo,d=(Z[k][K].astype("f8") for k in("la","lo","d")); T=np.load("data/blind_low.npy"); y=np.load("data/blind_y.npz")["y"]; Q=np.load("data/blind_pub.npz"); M,U=Q["M"],Q["U"]
blk=lambda la,lo:np.floor((la+80)/3).astype(int)*1000+np.floor((lo+180)/(3/np.cos(np.radians((np.floor((la+80)/3)+.5)*3-80)))).astype(int)
xy=np.load("bench/gebco.npy"); PM=np.load("data/mean_pub.npz")["p"]; PT=np.load("data/full_low.npy"); PU=np.load("bench/at_UON_DNN.npz")["UON_DNN"]; dd=np.load("bench/dist.npy")
def rep(t,b,e0,e1,ef,z):
    z=z&np.isfinite(e0)&np.isfinite(e1); ub,bi=np.unique(b[z],return_inverse=True); I=np.random.default_rng(0).integers(0,len(ub),(2000,len(ub))); S=[np.bincount(bi,e[z]**2) for e in(e0,e1,ef)]; R=[np.sqrt(s.sum()/z.sum()) for s in S]; h=100*(1-np.sqrt(S[1][I].sum(1)/S[0][I].sum(1))); g=np.sqrt(S[1][I].sum(1)/z.sum())-np.sqrt(S[2][I].sum(1)/z.sum()); print(f"{t:34} n {z.sum():6} mean {R[0]:6.1f} -> {R[1]:6.1f}  {100*(1-R[1]/R[0]):.1f}% [{np.quantile(h,.025):.1f}, {np.quantile(h,.975):.1f}]   minus frozen network {R[1]-R[2]:+.1f} m [{np.quantile(g,.025):.1f}, {np.quantile(g,.975):.1f}]")
for f in sorted(glob.glob("data/score_*.npz")):
    s=np.load(f); n=f[11:-4].replace("score_",""); ok=np.isfinite(M)&np.isfinite(U)&(y<0)&(d>=25); rep("blind "+n,blk(la,lo),M-T[1]*0-y,M-T[1]+s["blind"]-y,M-T[1]+T[0]-y,ok)
    k=s["k"]; a,b,c=xy[k].T.astype("f8"); rep("public half B "+n,blk(b,a),PM[k]-c,PM[k]-PT[1][k]+s["public"]-c,PM[k]-PT[1][k]+PT[0][k]-c,np.ones(len(k),bool))
