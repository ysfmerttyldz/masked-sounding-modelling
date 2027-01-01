# squared errors per block for results/block_errors.csv, from the outputs of full.py, score_net.py, blindpred.py, blinddepth.py, blindpub.py, pang_cells.py and pang_pred.py, and for the comparisons interpolation.py, classic*.py, rk_swot.py, trees.py, pang_std.py, pang_sm.py and pang_net.py. usage: python block_errors.py out.csv
import sys,csv,numpy as np
NETS=[(f"mean_{a}{i+1}",f"{b}{i}") for a,b in(("standard","std"),("nothing_hidden","gsees"),("smooth_hidden","smB"),("smooth_nothing_hidden","smA"),("no_circles","gsimple")) for i in(0,1)]   # names here and in the score files
from basin import basin
blk=lambda la,lo:(lambda r:(r*1000+np.floor((lo+180)/(3/np.cos(np.radians((r+.5)*3-80))))).astype(int))(np.floor((la+80)/3)); D=np.array([0,4,10,25,50,100,400]); A=np.array([-75,-60,-40,-20,0,20,60,75]); rows=[]; TREE=2   # 127 leaves and absolute error, selected on half A
def add(test,comp,la,lo,d,e0,e1,half=None,cr=None):
    z=np.isfinite(e0)&np.isfinite(e1)&(abs(la)<75)&(d<400); la,lo,d,e0,e1=(np.asarray(v,"f8")[z] for v in(la,lo,d,e0,e1)); b=blk(la,lo); o=basin(la,lo); ob,oi=np.unique(o,return_inverse=True); di=np.searchsorted(D,d,"right")-1; ai=np.searchsorted(A,la,"right")-1; cu,ci=np.unique(cr[z],return_inverse=True) if cr is not None else (np.array([""]),np.zeros(len(la),int)); key=np.c_[b,di,ai,oi,ci]; u,i=np.unique(key,axis=0,return_inverse=True); i=i.ravel(); n=np.bincount(i); s0=np.bincount(i,e0**2); s1=np.bincount(i,e1**2); H=np.load("data/halfA.npy")
    for q,m,x,y in zip(u,n,s0,s1): rows.append((test,comp,("A" if q[0] in H else "B") if half else "",q[0],D[q[1]],D[q[1]+1],A[q[2]],A[q[2]+1],ob[q[3]],cu[q[4]],m,f"{x:.6g}",f"{y:.6g}"))
xy=np.load("bench/gebco.npy"); d=np.load("bench/dist.npy"); M=np.load("data/mean_pub.npz")["p"]; U=np.load("bench/at_UON_DNN.npz")["UON_DNN"]; T=np.load("data/full_low.npy"); la,lo,y=xy[:,1],xy[:,0],xy[:,2]
add("public","mean_main",la,lo,d,M-y,M-T[1]+T[0]-y,1); add("public","uon_main",la,lo,d,U-y,U-T[2]+T[0]-y,1)
for i in(0,1): s=np.load(f"data/score_simple{i}.npz"); k=s["k"]; add("public",f"mean_plain{i+1}",la[k],lo[k],d[k],M[k]-y[k],M[k]-T[1][k]+s["public"]-y[k],1)
# other sources of the regional depth and other ways of training, only beyond 25 km
def far(test,comp,la,lo,d,e0,e1,half=None,cr=None): z=d>=25; add(test,comp,*(v[z] for v in(la,lo,d,e0,e1)),half,None if cr is None else cr[z])
for n,f in NETS: s=np.load(f"data/score_{f}.npz"); k=s["k"]; far("public",n,la[k],lo[k],d[k],M[k]-y[k],M[k]-T[1][k]+s["public"]-y[k],1)
p=np.concatenate([np.load(f"data/bpred_{x}.npy") for x in range(4)]); k,i=np.unique(p[:,1].astype(int),return_index=True)
for n,c in(("mean_spline",5),("mean_kriging",6)): far("public",n,la[k],lo[k],d[k],M[k]-y[k],M[k]-T[1][k]+p[i,c]-y[k],1)
def parts(f,n): R=[np.load(f"data/{f}_{x}.npz") for x in range(n)]; return np.concatenate([x["k"] for x in R]),np.concatenate([x["v"] for x in R],1)
k,v=parts("rks_B",5); far("public","mean_regression_kriging",la[k],lo[k],d[k],M[k]-y[k],M[k]-T[1][k]+v[4]-y[k],1)
k=np.where((d>=25)&(d<400))[0]; k=k[abs(la[k])<75]; k=k[~np.isin(blk(la[k].astype("f8"),lo[k].astype("f8")),np.load("data/halfA.npy"))]; TR=np.load("data/trees.npz"); far("public","mean_trees",la[k],lo[k],d[k],M[k]-y[k],M[k]-T[1][k]+TR["B"][TREE]-y[k],1)
IN=np.load("data/nonet.npz"); k=IN["q"]; far("public","mean_interpolation",la[k],lo[k],d[k],M[k]-y[k],M[k]-T[1][k]+IN["R"][0,:len(k)]-y[k],1)
Z=np.load("data/new26_cells.npz"); K=np.load("data/new26_blind.npy"); la,lo,d=(Z[q][K].astype("f8") for q in("la","lo","d")); T=np.load("data/blind_low.npy"); y=np.load("data/blind_y.npz")["y"]; Q=np.load("data/blind_pub.npz"); M,U=Q["M"],Q["U"]; y=np.where(y<0,y,np.nan); P=[np.load(f"data/score_simple{i}.npz")["blind"] for i in(0,1)]
add("blind","mean_main",la,lo,d,M-y,M-T[1]+T[0]-y); add("blind","uon_main",la,lo,d,U-y,U-T[2]+T[0]-y); [add("blind",f"mean_plain{i+1}",la,lo,d,M-y,M-T[1]+P[i]-y) for i in(0,1)]
for n,f in NETS: far("blind",n,la,lo,d,M-y,M-T[1]+np.load(f"data/score_{f}.npz")["blind"]-y)
far("blind","mean_interpolation",la,lo,d,M-y,M-T[1]+IN["R"][0,int(IN["n"]):]-y)
V=np.full((4,len(y)),np.nan); k,v=parts("classic_blind",4); V[:2,k]=v; k,v=parts("rks_blind",5); V[2,k]=v[4]; z=(np.load("data/blind_y.npz")["y"]<0)&np.isfinite(Q["U"])&(d>=25); V[3,z]=TR["blind"][TREE]
for n,v in zip(("mean_spline","mean_kriging","mean_regression_kriging","mean_trees"),V): far("blind",n,la,lo,d,M-y,M-T[1]+v-y)
C=np.load("data/pang_cells.npz"); S=np.load("data/pang_pred.npz"); w=C["d"]>=10; la,lo,d,y,c=(C[q][w] for q in("la","lo","d","y","c")); M,U=S["M"],S["U"]; y=np.where(y<0,y,np.nan)
add("cruises","mean_main",la,lo,d,M-y,M-S["Mlow"]+S["ours"]-y,cr=c); add("cruises","uon_main",la,lo,d,U-y,U-S["Ulow"]+S["ours"]-y,cr=c); [add("cruises",f"mean_plain{i+1}",la,lo,d,M-y,M-S["Mlow"]+S[f"simple{i}"]-y,cr=c) for i in(0,1)]
for n,f in NETS: far("cruises",n,la,lo,d,M-y,M-S["Mlow"]+np.load(f"data/pang_{f}.npy")-y,cr=c)
V=np.full((2,len(y)),np.nan); k,v=parts("classic_pang",4); V[:,k]=v
for n,v in zip(("mean_spline","mean_kriging"),V): far("cruises",n,la,lo,d,M-y,M-S["Mlow"]+v-y,cr=c)
with open(sys.argv[1],"w",newline="",encoding="utf8") as f: w=csv.writer(f); w.writerow("test comparison half block distance_from distance_to lat_from lat_to ocean cruise n sse_before sse_after".split()); w.writerows(rows)
print(len(rows),"rows")
