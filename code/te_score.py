# Transparent Earth against the other maps on the same points; regional depth replaced with G as in Eq. 2 is not possible on points, see te_reg
import numpy as np,os; P=dict(np.load("te_data/points.npz")); S,ix,y,la,lo=(P[k] for k in("set","idx","y","la","lo")); N=len(y); E={}; nan=lambda:np.full(N,np.nan)
blk=lambda la,lo:(lambda a:a*1000+np.floor((lo+180)/(3/np.cos(np.radians((a+.5)*3-80)))).astype(int))(np.floor((la+80)/3).astype(int)); b=blk(la,lo); pub=S<3
M=np.load("data/mean_pub.npz")["p"]; L=np.load("data/full_low.npy",mmap_mode="r"); dist=np.load("bench/dist.npy"); d=nan(); d[pub]=dist[ix[pub]]; mean,ours,plain=nan(),nan(),nan(); mean[pub]=M[ix[pub]]; j=np.where(pub)[0]; lw=np.asarray(L[:3,ix[j]]); ours[j]=mean[j]-lw[1]+lw[0]
B=np.load("data/blind_pub.npz")["M"]; BL=np.load("data/blind_low.npy"); Z=np.load("data/new26_cells.npz"); K=np.load("data/new26_blind.npy"); q=S==3; mean[q]=B[ix[q]]; ours[q]=(B-BL[1]+BL[0])[ix[q]]; d[q]=Z["d"][K][ix[q]]
C=np.load("data/pang_pred.npz"); w=S==4; mean[w]=C["M"][ix[w]]; ours[w]=(C["M"]-C["Mlow"]+C["ours"])[ix[w]]; d[w]=np.load("data/pang_cells.npz")["d"][ix[w]]
R=np.load("data/reg_base0.npz"); pos=np.full(len(dist),-1); pos[R["k"]]=np.arange(len(R["k"])); pp=pos[ix[j]]; g=pp>=0; plain[j[g]]=mean[j[g]]-lw[1][g]+R["pub"][pp[g]]; plain[q]=(B-BL[1]+R["blind"])[ix[q]]; plain[w]=(C["M"]-C["Mlow"]+R["cruise"])[ix[w]]
E={"mean of five":mean,"mean + ours":ours,"mean + plain U-Net":plain}
for m,t in(("no","Transparent Earth"),("with","TE with soundings")):
    f=f"te_data/pred_{m}.npz"
    if os.path.exists(f): E[t]=np.load(f)["p"]
if os.path.exists("bench/UON_at.npy"): pass
half=np.isin(b,np.load("data/halfA.npy")); r=np.random.default_rng(0); c=S==0; print("CHECK P60 on the benchmark sample (published 66):",{k:round(float(np.nanquantile(abs(v-y)[c],.6)),1) for k,v in E.items() if k!="mean + plain U-Net"})
T=[("public 25+ <75",S==1),("  half B",(S==1)&~half),("  25-50",(S==1)&(d<50)),("  50-400",(S==1)&(d>=50)),("public 10-25",S==2),("blind 25+",S==3),("cruises 25-400",S==4)]
for t,z in T:
    z=z&np.isfinite(sum(E.values())+y); _,g=np.unique(b[z],return_inverse=True); nb=g.max()+1; n=np.bincount(g); I=r.integers(0,nb,(3000,nb)); Q={k:np.bincount(g,(v-y)[z]**2,nb) for k,v in E.items()}; rm=lambda k:np.sqrt(Q[k].sum()/n.sum()); rb=lambda k:np.sqrt(Q[k][I].sum(1)/n[I].sum(1)); print(f"{t}: points {z.sum()} blocks {nb}")
    for k in E: f=lambda a:f"{100*(1-rm('mean + ours')/rm(a)):6.1f}% {np.quantile(100*(1-rb('mean + ours')/rb(a)),(.025,.975)).round(1)}"; print(f"    {k:20} RMSE {rm(k):6.1f} bias {np.mean((v:=E[k]-y)[z]):6.1f}  ours better by "+f(k))
