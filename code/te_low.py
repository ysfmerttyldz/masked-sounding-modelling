src=open("te_final.py").read().split('half=np.isin(b')[0]; exec(src)
f=[x for x in __import__("glob").glob("te_data/pred_nolow*.npz")][0]; V["TE no wide map"]=np.load(f)["p"]; r=np.random.default_rng(0)
LU=nan(); LU[j]=lw[2]-lw[0]; LU[q]=(BL:=np.load("data/blind_low.npy"))[2][ix[q]]-BL[0][ix[q]]; LU[w]=(C["Ulow"]-C["ours"])[ix[w]]; V["UON + ours"]=U-LU
half=np.isin(b,np.load("data/halfA.npy"))
for sub in(0,1):
  for t,z in(("check",S==0),("public 10-25",S==2),("half B 25-50",(S==1)&~half&(d<50)),("half B 50+",(S==1)&~half&(d>=50)),("half B 25+",(S==1)&~half),("blind",S==3),("cruises",S==4)):
    VV={k:v for k,v in V.items() if sub or k!="TE no wide map"}; z=z&np.isfinite(sum(VV.values())); _,g=np.unique(b[z],return_inverse=True); nb=g.max()+1; n=np.bincount(g); I=r.integers(0,nb,(3000,nb)); Qs={k:np.bincount(g,(v-y)[z]**2,nb) for k,v in VV.items()}; R=lambda k:np.sqrt(Qs[k].sum()/n.sum()); B=lambda k:np.sqrt(Qs[k][I].sum(1)/n[I].sum(1)); p=("TE","TE no wide map") if sub else ("UON + ours","TE")
    print("points of the run without wide map |" if sub else "all |",t,z.sum(),{k:round(float(R(k)),1) for k in VV},p[0],"over",p[1],f"{100*(1-R(p[0])/R(p[1])):.1f}",np.quantile(100*(1-B(p[0])/B(p[1])),(.025,.975)).round(1))
