import numpy as np,glob; from scipy.spatial import cKDTree
xy=np.load("bench/gebco.npy",mmap_mode="r"); dd=np.load("bench/dist.npy"); k=np.load("data/arc_loc2000_0.npz")["k"]; p=np.asarray(xy[k]).astype("f8"); lo,la,y=p.T; d=dd[k]; M=np.load("data/mean_pub.npz")["p"][k]; T=np.asarray(np.load("data/full_low.npy",mmap_mode="r")[:,k]); W=np.load("bench/at_SIO_DNN_topo_low.npz"); low=W["topo_low"][k]; sio=W["SIO_DNN"][k] if "SIO_DNN" in W.files else None; U=np.load("bench/at_UON_DNN.npz")["UON_DNN"][k]
cb=(lo>-160)&(lo<-120)&(y<0)&np.isfinite(M+T.sum(0)+low+U); a=np.floor((la+80)/.6).astype(int); g=a*10000+np.floor((lo+180)/(.6/np.cos(np.radians((a+.5)*.6-80)))).astype(int); b3=np.floor((la+80)/3)*1000+np.floor((lo+180)/(3/np.cos(np.radians((np.floor((la+80)/3)+.5)*3-80))))
print("points",cb.sum(),"cells",len(np.unique(g[cb])),"blocks",len(np.unique(b3[cb])),"distance q",np.quantile(d[cb],(0,.25,.5,.75,1)).round()); print("true depth quantiles",np.quantile(y[cb],(0,.05,.1,.25,.5,.75,.9,1)).round(),"share within 50 m of -3800",(abs(y[cb]+3800)<50).mean().round(3),"within 100",(abs(y[cb]+3800)<100).mean().round(3))
E={"constant -3800":np.full(len(y),-3800.)-y,"wide map":low-y,"mean of five":M-y,"SIO":(sio-y) if sio is not None else None,"UON":U-y,"ours main":M-T[1]+T[0]-y}
for n in("simple0","simple1","loc2000_0","loc2000_1","locng2000_0"):
    E["ours "+n]=M-T[1]+np.load(f"data/arc_{n}.npz")["t"]-y
plain=cb&(y<-3600); 
for nm,z in(("ALL CANADA BASIN",cb),("plain (true < -3600)",plain),("rest of the basin",cb&~plain)):
    _,i=np.unique(g[z],return_inverse=True); n=np.bincount(i); print(nm,z.sum(),"points blocks",len(np.unique(b3[z])),"sd of true depth",y[z].std().round())
    for t,e in E.items():
        if e is None: continue
        e=e[z]; c=np.bincount(i,e)/n; print(f"   {t:20} RMSE {np.sqrt((e**2).mean()):6.0f} median abs {np.median(abs(e)):5.0f} bias {e.mean():6.0f} sd {e.std():5.0f} regional {np.sqrt((c[i]**2).mean()):5.0f} detail {np.sqrt(((e-c[i])**2).mean()):5.0f}")
Z=np.load("data/g5.npz"); sh=Z["ship"]; LA=-80+(np.arange(1920)+.5)/12; LO=-180+(np.arange(4320)+.5)/12; I,J=np.where(sh<0); q=(LA[I]>68); I,J=I[q],J[q]; X=lambda a,o:6371*np.c_[np.cos(np.radians(a))*np.cos(np.radians(o)),np.cos(np.radians(a))*np.sin(np.radians(o)),np.sin(np.radians(a))]; t=cKDTree(X(LA[I],LO[J])); s=sh[I,J]; c,ix=np.unique(g[cb],return_index=True); P=np.where(cb)[0][ix]; B=t.query_ball_point(X(la[P],lo[P]),800); 
for r in(100,200,400,800): R=t.query_ball_point(X(la[P],lo[P]),r); print("training soundings (5' cells) within",r,"km: median",np.median([len(x) for x in R]),"| share deeper than 3600 m",np.round(np.nanmean([np.mean(s[x]<-3600) if x else np.nan for x in R]),2),"| cells with none",np.mean([len(x)==0 for x in R]).round(2))
dm,nn=t.query(X(la[P],lo[P]),16); print("depth of the 16 nearest soundings, mean",s[nn].mean().round(),"true depth of the same cells",y[P].mean().round()); ins=(LA[I]>=75)&(LO[J]>-160)&(LO[J]<-120); print("training cells inside the region",ins.sum(),"deeper than 3600",(s[ins]<-3600).sum(),"elsewhere 65-75N same longitudes",((LA[I]<75)&(LO[J]>-160)&(LO[J]<-120)).sum())
for o in range(-160,-120,10):
  z=cb&(lo>=o)&(lo<o+10)
  if z.sum(): print("lon",o,"n",z.sum(),"true",y[z].mean().round(),"mean5 bias",(M-y)[z].mean().round(),"ours loc bias",E["ours loc2000_0"][z].mean().round(),"lat",la[z].min().round(1),la[z].max().round(1),"d",d[z].mean().round())
