import numpy as np
Z=np.load("data/g5.npz"); W=np.load("data/swot5.npz"); xy=np.load("bench/gebco.npy",mmap_mode="r"); k=np.load("data/arc_loc2000_0.npz")["k"]; p=np.asarray(xy[k]).astype("f8"); lo,la,y=p.T; M=np.load("data/mean_pub.npz")["p"][k]; T=np.asarray(np.load("data/full_low.npy",mmap_mode="r")[:,k]); TL=np.load("bench/at_SIO_DNN_topo_low.npz")["topo_low"][k]
i=np.clip(((la+80)*12).astype(int),0,1919); j=((lo+180)*12).astype(int)%4320; G={n:np.asarray(Z[n])[i,j] for n in("g25","g50","g100","g200","g400","sed","age")}; G["swot"]=W["sg"][i,j]
E={"mean5":M-y,"wide map as regional":M-T[1]+TL-y,"main":M-T[1]+T[0]-y}|{n:M-T[1]+np.load(f"data/arc_{n}.npz")["t"]-y for n in("simple0","loc2000_0","loc2000_1","locng2000_0","simple1")}
cb=(lo>-160)&(lo<-120)&(y<0)&np.isfinite(sum(E.values()))
for n,z in(("west of 130W",cb&(lo<-130)),("east",cb&(lo>=-130)),("east, 1500-3600 m deep",cb&(lo>=-130)&(y<-1500)&(y>-3600))):
    print(n,z.sum(),{t:(round(float(np.sqrt((e[z]**2).mean()))),round(float(e[z].mean()))) for t,e in E.items()}); print("   inputs, median:",{t:round(float(np.nanmedian(v[z])),1) for t,v in G.items()},"age missing",round(float((~np.isfinite(G["age"][z])).mean()),2))
o=(abs(y+2500)<1000)&np.isfinite(E["loc2000_0"])&~cb; print("other Arctic points of 1500-3500 m",o.sum(),{t:round(float(np.nanmedian(v[o])),1) for t,v in G.items()})
sh=Z["ship"]; LA=-80+(np.arange(1920)+.5)/12; I,J=np.where((sh<-1500)&(sh>-3500)&(abs(LA[:,None])<75)); print("training soundings of 1500-3500 m below 75:",len(I),{t:np.nanquantile(Z[t][I,J],(.05,.5,.95)).round(1).tolist() for t in("g50","g100","g200","g400","sed")})
z=cb&(lo>=-130); print("correlation in the east of our error with:",{t:round(float(np.corrcoef(E["loc2000_0"][z],np.nan_to_num(v[z]))[0,1]),2) for t,v in G.items()},"no gravity:",{t:round(float(np.corrcoef(E["locng2000_0"][z],np.nan_to_num(v[z]))[0,1]),2) for t,v in G.items()})
# same gap, same depth range, below 75
d=np.load("bench/dist.npy"); q=np.where(d>=100)[0]; P=np.asarray(xy[q]).astype("f8"); R=np.load("data/mean_pub.npz")["p"][q]; F=np.asarray(np.load("data/full_low.npy",mmap_mode="r")[:,q]); b=np.load("data/reg_loc0.npz"); L=np.full(len(d),np.nan); L[b["k"]]=b["pub"]; L=L[q]; ok=(abs(P[:,1])<75)&(P[:,2]<0)&np.isfinite(R+F.sum(0)+L)
ii=np.clip(((P[:,1]+80)*12).astype(int),0,1919); jj=((P[:,0]+180)*12).astype(int)%4320; s=np.nan_to_num(Z["sed"][ii,jj]); c=Z["coast"][ii,jj]
for n,w in(("gap 100+ km, all",ok),("  1500-3600 m",ok&(P[:,2]<-1500)&(P[:,2]>-3600)),("  sediment > 2 km",ok&(s>2000)),("  coast < 300 km",ok&(c<300))): 
    if w.sum(): print(n,w.sum(),"points",len(np.unique(np.floor(P[w][:,:2]/3),axis=0)),"blocks | mean5",np.sqrt(((R-P[:,2])[w]**2).mean()).round(),"| local U-Net",np.sqrt(((R-F[1]+L-P[:,2])[w]**2).mean()).round())
