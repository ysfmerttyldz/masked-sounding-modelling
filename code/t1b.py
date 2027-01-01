# Table 1 below 75 degrees: cells of 0.6 degrees, weighted by points; bootstrap over blocks of 3 degrees; shares of the increase
import numpy as np
xy=np.load("bench/gebco.npy",mmap_mode="r"); dd=np.load("bench/dist.npy"); la,lo,y=(np.asarray(xy[:,i]).astype("f8") for i in(1,0,2)); r=.6; a=np.floor((la+80)/r).astype(int); c=a.astype("i8")*10000+np.floor((lo+180)/(r/np.cos(np.radians((a+.5)*r-80)))).astype(int); b=np.floor((la+80)/3).astype(int)*1000+np.floor((lo+180)/(3/np.cos(np.radians((np.floor((la+80)/3)+.5)*3-80)))).astype(int)
q=np.load("bench/at_SIO_DNN_topo_low.npz"); M={"UON":np.load("bench/at_UON_DNN.npz")["UON_DNN"],"mean":np.load("data/mean_pub.npz")["p"],"SIO":q["SIO_DNN"],"wide":q["topo_low"]}; R=((0,4),(4,10),(10,15),(15,25),(25,50),(50,75),(75,100),(100,400))
for n,p in M.items():
    e=p-y; f=np.isfinite(e)&(abs(la)<75); H=[]
    for A,C in R:
        z=np.where(f&(dd>=A)&(dd<C))[0]; u,j,i=np.unique(c[z],return_index=True,return_inverse=True); w=np.bincount(i); m=np.bincount(i,e[z])/w; v=np.bincount(i,(e[z]-m[i])**2); g=w>=20; H.append((b[z][j][g],w[g].astype(float),(w*m**2)[g],v[g]))
    ub=np.unique(np.concatenate([h[0] for h in H])); T=np.stack([np.stack([np.bincount(np.searchsorted(ub,h[0]),h[t],len(ub)) for t in(1,2,3)]) for h in H]); I=np.random.default_rng(0).integers(0,len(ub),(2000,len(ub)))
    s=T.sum(2); reg,det=np.sqrt(s[:,1]/s[:,0]),np.sqrt(s[:,2]/s[:,0]); B=T[:,:,I].sum(3); rb,db=np.sqrt(B[:,1]/B[:,0]),np.sqrt(B[:,2]/B[:,0]); sh=lambda R2,D2:100*(R2[-1]**2-R2[0]**2)/(R2[-1]**2-R2[0]**2+D2[-1]**2-D2[0]**2)
    print(n,"cells",[len(h[0]) for h in H]); print("  regional",reg.round(),"lo",np.quantile(rb,.025,axis=1).round(),"hi",np.quantile(rb,.975,axis=1).round()); print("  detail",det.round(),"lo",np.quantile(db,.025,axis=1).round(),"hi",np.quantile(db,.975,axis=1).round()); print("  regional share of the increase",sh(reg,det).round(1),np.quantile(sh(rb,db),(.025,.975)).round(1),"share of squared error",(100*reg**2/(reg**2+det**2)).round())
