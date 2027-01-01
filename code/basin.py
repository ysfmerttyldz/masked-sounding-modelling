import numpy as np
def load():
    xy=np.load("bench/gebco.npy",mmap_mode="r"); d=np.load("bench/dist.npy"); k=np.where((d<400))[0]; M=np.load("data/mean_pub.npz")["p"][k]; T=np.asarray(np.load("data/full_low.npy",mmap_mode="r")[:2,k]); p=np.asarray(xy[k]).astype("f8"); P=(p[:,1],p[:,0],d[k],M-p[:,2],M-T[1]+T[0]-p[:,2])
    Z=np.load("data/new26_cells.npz"); K=np.load("data/new26_blind.npy"); la,lo,db=(Z[q][K].astype("f8") for q in("la","lo","d")); T=np.load("data/blind_low.npy"); y=np.load("data/blind_y.npz")["y"]; Q=np.load("data/blind_pub.npz"); M=Q["M"]; s=y<0; B=tuple(v[s] for v in(la,lo,db,M-y,M-T[1]+T[0]-y))
    C=np.load("data/pang_cells.npz"); R=np.load("data/pang_pred.npz"); M=R["M"]; C=(C["la"],C["lo"],C["d"],M-C["y"],M-R["Mlow"]+R["ours"]-C["y"]); out={}
    for n,q in(("half B",P),("blind",B),("cruises",C)):
        la,lo,d,e0,e1=map(np.asarray,q); r=np.floor((la+80)/3); b=(r*1000+np.floor((lo+180)/(3/np.cos(np.radians((r+.5)*3-80))))).astype(int); z=np.isfinite(e0)&np.isfinite(e1)&(abs(la)<75)&(d<400)
        if n=="half B": z&=~np.isin(b,np.load("data/halfA.npy"))
        out[n]=tuple(v[z].astype("f8") for v in(la,lo,d,e0,e1))+(b[z],)
    return out
def basin(la,lo):
    o=np.full(len(la),"Pacific",dtype="<U8"); at=(lo>=-70)&(lo<20); w=(lo<-70)&(la>8)&(la<66)&(lo>np.where(la<20,-78-22*(la-8)/12,-100)); o[at|w]="Atlantic"; o[(lo>=20)&(lo<np.where(la<-8,147,100))]="Indian"; o[la<-60]="Southern"; return o
if __name__=="__main__":
    D=load(); rg=np.random.default_rng(0)
    for n,(la,lo,d,e0,e1,b) in D.items():
        k=d>=25; B=basin(la,lo)
        for t,z in [("all",k)]+[("without "+x,k&(B!=x)) for x in("Indian","Pacific","Atlantic","Southern")]+[("only "+x,k&(B==x)) for x in("Indian","Pacific","Atlantic","Southern")]:
            if z.sum()<20: print(n,t,z.sum()); continue
            u,i=np.unique(b[z],return_inverse=True); s0=np.bincount(i,e0[z]**2); s1=np.bincount(i,e1[z]**2); m=np.bincount(i); I=rg.integers(0,len(u),(2000,len(u))); h=100*(1-np.sqrt(s1[I].sum(1)/s0[I].sum(1))); print(f"{n:8} {t:17} n {z.sum():6} blocks {len(u):4} {np.sqrt(s0.sum()/m.sum()):6.1f} -> {np.sqrt(s1.sum()/m.sum()):6.1f} {100*(1-np.sqrt(s1.sum()/s0.sum())):5.1f} [{np.quantile(h,.025):.1f}, {np.quantile(h,.975):.1f}]")
        # regional share of gain in 0.6 deg cells
        la_,lo_=la[k],lo[k]; r=np.floor((la_+80)/.6); c=r*10000+np.floor((lo_+180)/(.6/np.cos(np.radians((r+.5)*.6-80)))); _,i=np.unique(c,return_inverse=True); q=np.bincount(i); R=lambda e:((np.bincount(i,e)/q)**2*q).sum(); a0,a1=e0[k],e1[k]; print(n,"regional share of the gain",(100*(R(a0)-R(a1))/((a0**2).sum()-(a1**2).sum())).round(1),"all cells",len(q))
