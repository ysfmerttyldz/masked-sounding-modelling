import sys,time; from core import *; import lightgbm as lgb; from scipy.ndimage import binary_dilation
tag,part,K=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); lim=int(sys.argv[4]) if len(sys.argv)>4 else None
S=np.load(f"data/sites_{tag}.npy"); fold=np.load("data/fold_old.npy" if tag=="dev" else "data/fold_new.npy"); ship=Z["ship"]; nold=460 if tag=="dev" else len(S)
B=[lgb.Booster(model_file=f"data/m_{'old' if tag=='dev' else 'new'}_{f}.txt") for f in range(10)]
G={k:Z[k] for k in ["g25","g50","g100","g200","g400","sed","age","coast"]}
QS=(1.56e6,338.,1.417e6,2981.,10.6); QR=(1.05e5,25.6,3.54e5,209.,2.7)   # variograms of the first pilot (old sites only)
q0=RAD<=DISC; near=RAD<=150; T3=np.c_[X[near],Y[near]]; nq=q0.sum(); NT=96; M=["spline","kriging","in","F0","F1","F2"]
idx=np.arange(part,len(S),K)[:lim]; rec=[]; rng=np.random.default_rng(5000+part); DN=np.load("data/donors.npy"); from scipy.ndimage import distance_transform_edt; t=time.time()
def solve(xy,v,m,extra,target,te):
    C=cov(cdist(xy,xy),QR)+extra(xy,xy); C[np.diag_indices_from(C)]+=QR[4]/m+25; f=cho_factor(C,lower=True); Kt=cov(cdist(target,xy),QR)+te(xy)
    return Kt@cho_solve(f,v)
for s in idx:
    i,j,ok=window(*S[s,:2]); z=np.where(ok,ship[i,j],np.nan).astype("f8"); F=np.stack([G[k][i,j].ravel() for k in G],1); p=B[fold[s]].predict(F,num_threads=1).reshape(N,N)
    te=q0&(z<0); true=low(spline(z)); land=z>0; shore=land&binary_dilation(z<0,iterations=1); pf=np.where(land,z,p); inn=low(pf); pbar=low(p)
    for e_ in range(3):
        for _ in range(20):
            dn_=DN[rng.integers(len(DN))]; i2,j2,ok2=window(*dn_[:2]); mk=np.rot90(ok2&(np.nan_to_num(ship[i2,j2],nan=1)<0),rng.integers(4)); mk=mk.T if rng.random()<.5 else mk
            h=z.copy(); h[~mk&(z<0)]=np.nan; dist=distance_transform_edt(~(h<0))*H if (h<0).any() else np.full(z.shape,1e4); D=max(dist[c,c],8.)
            if (h<0).sum()>=30 and (te&(dist>=10)).sum()>=10: break
        else: continue
        def put(v,land0=True): g=np.zeros((N,N)); g[near]=v*(~land[near] if land0 else 1); return low(g)
        r=np.where(h<0,h-p,np.nan); r1=np.where(shore,0-p,r); C=[low(spline(h)),put(krige(h,QS,T3,True),False),inn,inn+put(krige(r,QR,T3,False)),inn+put(krige(r1,QR,T3,False))]
        xy,v,m=thin(r1); k=np.isfinite(r1); b=pbar-pbar[c,c]; from scipy.spatial import cKDTree
        bx=b[np.clip(np.round(xy[:,1]/H).astype(int)+c,0,N-1),np.clip(np.round(xy[:,0]/H).astype(int)+c,0,N-1)]; bt=b[near]
        C.append(inn+put(solve(xy,v,m,lambda a,d:.25*np.outer(bx,bx)+9e4,T3,lambda a:.25*np.outer(bt,bx)+9e4)))
        a,d_,mm=thin(np.where(h<0,h,np.where(shore,0.,np.nan))); o=np.argsort(np.hypot(*a.T))[:NT]; ii=np.clip(np.round(a[o]/H).astype(int)+c,0,N-1)
        tok=np.zeros((NT,6),"f4"); w=len(o); iy,ix=ii[:,1],ii[:,0]; tok[:w]=np.c_[a[o],d_[o],pbar[iy,ix],mm[o],land[iy,ix]]
        rec.append((s,D,te[q0],np.array([x[q0] for x in C],"f4"),true[q0].astype("f4"),tok,w,np.stack([G[k][i,j][q0] for k in G],0).astype("f4"),dist[q0].astype("f4")))
keys=("s","D","te","C","y","tok","nt","f","dist"); np.savez(f"data/real_{tag}_{part}{'_t' if lim else ''}.npz",**{k:np.array([r[a] for r in rec]) for a,k in enumerate(keys)}); print(tag,part,len(rec),round(time.time()-t),"s",flush=True)
