import sys,time; from core import *; import lightgbm as lgb; from scipy.ndimage import binary_dilation, map_coordinates
part,K=int(sys.argv[1]),int(sys.argv[2]); lim=int(sys.argv[3]) if len(sys.argv)>3 else None
src=open("gen.py").read(); exec(src[src.index("QS="):src.index("idx=")]); exec(src[src.index("def solve"):src.index("for s in idx")]); B=lgb.Booster(model_file="data/m_bench.txt"); G={k:Z[k] for k in ["g25","g50","g100","g200","g400","sed","age","coast"]}
L=np.load("data/bench_cells2.npz"); Q=np.load("data/bench_pts2.npz"); pts=Q["pts"]; xy=np.load("bench/gebco.npy",mmap_mode="r"); dist=np.load("bench/dist.npy"); U=np.load("data/uon5.npy"); ship=Z["ship"]; idx=np.arange(part,len(L["la"]),K)[:lim]; rec=[]; pr=[]; t=time.time()
for s in idx:
    la0,lo0=L["la"][s],L["lo"][s]; i,j,ok=window(la0,lo0); h=np.where(ok,ship[i,j],np.nan).astype("f8"); land=h>0; F=np.stack([G[k][i,j].ravel() for k in G],1); p=B.predict(F,num_threads=1).reshape(N,N)
    uo=np.where(land,h,U[i,j]); uo=np.where(np.isfinite(uo),uo,p); lu=low(uo); sea=(h<0)|~np.isfinite(h); shore=land&binary_dilation(sea,iterations=1); inn=low(np.where(land,h,p)); pbar=low(p)
    def put(v,land0=True): g=np.zeros((N,N)); g[near]=v*(~land[near] if land0 else 1); return low(g)
    r=np.where(h<0,h-p,np.nan); r1=np.where(shore,0-p,r); C=[low(spline(h)),put(krige(h,QS,T3,True),False),inn,inn+put(krige(r,QR,T3,False)),inn+put(krige(r1,QR,T3,False))]
    xt,v,m=thin(r1); b=pbar-pbar[c,c]; ci=lambda q:np.clip(np.round(q/H).astype(int)+c,0,N-1); bx=b[ci(xt[:,1]),ci(xt[:,0])]; bt=b[near]
    C.append(inn+put(solve(xt,v,m,lambda a,d:.25*np.outer(bx,bx)+9e4,T3,lambda a:.25*np.outer(bt,bx)+9e4)))
    a,d_,mm=thin(np.where(h<0,h,np.where(shore,0.,np.nan))); o=np.argsort(np.hypot(*a.T))[:NT]; iy,ix=ci(a[o][:,1]),ci(a[o][:,0]); tok=np.zeros((NT,6),"f4"); w=len(o); tok[:w]=np.c_[a[o],d_[o],pbar[iy,ix],mm[o],land[iy,ix]]
    k=pts[Q["start"][s]:Q["end"][s]]; z=np.asarray(xy[k]); f0,f1=np.radians(la0),np.radians(z[:,1]); dl=np.radians(z[:,0]-lo0); cc=np.arccos(np.clip(np.sin(f0)*np.sin(f1)+np.cos(f0)*np.cos(f1)*np.cos(dl),-1,1)); kk=np.where(cc<1e-9,1,cc/np.maximum(np.sin(cc),1e-12))*6371
    px,py=kk*np.cos(f1)*np.sin(dl),kk*(np.cos(f0)*np.sin(f1)-np.sin(f0)*np.cos(f1)*np.cos(dl)); co=np.array([py/H+c,px/H+c]); S_=lambda g:map_coordinates(g,co,order=1,mode="nearest").astype("f4")
    pr.append(np.c_[np.full(len(k),s),k,px,py,S_(lu),np.stack([S_(x) for x in C],1)]); D=max(float(np.median(dist[k])),8.)
    rec.append((s,D,(q0&~land)[q0],np.array([x[q0] for x in C],"f4"),np.zeros(nq,"f4"),tok,w,np.stack([G[k][i,j][q0] for k in G],0).astype("f4"),lu[q0].astype("f4")))
keys=("s","D","te","C","y","tok","nt","f","lu"); np.savez(f"data/gen_bench2_{part}{'_t' if lim else ''}.npz",**{k:np.array([r[a] for r in rec]) for a,k in enumerate(keys)}); np.save(f"data/bpred2_{part}{'_t' if lim else ''}.npy",np.concatenate(pr)); print("bench",part,len(rec),round(time.time()-t),"s",flush=True)
