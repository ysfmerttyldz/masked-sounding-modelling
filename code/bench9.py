# comparison with the mean of the five published models; usage: bench9.py file.npz name [number of cells, for a test]
from msn import *; from scipy.ndimage import map_coordinates; import time
Z=np.load(sys.argv[1]); nm=sys.argv[2]; lim=int(sys.argv[3]) if len(sys.argv)>3 else None; D=Data(); t0=time.time(); xy=np.load("bench/gebco.npy"); dist0=np.load("bench/dist.npy"); UU=np.load("bench/at_UON_DNN.npz")["UON_DNN"]; half=np.load("data/halfA.npy"); W6=np.load("data/bench6_final.npz"); PM=Z["p"]; sio=np.load("data/sio5.npy"); fill=lambda g:torch.tensor(np.where(np.isfinite(g),g,sio),device=dev); GM,GU=fill(Z["g"]),fill(np.load("data/uon5.npy"))
@torch.no_grad()
def lows(c,B=100):
    O=[]
    for a in range(0,len(c),B):
        i,j,ok=D.idx(torch.tensor(c[a:a+B],dtype=torch.float32,device=dev)); z=torch.where(ok,D.full[i,j],9e4); land=(z>0)&(z<8e4); x=torch.nan_to_num(torch.stack([torch.where(land,z,g[i,j]) for g in(GM,GU)],1).float()); n=x.shape[0]; O.append(gauss(F.pad(x.flatten(0,1)[:,None],(80,)*4,mode="replicate"),SIG)[:,0,80:-80,80:-80].reshape(n,2,160,160).cpu().numpy())
    return np.concatenate(O)
def setd(v):   # one row per test point: point, block, weight, our / MEAN / UON regional depth
    L=np.load(f"data/bench_cells{v}.npz"); c=np.c_[L["la"],L["lo"]][:lim]
    if v=="3":
        m=Net(28).to(dev,memory_format=torch.channels_last).eval(); m.load_state_dict(torch.load("data/msn_final_s0.pt")); Pn=predict(m,D,c,None)[0]; Q=np.load("data/bench_pts3.npz"); s=np.concatenate([np.full(Q["end"][q]-Q["start"][q],q) for q in range(len(c))]); k=np.concatenate([Q["pts"][Q["start"][q]:Q["end"][q]] for q in range(len(c))]); f0=np.radians(c[s,0]); f1=np.radians(xy[k,1]); dl=np.radians(xy[k,0]-c[s,1]); cc=np.arccos(np.clip(np.sin(f0)*np.sin(f1)+np.cos(f0)*np.cos(f1)*np.cos(dl),-1,1)); kk=np.where(cc<1e-9,1,cc/np.maximum(np.sin(cc),1e-12))*6371; px,py=kk*np.cos(f1)*np.sin(dl),kk*(np.cos(f0)*np.sin(f1)-np.sin(f0)*np.cos(f1)*np.cos(dl)); P=None
    else:
        p=np.concatenate([np.load(f"data/bpred{v}_{x}.npy") for x in range(4)]); P=W6["P1"+v]; r=p[:,0]<len(c); p,P=p[r],P[r]; s,k,px,py=p[:,0].astype(int),p[:,1].astype(int),p[:,2],p[:,3]
    low=lows(c); print("set",v or 1,"filters done",round(time.time()-t0),"s",flush=True); T=np.zeros((3,len(s)),"f4"); o=np.argsort(s,kind="stable"); cs=s[o]
    for u in np.unique(cs):
        i=o[np.searchsorted(cs,u):np.searchsorted(cs,u,"right")]; co=[py[i]/10+80,px[i]/10+80]; S_=lambda g:map_coordinates(g,co,order=1,mode="nearest"); T[1,i],T[2,i]=S_(low[u,0]),S_(low[u,1])
        if P is None: T[0,i]=S_(Pn[u])
    if P is not None: T[0]=P
    A3=np.floor((xy[k,1]+80)/3).astype(int); blk=A3*1000+np.floor((xy[k,0]+180)/(3/np.cos(np.radians((A3+.5)*3-80)))).astype(int); return k,blk,np.where(s<2997,1.,5.364) if v=="" else np.ones(len(s)),T
for v,R in(("",((25,401),(25,50),(50,401),(100,401))),("2",((10,25),)),("3",((0,4),(4,10)))):
    k,blk,w,T=setd(v); y,d,U,M=xy[k,2],dist0[k],UU[k],PM[k]; ok=np.isfinite(U)&np.isfinite(M)&np.isfinite(y)
    for lo,hi in R:
        for h,hz in((("half B",~np.isin(blk,half)),("half A",np.isin(blk,half))) if v!="3" else (("all blocks",np.ones(len(k),bool)),)):
            z=ok&hz&(d>=lo)&(d<hi)
            if z.sum()<100: continue
            E_={"UON":U,nm:M,"UON + ours":U-T[2]+T[0],nm+" + ours":M-T[1]+T[0]}; ub,bi=np.unique(blk[z],return_inverse=True); I=np.random.default_rng(0).integers(0,len(ub),(3000,len(ub))); cn=np.bincount(bi,w[z]); e={n:np.bincount(bi,w[z]*(q[z]-y[z])**2) for n,q in E_.items()}; bt={n:np.sqrt(x[I].sum(1)/cn[I].sum(1)) for n,x in e.items()}; r={n:np.sqrt(x.sum()/cn.sum()) for n,x in e.items()}; print(f"\n{h}, {lo}-{hi} km: {z.sum()} points, {len(ub)} blocks")
            for n in E_: g=100*(1-bt[n]/bt[nm]); print(f"  {n:14}{r[n]:6.1f} m   {100*(1-r[n]/r[nm]):5.1f}% lower than {nm} [{np.quantile(g,.025):.1f}, {np.quantile(g,.975):.1f}]",flush=True)
