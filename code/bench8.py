# robustness of the shared-test result to blank cells of UON_DNN (half B was already opened; nothing is chosen here)
from msn import *; from scipy.ndimage import map_coordinates; import time
D=Data(); t0=time.time(); xy=np.load("bench/gebco.npy"); dist0=np.load("bench/dist.npy"); UU=np.load("bench/at_UON_DNN.npz")["UON_DNN"]; SS=np.load("bench/at_SIO_DNN_topo_low.npz")["SIO_DNN"]; half=np.load("data/halfA.npy"); W6=np.load("data/bench6_final.npz")
g=torch.tensor(np.load("data/uon5.npy"),device=dev); gs=torch.tensor(np.load("data/sio5.npy"),device=dev)
@torch.no_grad()
def lows(c,B=50):   # UON filled by window mean, UON filled by SIO, SIO, share of blank sea in the filter
    O=[]
    for a in range(0,len(c),B):
        i,j,ok=D.idx(torch.tensor(c[a:a+B],dtype=torch.float32,device=dev)); z=torch.where(ok,D.full[i,j],9e4); land=(z>0)&(z<8e4); u,s=g[i,j],gs[i,j]; bad=~torch.isfinite(u)&~land; um=torch.where(land,z,u); um=torch.where(torch.isfinite(um),um,torch.nanmean(um,(1,2),keepdim=True).expand_as(um)); us=torch.where(land,z,torch.where(torch.isfinite(u),u,s)); sl=torch.where(land,z,s)
        x=torch.stack([um,us,sl,bad.float()*1000],1).float(); x=torch.nan_to_num(x); n=x.shape[0]; O.append(gauss(F.pad(x.flatten(0,1)[:,None],(80,)*4,mode="replicate"),SIG)[:,0,80:-80,80:-80].reshape(n,4,160,160).cpu().numpy())
    return np.concatenate(O)
def rm(e,w,z): return np.sqrt((w[z]*e[z]**2).sum()/w[z].sum())
for v,rng_,cells in(("",((25,401,"25-400 km"),(25,50,"25-50 km"),(50,401,"50-400 km"),(100,401,"100-400 km")),"data/bench_cells.npz"),("2",((10,25,"10-25 km"),),"data/bench_cells2.npz")):
    L=np.load(cells); c=np.c_[L["la"],L["lo"]]; p=np.concatenate([np.load(f"data/bpred{v}_{x}.npy") for x in range(4)]); s=p[:,0].astype(int); k=p[:,1].astype(int); low=lows(c); print("filters done",v,round(time.time()-t0),"s",flush=True); T=np.zeros((4,len(p)),"f4"); o=np.argsort(s,kind="stable"); cs=s[o]
    for u in np.unique(cs):
        i=o[np.searchsorted(cs,u):np.searchsorted(cs,u,"right")]; co=[p[i,3]/10+80,p[i,2]/10+80]
        for q in range(4): T[q,i]=map_coordinates(low[u,q],co,order=1,mode="nearest")
    y,d,U,S,P=xy[k,2],dist0[k],UU[k],SS[k],W6["P1"+v]; w=np.where(p[:,0]<2997,1.,5.364) if v=="" else np.ones(len(k)); A3=np.floor((xy[k,1]+80)/3).astype(int); blk=A3*1000+np.floor((xy[k,0]+180)/(3/np.cos(np.radians((A3+.5)*3-80)))).astype(int); ok=np.isfinite(U)&np.isfinite(y)&~np.isin(blk,half); blank=T[3]/1000; lat=xy[k,1]
    M={"UON + ours, blanks filled by gravity model (bench6)":U-p[:,4]+P,"UON + ours, blanks filled by window mean (bench7)":U-T[0]+P,"UON + ours, blanks filled by SIO":U-T[1]+P,"SIO + ours":S-T[2]+P}
    for lo,hi,t in rng_:
        for tt,zz in(("all",ok),("no blank UON sea nearby (<0.1% of the filter)",ok&(blank<.001)),("some blank UON sea nearby",ok&(blank>=.001)),("north of 60 S",ok&(lat>-60)),("south of 60 S",ok&(lat<=-60))):
            z=zz&(d>=lo)&(d<hi)
            if z.sum()<500: continue
            ub,bi=np.unique(blk[z],return_inverse=True); I=np.random.default_rng(0).integers(0,len(ub),(2000,len(ub))); cn=np.bincount(bi,w[z]); E=lambda q:np.bincount(bi,w[z]*(q[z]-y[z])**2); bt=lambda e:np.sqrt(e[I].sum(1)/cn[I].sum(1)); eu=E(U); r0=np.sqrt(eu.sum()/cn.sum()); print(f"\nHALF B, {t}, {tt}: {z.sum()} points, {len(ub)} blocks, UON {r0:.0f}, SIO {rm(S-y,w,z&np.isfinite(S)):.0f} m")
            for n,q in M.items(): e=E(q); h=100*(1-bt(e)/bt(eu)); r=np.sqrt(e.sum()/cn.sum()); print(f"  {n:52}{r:5.0f} m  {100*(1-r/r0):5.1f}% lower than UON [{np.quantile(h,.025):.1f}, {np.quantile(h,.975):.1f}]",flush=True)
