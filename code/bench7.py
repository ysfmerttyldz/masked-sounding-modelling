from msn import *; from scipy.ndimage import map_coordinates   # secondary: near cells and a second published model
D=Data(); m=Net(28).to(dev,memory_format=torch.channels_last).eval(); m.load_state_dict(torch.load("data/msn_final_s0.pt")); xy=np.load("bench/gebco.npy"); dist0=np.load("bench/dist.npy"); PT={"UON_DNN":np.load("bench/at_UON_DNN.npz")["UON_DNN"],"SIO_DNN":np.load("bench/at_SIO_DNN_topo_low.npz")["SIO_DNN"]}; G5={"UON_DNN":torch.tensor(np.load("data/uon5.npy"),device=dev),"SIO_DNN":torch.tensor(np.load("data/sio5.npy"),device=dev)}; half=np.load("data/halfA.npy")
@torch.no_grad()
def lows(c,g,B=100):
    O=[]
    for a in range(0,len(c),B):
        i,j,ok=D.idx(torch.tensor(c[a:a+B],dtype=torch.float32,device=dev)); z=torch.where(ok,D.full[i,j],9e4); land=(z>0)&(z<8e4); v=g[i,j]; v=torch.where(land,z,v); bad=~torch.isfinite(v); v=torch.where(bad,torch.nanmean(v,(1,2),keepdim=True).expand_as(v),v); O.append(gauss(F.pad(v[:,None],(80,)*4,mode="replicate"),SIG)[:,0,80:-80,80:-80].cpu().numpy())
    return np.concatenate(O)
R=[]
for v in("","2","3"):
    L=np.load(f"data/bench_cells{v}.npz"); Q=np.load(f"data/bench_pts{v}.npz"); c=np.c_[L["la"],L["lo"]]; P=predict(m,D,c,None,tta=v=="3" or True)[0] if v=="3" else None; W=np.load("data/bench6_final.npz"); lw={n:lows(c,g) for n,g in G5.items()}; at=0
    for s in range(len(c)):
        k=Q["pts"][Q["start"][s]:Q["end"][s]]; f0,f1=math.radians(c[s,0]),np.radians(xy[k,1]); dl=np.radians(xy[k,0]-c[s,1]); cc=np.arccos(np.clip(np.sin(f0)*np.sin(f1)+np.cos(f0)*np.cos(f1)*np.cos(dl),-1,1)); kk=np.where(cc<1e-9,1,cc/np.maximum(np.sin(cc),1e-12))*6371; co=[kk*(np.cos(f0)*np.sin(f1)-np.sin(f0)*np.cos(f1)*np.cos(dl))/10+80,kk*np.cos(f1)*np.sin(dl)/10+80]; S=lambda g:map_coordinates(g,co,order=1,mode="nearest")
        R.append(np.c_[np.full(len(k),{"":1,"2":2,"3":3}[v]),np.full(len(k),s),k,S(P[s]) if v=="3" else np.zeros(len(k)),S(lw["UON_DNN"][s]),S(lw["SIO_DNN"][s])])
R=np.concatenate(R); W=np.load("data/bench6_final.npz")
for v,q in(("",1),("2",2)):
    p=np.concatenate([np.load(f"data/bpred{v}_{x}.npy") for x in range(4)]); key={}; i=np.where(R[:,0]==q)[0]; a=np.lexsort((p[:,1],p[:,0])); b=i[np.lexsort((R[i,2],R[i,1]))]; assert (p[a,1]==R[b,2]).all(); R[b,3]=W["P1"+v][a]; print("check of the regional part of UON, set",q,"median difference",np.median(abs(p[a,4]-R[b,4])).round(2),"m")
k=R[:,2].astype(int); y=xy[k,2]; d=dist0[k]; A3=np.floor((xy[k,1]+80)/3).astype(int); blk=A3*1000+np.floor((xy[k,0]+180)/(3/np.cos(np.radians((A3+.5)*3-80)))).astype(int); u,s=PT["UON_DNN"][k],PT["SIO_DNN"][k]; ok=np.isfinite(u)&np.isfinite(s)&np.isfinite(y); M={"UON_DNN":u,"UON + ours":u-R[:,4]+R[:,3],"SIO_DNN":s,"SIO + ours":s-R[:,5]+R[:,3],"mean UON,SIO":(u+s)/2,"mean + ours":(u+s)/2-(R[:,4]+R[:,5])/2+R[:,3]}; rng=np.random.default_rng(0); B=~np.isin(blk,half)
for t,z in(("0-4 km",(R[:,0]==3)&(d<4)),("4-10 km",(R[:,0]==3)&(d>=4)&(d<10)),("10-25 km, half B",(R[:,0]==2)&(d>=10)&(d<25)&B),("25-400 km, half B",(R[:,0]==1)&(d>=25)&B),("25-400 km, both halves",(R[:,0]==1)&(d>=25))):
    z=z&ok; ub,bi=np.unique(blk[z],return_inverse=True); I=rng.integers(0,len(ub),(2000,len(ub))); w=np.bincount(bi); E={n:np.bincount(bi,(p[z]-y[z])**2) for n,p in M.items()}; r=lambda n:np.sqrt(E[n].sum()/w.sum()); bt=lambda n:np.sqrt(E[n][I].sum(1)/w[I].sum(1)); print(f"\n{t}: {z.sum()} points, {len(ub)} blocks")
    for a,b in(("UON_DNN","UON + ours"),("SIO_DNN","SIO + ours"),("mean UON,SIO","mean + ours")): h=100*(1-bt(b)/bt(a)); print(f"  {a:13}{r(a):5.0f} m   {b:12}{r(b):5.0f} m   {100*(1-r(b)/r(a)):5.1f}% lower [{np.quantile(h,.025):.1f}, {np.quantile(h,.975):.1f}]")
