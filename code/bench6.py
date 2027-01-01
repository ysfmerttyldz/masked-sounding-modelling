from msn import *; from scipy.ndimage import map_coordinates   # shared test; "A" shows half A only, "B" opens half B (once)
name,half_=sys.argv[1],sys.argv[2]; xy=np.load("bench/gebco.npy"); dist0=np.load("bench/dist.npy"); UU=np.load("bench/at_UON_DNN.npz")["UON_DNN"]; D=Data(); nets=[]
import os,json; f0=f"data/bench6_{name}.npz"; C={v:np.load(f"data/bench_cells{v}.npz") for v in("","2")}; pr={v:np.concatenate([np.load(f"data/bpred{v}_{p}.npy") for p in range(4)]) for v in("","2")}
if not os.path.exists(f0):
    out={}
    for v in("","2"):
        c=np.c_[C[v]["la"],C[v]["lo"]]; acc={}
        fs=sorted(glob.glob(f"data/msn_{name}_s?.pt")); assert fs
        for f in fs:
            m=Net(28).to(dev,memory_format=torch.channels_last).eval(); m.load_state_dict(torch.load(f))
            r=predict_both(m,D,c,None)
            for k_,x in zip(("P1","P0","U1"),r): acc[k_]=acc.get(k_,0)+x/len(fs)
        p=pr[v]; s=p[:,0].astype(int); o=np.argsort(s,kind="stable"); cs=s[o]
        for k in("P1","P0","U1"):
            a=np.zeros(len(p),"f4")
            for u in np.unique(cs): i=o[np.searchsorted(cs,u):np.searchsorted(cs,u,"right")]; a[i]=map_coordinates(acc[k][u],[p[i,3]/10+80,p[i,2]/10+80],order=1,mode="nearest")
            out[k+v]=a
    np.savez(f0,**out)
E_=np.load(f0); G1=np.load("data/f4pts.npz")
def data(v):
    p=pr[v]; k=p[:,1].astype(int); lu=p[:,4]; A3=np.floor((xy[k,1]+80)/3).astype(int); B3=np.floor((xy[k,0]+180)/(3/np.cos(np.radians((A3+.5)*3-80)))).astype(int); d=dict(U=UU[k],lu=lu,y=xy[k,2],d=dist0[k],blk=A3*1000+B3,w=np.where(p[:,0]<2997,1.,5.364) if v=="" else np.ones(len(k)),P1=E_["P1"+v],P0=E_["P0"+v],u=E_["U1"+v],f4=G1["f4"+v],g1=G1["g1"+v]); ok=np.isfinite(d["U"])&np.isfinite(d["y"]); return {a:b[ok] for a,b in d.items()}
D1,D2=data(""),data("2"); half=np.load("data/halfA.npy"); sel=lambda D,z:{k:v[z] for k,v in D.items()}; inA=lambda D:np.isin(D["blk"],half); rng=np.random.default_rng(0)
feat=lambda D:np.c_[np.ones(len(D["d"])),np.log(np.maximum(D["d"],5)/25),np.log(D["u"]/100)]
def W(D,th): return 1/(1+np.exp(-feat(D)@th))
def fitw(key):
    from scipy.optimize import minimize
    L=[sel(D1,inA(D1)&(D1["d"]>=25)),sel(D2,inA(D2)&(D2["d"]<25))]; f=lambda th:sum((((D["U"]+W(D,th)*(D[key]-D["lu"])-D["y"])**2).mean()/((D["U"]-D["y"])**2).mean()) for D in L)+.001*(th**2).sum(); return minimize(f,np.zeros(3),method="Nelder-Mead").x
def rep(t,D,key,th):
    P={"UON_DNN":D["U"],"F4":D["U"]-D["lu"]+D["f4"],"mean UON+F4":D["U"]+(D["f4"]-D["lu"])/2,"MSN":D["U"]-D["lu"]+D[key],"mean UON+MSN":D["U"]+(D[key]-D["lu"])/2,"fused UON+MSN":D["U"]+W(D,th)*(D[key]-D["lu"])}
    ub,bi=np.unique(D["blk"],return_inverse=True); I=rng.integers(0,len(ub),(3000,len(ub))); w=np.bincount(bi,D["w"]); E={m:np.bincount(bi,D["w"]*(p-D["y"])**2) for m,p in P.items()}; bt={m:np.sqrt(E[m][I].sum(1)/w[I].sum(1)) for m in P}; r=lambda m:np.sqrt(E[m].sum()/w.sum()); print(f"\n{t}: {len(bi)} points, {len(ub)} blocks")
    for m in P: q=lambda b:f"{100*(1-r(m)/r(b)):5.1f}% [{np.quantile(100*(1-bt[m]/bt[b]),.025):.1f}, {np.quantile(100*(1-bt[m]/bt[b]),.975):.1f}]"; print(f"  {m:15}{r(m):5.0f} m  vs UON {q('UON_DNN')}  vs mean UON+F4 {q('mean UON+F4')}")
cfg=f"data/fusion_{name}.json"
if half_=="A":
    R_={}
    for key in("P1","P0"): R_[key]=np.mean([np.log(np.sqrt(((D["U"]-D["lu"]+D[key]-D["y"])**2).mean())) for D in (sel(D1,inA(D1)&(D1["d"]>=25)),sel(D2,inA(D2)&(D2["d"]<25)))]); print("half A, regional average with visible soundings" if key=="P1" else "half A, prediction only",round(float(np.exp(R_[key])),1))
    key=min(R_,key=R_.get); th=fitw(key); json.dump(dict(key=key,th=list(th)),open(cfg,"w")); print("chosen",key,"fusion",th.round(2))
c=json.load(open(cfg)); key,th=c["key"],np.array(c["th"]); z=inA if half_=="A" else (lambda D:~inA(D))
for t,lo,hi in(("25-400 km",25,401),("25-50 km",25,50),("50-400 km",50,401),("100-400 km",100,401)): rep(f"HALF {half_}, {t}",sel(D1,z(D1)&(D1["d"]>=lo)&(D1["d"]<hi)),key,th)
rep(f"HALF {half_}, 10-25 km (cells unused by model choice)",sel(D2,z(D2)&(D2["d"]>=10)&(D2["d"]<25)),key,th)
