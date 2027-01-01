import sys; part=sys.argv[1]; import msn; from msn import *; import netCDF4; from scipy.spatial import cKDTree; from scipy.ndimage import map_coordinates
src=open("score_net.py").read(); body=src[src.index("def run(xy)"):src.index("Z=np.load(\"data/new26_cells.npz\")")]; name="loc0"; D=Data(); full0=D.full.clone(); f0=D.f.clone(); xy=np.load("bench/gebco.npy",mmap_mode="r"); k=np.load("data/arc_loc2000_0.npz")["k"]; p=np.asarray(xy[k]).astype("f8"); M=np.load("data/mean_pub.npz")["p"][k]; T1=np.asarray(np.load("data/full_low.npy",mmap_mode="r")[1][k]); z=(p[:,0]>-160)&(p[:,0]<-120)&(p[:,2]<0)&np.isfinite(M+T1); p,M,T1=p[z],M[z],T1[z]; y=p[:,2]
w=netCDF4.Dataset("bench/topo_low.nc"); g=np.roll(np.asarray(w["z"][:],"f4"),-int(round(((-180+1/120-np.asarray((w["lon"] if "lon" in w.variables else w["x"])[:1])[0])%360)*60)),1).reshape(1920,5,4320,5).mean((1,3)); LA=-80+(np.arange(1920)+.5)/12; LO=-180+(np.arange(4320)+.5)/12
X=lambda a,o:6371*np.c_[np.cos(np.radians(a))*np.cos(np.radians(o)),np.cos(np.radians(a))*np.sin(np.radians(o)),np.sin(np.radians(a))]
def net(f): m=msn.Net(28,att=False).to(dev,memory_format=torch.channels_last).eval(); m.load_state_dict(torch.load(f)); return m
m=net("data/msn_loc2000_0.pt" if part!="H" else "data/msn_fsimple_0.pt"); t0=time.time(); exec(body); p0=msn.predict; east=p[:,0]>-130
def rep(s,T,keep=None):
    e=M-T1+T-y; q0=np.ones(len(e),bool) if keep is None else keep; print(f"{s:38}",{n:(int((q&q0).sum()),round(float(np.sqrt((e[q&q0]**2).mean()))),round(float(e[q&q0].mean()))) for n,q in dict(all=~east|east,plain=y<-3600,west_slope=(y>=-3600)&~east,east=east).items()},flush=True)
if part=="F":
    N=["SWOT gravity","SWOT gradient","g25","g50","g100","g200","g400","sediment","sediment missing","age","age missing","coast"]
    def go(s,fn): D.f=f0.clone(); fn(D.f); rep(s,run(p[:,:2]))
    go("all inputs",lambda f:None)
    for c in(0,1,2,3,4,5,6,9,11): go("neutral "+N[c],lambda f,c=c:f[c].zero_())
    go("neutral all gravity",lambda f:f[:7].zero_()); go("neutral g200 and g400",lambda f:f[5:7].zero_()); go("neutral SWOT to g100",lambda f:f[:5].zero_()); go("sediment set to 500 m",lambda f:f[7].fill_(math.log1p(2.5)-1))
if part=="G":
    i=((p[:,1]+80)*12).astype(int); j=((p[:,0]+180)*12).astype(int); c,inv=np.unique(i*4320+j,return_inverse=True); n=np.bincount(inv); tr=np.bincount(inv,y)/n; I,J=c//4320,c%4320; V=X(LA[I],LO[J]); t=cKDTree(V); P=X(p[:,1],p[:,0])
    for sp in(200,100,50):
        free=np.ones(len(c),bool); S=[]
        for x in np.random.default_rng(0).permutation(len(c)):
            if free[x]: S.append(x); free[t.query_ball_point(V[x],sp*.8)]=False
        keep=cKDTree(V[S]).query(P)[0]>15
        for s,v in(("none",None),("true depths",tr[S]),("wide map",g[I[S],J[S]])):
            F_=full0.clone()
            if v is not None: F_[torch.as_tensor(I[S]).cuda(),torch.as_tensor(J[S]).cuda()]=torch.as_tensor(v).cuda().float()
            predict=lambda *a,**kw:p0(*a,src=F_,**kw); rep(f"{s}, {len(S)} values, one per {sp} km",run(p[:,:2]),keep)
if part=="H":
    Z=np.load("data/g5.npz"); I,J=np.where((Z["ship"]<-1500)&(Z["ship"]>-3500)&(abs(LA[:,None])<72)&(Z["coast"]<400)); sl=np.hypot(g[np.clip(I+12,0,1919),J]-g[I-12,J],(g[I,(J+12)%4320]-g[I,J-12])/np.cos(np.radians(LA[I])))/222.; q=sl>8; I,J,sl=I[q],J[q],sl[q]; sd=np.nan_to_num(Z["sed"][I,J]); r=np.random.default_rng(0); G=np.digitize(sd,(500,2000,5000,8000)); S=np.concatenate([r.permutation(np.where(G==b)[0])[:500] for b in range(5)]); I,J,sd,sl,G=I[S],J[S],sd[S],sl[S],G[S]; c=np.c_[LA[I],LO[J]]; out={}
    for R in(0,150): out[R]=np.concatenate([p0(m,D,c[a:a+40],None if R==0 else np.repeat((D.R.cpu().numpy()>R)[None],len(c[a:a+40]),0))[0][:,80,80] for a in range(0,len(c),40)])
    ref=g[I,J]; g5=Z["g50"][I,J]; bl=np.floor(c[:,0]/3)*1000+np.floor(c[:,1]/3)
    for b,t in enumerate(("0-0.5","0.5-2","2-5","5-8",">8")):
        u=G==b
        if u.sum(): print("sediment km",t,"n",u.sum(),"blocks",len(np.unique(bl[u])),"slope m/km",np.median(sl[u]).round(),{f"hidden {R} km":(float(np.sqrt(((o-ref)[u]**2).mean()).round()),float((o-ref)[u].mean().round())) for R,o in out.items()})
    for a,b in((-99,-15),(-15,0),(0,15),(15,99)): u=(g5>=a)&(g5<b); print("g50",a,b,u.sum(),"blocks",len(np.unique(bl[u])),"hidden 150: RMSE, bias",np.sqrt(((out[150]-ref)[u]**2).mean()).round(),(out[150]-ref)[u].mean().round(),"| only sediment > 5 km",(u&(G>2)).sum(),(out[150]-ref)[u&(G>2)].mean().round())
    np.savez("data/cb_h.npz",c=c,sd=sd,o0=out[0],o1=out[150],ref=ref,g50=g5)
