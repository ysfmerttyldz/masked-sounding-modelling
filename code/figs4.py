# figures of the paper: (1) one masked window, (2) error against distance to the nearest sounding
from msn import *; import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.size":9})
if "1" in sys.argv[1:]:
    S=np.load("data/sites_dev.npy"); R=[np.load(f"data/real_dev_{p}.npz") for p in range(10)]; s=np.concatenate([r["s"] for r in R]).astype(int); Dc=np.concatenate([r["D"] for r in R]); mk=np.concatenate([np.load(f"data/mask_dev_{p}.npz")["m"] for p in range(10)]); Z=np.load("data/dev4_main.npz"); k,e=Z["i"],Z["e"]
    q=np.where((Dc[k]>=40)&(Dc[k]<=120))[0]; q=q[np.argsort(e[q])]; t=q[len(q)//2]; print("example with the median error among",len(q),"gaps of 40-120 km: site",S[s[k[t]]][:2],"distance",Dc[k[t]].round(),"km, RMSE",np.sqrt(e[t]).round(),"m")
    c=S[s[k[t]]][None,:2]; V=np.unpackbits(mk[k[t]])[:161*161].reshape(161,161)[:160,:160].astype(bool); D=Data(); m=Net(28).to(dev).eval(); m.load_state_dict(torch.load("data/msn_main.pt"))
    with torch.no_grad(): i,j,ok=D.idx(torch.tensor(c,dtype=torch.float32,device=dev)); z=torch.where(ok,D.full[i,j],9e4); f=D.f[:,i,j].transpose(0,1).float(); v=torch.tensor(V[None],device=dev)&(z<0); x,b=inputs(z,v,f); o=m(x); p=(b[:,0]+500*o[:,0])[0].cpu().numpy(); g=(f[0,0]*35).cpu().numpy()
    z=z[0].cpu().numpy(); land=(z>0)&(z<8e4); al=np.where(z<0,z,np.nan); vi=np.where(V&(z<0),z,np.nan); p=np.where(land,np.nan,p); np.savez("data/fig1.npz",al=al,vi=vi,p=p,g=g,land=land)
    fig,ax=plt.subplots(1,4,figsize=(7.2,2.6),constrained_layout=True); lo,hi=np.nanpercentile(al,[2,98]); ex=(-800,800,-800,800)
    for a,(im,t_,cm,l,h) in zip(ax,((vi,"(a) Visible soundings","viridis",lo,hi),(np.where(land,np.nan,g),"(b) Gravity","RdBu_r",-60,60),(p,"(c) Predicted depth","viridis",lo,hi),(al,"(d) All soundings","viridis",lo,hi))):
        a.imshow(np.where(land,1.,np.nan),origin="lower",extent=ex,cmap="Greys",vmin=0,vmax=2.5); I=a.imshow(im,origin="lower",extent=ex,cmap=cm,vmin=l,vmax=h,interpolation="nearest"); a.set_title(t_,fontsize=8.5); a.add_patch(plt.Circle((0,0),50,fill=False,color="#d62728",lw=1.3)); a.set_xticks([-500,0,500]); a.set_yticks([-500,0,500]); a.tick_params(labelsize=7,length=2)
        if a is not ax[0]: a.set_yticklabels([])
        cb=fig.colorbar(I,ax=a,orientation="horizontal",shrink=.85,pad=.03,aspect=22); cb.ax.tick_params(labelsize=7,length=2); cb.set_label("mGal" if t_[1]=="b" else "m",fontsize=7)
    fig.savefig("paper/fig_window.png",dpi=300,bbox_inches="tight",pad_inches=.03)
if "2" in sys.argv[1:]:
    xy=np.load("bench/gebco.npy"); d0=np.load("bench/dist.npy"); UU=np.load("bench/at_UON_DNN.npz")["UON_DNN"]; half=np.load("data/halfA.npy"); W=np.load("data/bench6_final.npz"); F4=np.load("data/f4pts.npz"); rows=[]
    def get(v):
        p=np.concatenate([np.load(f"data/bpred{v}_{x}.npy") for x in range(4)]); k=p[:,1].astype(int); A=np.floor((xy[k,1]+80)/3).astype(int); blk=A*1000+np.floor((xy[k,0]+180)/(3/np.cos(np.radians((A+.5)*3-80)))).astype(int); u=UU[k]; y=xy[k,2]; ok=np.isfinite(u)&np.isfinite(y)&~np.isin(blk,half); w=np.where(p[:,0]<2997,1.,5.364) if v=="" else np.ones(len(k)); return [a[ok] for a in(u-y,u-p[:,4]+W["P1"+v]-y,u-p[:,4]+F4["f4"+v]-y,d0[k],blk,w)]
    A1,A2=get(""),get("2"); rng=np.random.default_rng(0)
    for lo,hi in((10,25),(25,50),(50,75),(75,100),(100,401)):
        eu,em,ef,d,blk,w=A2 if lo==10 else A1; z=(d>=lo)&(d<hi); ub,bi=np.unique(blk[z],return_inverse=True); I=rng.integers(0,len(ub),(3000,len(ub))); n=np.bincount(bi,w[z]); r=[]
        for e in(eu,em): q=np.bincount(bi,w[z]*e[z]**2); b=np.sqrt(q[I].sum(1)/n[I].sum(1)); r+=[np.sqrt(q.sum()/n.sum()),*np.quantile(b,[.025,.975])]
        rows.append((lo,len(ub),*r)); print(rows[-1])
    r=np.array(rows); x=np.arange(len(r)); fig,ax=plt.subplots(figsize=(3.6,2.5),constrained_layout=True)
    for o,l,c_,m_,dx in((2,"UON","#c0392b","o",-.06),(5,"UON with our regional depth","#1f5fa8","s",.06)): ax.errorbar(x+dx,r[:,o],yerr=[r[:,o]-r[:,o+1],r[:,o+2]-r[:,o]],color=c_,marker=m_,ms=4.5,lw=1.6,elinewidth=1,capsize=2,label=l)
    ax.set_xticks(x,["10–25","25–50","50–75","75–100","100–400"]); ax.set_xlabel("Distance to the nearest training sounding (km)"); ax.set_ylabel("RMSE (m)"); ax.set_ylim(0,440); ax.spines[["top","right"]].set_visible(False); ax.grid(axis="y",alpha=.25); ax.legend(frameon=False,fontsize=8,loc="upper left"); fig.savefig("paper/fig_distance.pdf"); fig.savefig("paper/fig_distance.png",dpi=200)
