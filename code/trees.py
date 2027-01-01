from msn import *; from scipy.ndimage import map_coordinates; import lightgbm as lgb
torch.manual_seed(5); D=Data(); t0=time.time(); X=[];Y=[];G=[]
with torch.no_grad():
    for q in range(420):
        z,v,h,f=D.batch(8); x,b=inputs(z,v,f); r=torch.where(h,torch.rand(h.shape,device=dev),2.); k=min(600,NW*NW); val,i=torch.topk(r.flatten(1),k,dim=1,largest=False); ok=val<1.5; xx=x.permute(0,2,3,1).flatten(1,2); X.append(torch.gather(xx,1,i[...,None].expand(-1,-1,xx.shape[2]))[ok].float().cpu().numpy()); Y.append(((z-b[:,0]).flatten(1).gather(1,i))[ok].cpu().numpy())
X=np.concatenate(X); Y=np.concatenate(Y).astype("f4"); print("rows",X.shape,"rms of the correction",np.sqrt((Y**2).mean()).round(1),round(time.time()-t0),"s",flush=True); S={}; ds=lgb.Dataset(X,np.clip(Y,-4000,4000)/500,free_raw_data=False)
for n,l,o in(("127 L2",127,"l2"),("31 L2",31,"l2"),("127 L1",127,"l1"),("31 L1",31,"l1")): S[n]=lgb.train(dict(objective=o,num_leaves=l,learning_rate=.05,min_data_in_leaf=500,feature_fraction=.8,bagging_fraction=.7,bagging_freq=1,num_threads=7,verbose=-1,seed=0),ds,500); print(n,"trained",round(time.time()-t0),"s",flush=True)
imp=S["127 L2"].feature_importance("gain"); print("gain share",(100*imp/imp.sum()).round(1).tolist())
C0,C1=58,103; blkf=lambda la,lo:np.floor((la+80)/3).astype(int)*1000+np.floor((lo+180)/(3/np.cos(np.radians((np.floor((la+80)/3)+.5)*3-80)))).astype(int)
@torch.no_grad()
def run(xy,step=1):
    n=len(xy); r=.6; a=np.floor((xy[:,1]+80)/r).astype(int); b=np.floor((xy[:,0]+180)/(r/np.cos(np.radians((a+.5)*r-80)))).astype(int); u,inv=np.unique(a.astype(np.int64)*10000+b,return_inverse=True); o=np.argsort(inv,kind="stable"); st=np.r_[0,np.cumsum(np.bincount(inv))]; la=(u//10000+.5)*r-80; lo=(u%10000+.5)*r/np.cos(np.radians(la))-180; T=np.full((len(S),n),np.nan,"f4"); W=np.arange(0,len(u),step)
    for q in range(0,len(W),40):
        w=W[q:q+40]; i,j,ok=D.idx(torch.tensor(np.c_[la[w],lo[w]],dtype=torch.float32,device=dev)); z=torch.where(ok,D.full[i,j],9e4); f=D.f[:,i,j].transpose(0,1).float(); v=z<0; x,bs=inputs(z,v,f); cr=lambda t:t[...,C0:C1,C0:C1]; F_=cr(x).permute(0,2,3,1).reshape(-1,x.shape[1]).float().cpu().numpy(); zz=cr(z); keep=cr(v|((z>0)&(z<8e4))); bb=cr(bs[:,0])
        for m,(nm,g) in enumerate(S.items()):
            p=bb+500*torch.tensor(g.predict(F_,num_threads=7),dtype=torch.float32,device=dev).view(bb.shape); L=gauss(torch.where(keep,zz,p)[:,None],SIG)[:,0].cpu().numpy()
            for h,s in enumerate(w):
                k=o[st[s]:st[s+1]]; f0=np.radians(la[s]); f1=np.radians(xy[k,1]); dl=np.radians(xy[k,0]-lo[s]); cc=np.arccos(np.clip(np.sin(f0)*np.sin(f1)+np.cos(f0)*np.cos(f1)*np.cos(dl),-1,1)); kk=np.where(cc<1e-9,1,cc/np.maximum(np.sin(cc),1e-12))*6371; T[m,k]=map_coordinates(L[h],[kk*(np.cos(f0)*np.sin(f1)-np.sin(f0)*np.cos(f1)*np.cos(dl))/10+80-C0,kk*np.cos(f1)*np.sin(dl)/10+80-C0],order=1,mode="nearest")
    return T
def rep(t,b,E,z):
    z=z&np.isfinite(np.stack(list(E.values()))).all(0); ub,i=np.unique(b[z],return_inverse=True); I=np.random.default_rng(0).integers(0,len(ub),(2000,len(ub))); Q={k:np.bincount(i,e[z]**2) for k,e in E.items()}; print(t,z.sum(),{k:round(float(np.sqrt(v.sum()/z.sum())),1) for k,v in Q.items()})
    for m in S: h=lambda A,C:f"{100*(1-np.sqrt(Q[A].sum()/Q[C].sum())):.1f} {np.quantile(100*(1-np.sqrt(Q[A][I].sum(1)/Q[C][I].sum(1))),(.025,.975)).round(1)}"; print("    ",m,"over mean",h(m,"mean"),"| ours over trees",h("ours",m),flush=True)
xy=np.load("bench/gebco.npy",mmap_mode="r"); d=np.load("bench/dist.npy"); k=np.where((d>=25)&(d<400))[0]; p=np.asarray(xy[k]).astype("f8"); g=abs(p[:,1])<75; k,p=k[g],p[g]; b=blkf(p[:,1],p[:,0]); A=np.isin(b,np.load("data/halfA.npy")); M=np.load("data/mean_pub.npz")["p"]; TT=np.load("data/full_low.npy",mmap_mode="r"); out={}
for n,g,st in(("half A",A,1),("half B",~A,1)):
    T=run(p[g][:,:2],st); kk=k[g]; e=M[kk]-p[g][:,2]; lo=np.asarray(TT[1][kk]); E={"mean":e,"ours":e-lo+TT[0][kk],**{m:e-lo+T[i] for i,m in enumerate(S)}}
    for a,c in((25,50),(50,400),(100,400),(25,400)): rep(f"{n} {a}-{c}",b[g],E,(d[kk]>=a)&(d[kk]<c))
    out[n[-1]]=T; print(round(time.time()-t0),"s")
Z=np.load("data/new26_cells.npz"); K=np.load("data/new26_blind.npy"); la,lo,dd=(Z[q][K].astype("f8") for q in("la","lo","d")); y=np.load("data/blind_y.npz")["y"]; P=np.load("data/blind_pub.npz"); B=np.load("data/blind_low.npy"); z=(y<0)&np.isfinite(P["U"])&(dd>=25); T=run(np.c_[lo,la][z]); e=(P["M"]-y)[z]; E={"mean":e,"ours":e+(B[0]-B[1])[z],**{m:e-B[1][z]+T[i] for i,m in enumerate(S)}}
for a,c in((25,50),(50,400),(25,400)): rep(f"blind {a}-{c}",blkf(la,lo)[z],E,(dd[z]>=a)&(dd[z]<c))
np.savez("data/trees.npz",blind=T,A=out["A"],B=out["B"]); print("TREES DONE",round(time.time()-t0),"s")
