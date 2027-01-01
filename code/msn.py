# masked sounding network: predicts hidden soundings from visible ones, gravity and geology
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, glob, sys, time, math
dev="cuda"; NW=160; H=10.; SIG=135*math.sqrt(math.log(2)/2)/math.pi/H; torch.backends.cudnn.benchmark=True; torch.backends.cuda.matmul.allow_tf32=True
xyz=lambda S:np.c_[np.cos(np.radians(S[:,0]))*np.cos(np.radians(S[:,1])),np.cos(np.radians(S[:,0]))*np.sin(np.radians(S[:,1])),np.sin(np.radians(S[:,0]))]
class Data:
    def __init__(s,excl=None,km=600):   # excl: centres; no sounding within km of them is ever used in training
        Z=np.load("data/g5.npz"); W=np.load("data/swot5.npz"); ship=Z["ship"]; na=~np.isfinite(Z["age"]); T=lambda a:torch.tensor(a,dtype=torch.float16,device=dev)
        f=[W["sg"]/35,W["sv"]/22,Z["g25"]/25,Z["g50"]/25,Z["g100"]/20,Z["g200"]/18,Z["g400"]/15,np.log1p(np.nan_to_num(Z["sed"])/200)-1,~np.isfinite(Z["sed"]),np.where(na,0,np.sqrt(np.maximum(np.nan_to_num(Z["age"]),0))/6),na,np.log1p(Z["coast"]/50)-2]
        s.f=torch.stack([T(np.nan_to_num(np.asarray(a,"f4"))) for a in f]); s.full=torch.tensor(np.nan_to_num(ship,nan=9e4),device=dev); tr=ship.copy(); LA=-80+(np.arange(1920)+.5)/12; LO=-180+(np.arange(4320)+.5)/12
        if excl is not None:
            I,J=np.where(ship<0); V=xyz(np.c_[LA[I],LO[J]]); bad=np.zeros(len(I),bool); X=torch.tensor(xyz(excl),dtype=torch.float32,device=dev).T
            for a in range(0,len(I),500000): bad[a:a+500000]=((torch.tensor(V[a:a+500000],dtype=torch.float32,device=dev)@X).amax(1)>math.cos(km/6371)).cpu().numpy()
            tr[I[bad],J[bad]]=np.nan; print("training soundings kept",round(1-bad.mean(),3),flush=True)
        s.tr=torch.tensor(np.nan_to_num(tr,nan=9e4),device=dev); I,J=np.where(tr<0); p=np.cos(np.radians(LA[I])); k=np.random.default_rng(0).choice(len(I),1500000,p=p/p.sum()); s.c=torch.tensor(np.c_[LA[I[k]],LO[J[k]]],dtype=torch.float32,device=dev); D=np.load("data/donors.npy"); s.d=torch.tensor(D[:,:2],dtype=torch.float32,device=dev)
        x=(torch.arange(NW,device=dev)-80)*H; s.Y,s.X=torch.meshgrid(x,x,indexing="ij"); s.R=torch.hypot(s.X,s.Y)
    def idx(s,c,ang=None,flip=None):   # windows around c (lat, lon), turned by ang
        X,Y=s.X[None],s.Y[None]; 
        if ang is not None: ca,sa=torch.cos(ang)[:,None,None],torch.sin(ang)[:,None,None]; X,Y=(X*flip[:,None,None])*ca-Y*sa,(X*flip[:,None,None])*sa+Y*ca
        r=(torch.hypot(X,Y)/6371).double(); az=torch.atan2(X,Y).double(); p=torch.deg2rad(c[:,0].double())[:,None,None]; la=torch.asin((torch.sin(p)*torch.cos(r)+torch.cos(p)*torch.sin(r)*torch.cos(az)).clamp(-1,1))
        lo=torch.deg2rad(c[:,1].double())[:,None,None]+torch.atan2(torch.sin(az)*torch.sin(r)*torch.cos(p),torch.cos(r)-torch.sin(p)*torch.sin(la)); i=torch.floor((torch.rad2deg(la)+80)*12).long(); j=torch.floor((torch.rad2deg(lo)+180)*12).long()%4320; return i.clamp(0,1919),j,(i>=0)&(i<1920)
    def batch(s,B,mask="track"):
        c=s.c[torch.randint(len(s.c),(B,),device=dev)]; c=torch.stack([(c[:,0]+4*(torch.rand(B,device=dev)-.5)).clamp(-78,78),c[:,1]],1); ang=torch.rand(B,device=dev)*2*math.pi; fl=torch.where(torch.rand(B,device=dev)<.5,-1.,1.)
        i,j,ok=s.idx(c,ang,fl); z=torch.where(ok,s.tr[i,j],9e4); f=s.f[:,i,j].transpose(0,1).float(); known=z<0
        if mask in("track","nohole","center"): d=s.d[torch.randint(len(s.d),(B,),device=dev)]; a2=torch.rand(B,device=dev)*2*math.pi; i2,j2,o2=s.idx(d,a2,torch.where(torch.rand(B,device=dev)<.5,-1.,1.)); keep=(s.full[i2,j2]<0)&o2
        elif mask=="random": keep=torch.rand(B,NW,NW,device=dev)<torch.exp(-torch.rand(B,1,1,device=dev)*5)*.6
        hole=torch.rand(B,device=dev)<(0. if mask=="nohole" else .35); rad=torch.exp(torch.rand(B,device=dev)*math.log(12)+math.log(40)); keep=keep&~(hole[:,None,None]&(s.R[None]<rad[:,None,None]))
        return z,known&keep,known&~keep&((s.R[None]<=50) if mask=="center" else True)&(s.tgt[i,j] if hasattr(s,"tgt") else True),f
def gauss(x,sig):
    r=int(3.5*sig)+1; k=torch.exp(-torch.arange(-r,r+1,device=x.device,dtype=x.dtype)**2/(2*sig*sig)); k=k/k.sum(); n=x.shape[1]; return F.conv2d(F.conv2d(x,k.view(1,1,1,-1).expand(n,1,1,-1),padding=(0,r),groups=n),k.view(1,1,-1,1).expand(n,1,-1,1),padding=(r,0),groups=n)
def gfast(x,sig):   # wide filters on a coarser grid
    f=8 if sig>=20 else 4 if sig>=10 else 2 if sig>=5 else 1
    return gauss(x,sig) if f==1 else F.interpolate(gauss(F.avg_pool2d(x,f),sig/f),scale_factor=f,mode="bilinear",align_corners=False)
SC=(40.,20.,10.,5.,2.5,1.2)
def inputs(z,vis,f,soundings=True,gravity=True):   # interpolation of the visible soundings from wide to narrow scales
    v=vis.float()[:,None]; zz=torch.where(vis,z,0.)[:,None]; mean=zz.sum((2,3),keepdim=True)/v.sum((2,3),keepdim=True).clamp(min=1); mean=torch.where(v.sum((2,3),keepdim=True)>0,mean,torch.full_like(mean,-4000.)); base=mean.expand(-1,-1,NW,NW); L=[]
    for sg in SC: g=gfast(torch.cat([(zz-base*v)/1000,v],1),sg); w=g[:,1:]; base=base+1000*g[:,:1]/(w+2e-3); L+= [torch.log10(w+1e-4)/2+1,base]
    land=(z>0)&(z<8e4); B=torch.cat(L[1::2],1); d=torch.cat(L[0::2],1); dif=(B[:,1:]-B[:,:-1])/500
    if not soundings: base=torch.full_like(base,-4000.); B=torch.zeros_like(B)-4000; d,dif=d*0,dif*0; zz=zz*0; v=v*0
    if not gravity: f=f.clone(); f[:,:7]=0
    if gravity=="noswot": f=f.clone(); f[:,:2]=0
    return torch.cat([(base+4000)/2000,dif,d,v,torch.where(v>0,(zz-base)/500,0.),land.float()[:,None],torch.where(land,z,0.)[:,None]/1000,f],1),base
class Res(nn.Module):
    def __init__(s,a,b): super().__init__(); s.n1=nn.GroupNorm(8,a); s.c1=nn.Conv2d(a,b,3,padding=1); s.n2=nn.GroupNorm(8,b); s.c2=nn.Conv2d(b,b,3,padding=1); s.k=nn.Conv2d(a,b,1) if a!=b else nn.Identity(); nn.init.zeros_(s.c2.weight); nn.init.zeros_(s.c2.bias)
    def forward(s,x): return s.k(x)+s.c2(F.gelu(s.n2(s.c1(F.gelu(s.n1(x))))))
class Net(nn.Module):
    def __init__(s,n,w=(48,96,160,256),att=True):
        super().__init__(); s.i=nn.Conv2d(n,w[0],3,padding=1); s.dn=nn.ModuleList([nn.Sequential(Res(w[k],w[k]),Res(w[k],w[k])) for k in range(4)]); s.ds=nn.ModuleList([nn.Conv2d(w[k],w[k+1],2,2) for k in range(3)]); s.att=att
        if att: s.pos=nn.Parameter(torch.zeros(1,400,w[3])); s.tr=nn.TransformerEncoder(nn.TransformerEncoderLayer(w[3],8,512,.1,"gelu",batch_first=True,norm_first=True),3,enable_nested_tensor=False)
        s.us=nn.ModuleList([nn.Conv2d(w[k+1],w[k],1) for k in range(3)]); s.up=nn.ModuleList([Res(2*w[k],w[k]) for k in range(3)]); s.o=nn.Sequential(nn.GroupNorm(8,w[0]),nn.GELU(),nn.Dropout2d(.05),nn.Conv2d(w[0],2,3,padding=1)); nn.init.zeros_(s.o[-1].weight); nn.init.zeros_(s.o[-1].bias)
    def forward(s,x):
        h=s.i(x); S=[]
        for k in range(3): h=s.dn[k](h); S.append(h); h=s.ds[k](h)
        h=s.dn[3](h)
        if s.att: b,c,a,d=h.shape; h=(s.tr(h.flatten(2).transpose(1,2)+s.pos)).transpose(1,2).reshape(b,c,a,d)
        for k in(2,1,0): h=s.up[k](torch.cat([s.us[k](F.interpolate(h,scale_factor=2,mode="nearest")),S[k]],1))
        return s.o(h).float()
def loss_fn(o,base,z,hid,reg=True):
    p=base[:,0]+500*o[:,0]; e=torch.where(hid,(p-z),0.)/100; m=hid.float(); pt=(torch.sqrt(e*e+.25)*m).sum()/m.sum().clamp(min=1); L=.3*pt
    if reg: g=gauss(torch.stack([e,m],1),SIG); w=g[:,1]; er=g[:,0]/(w+.02); k=(w>.1).float()*(w.clamp(max=.5)); lv=o[:,1].clamp(-4,5); E2=er*er; L=L+(k*(torch.sqrt(E2+.05)+.15*(E2.detach()*torch.exp(-lv)+lv))).sum()/k.sum().clamp(min=1)
    return L
def train(D,steps,B=20,mask="track",reg=True,sound=True,grav=True,att=True,seed=0,lr=6e-4,log=1000,tag="",init=None):
    torch.manual_seed(seed); z,v,h,f=D.batch(2,mask); m=Net(inputs(z,v,f)[0].shape[1],att=att).to(dev,memory_format=torch.channels_last)
    if init: m.load_state_dict(torch.load(init))
    em={k:p.detach().clone() for k,p in m.state_dict().items()}; opt=torch.optim.AdamW(m.parameters(),lr,weight_decay=.02,fused=True); sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,total_steps=steps+1,pct_start=.1); t=time.time(); run=0; m.train()
    for it in range(steps):
        with torch.no_grad(): z,v,h,f=D.batch(B,mask); x,b=inputs(z,v,f,sound,grav)
        with torch.autocast("cuda",torch.bfloat16): o=m(x.contiguous(memory_format=torch.channels_last))
        l=loss_fn(o,b,z,h,reg); opt.zero_grad(set_to_none=True); l.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step(); sch.step()
        with torch.no_grad(): d=.999 if init else min(.999,(it+1)/(it+10)); ks=m.state_dict(); [em[k].lerp_(ks[k],1-d) if em[k].is_floating_point() else None for k in em]
        run+=l.detach()
        if (it+1)%log==0: print(tag,it+1,f"loss {run.item()/log:.3f}  {time.time()-t:.0f} s",flush=True); run=0
    m.load_state_dict(em); return m.eval()
@torch.no_grad()
def predict(m,D,c,vis,sound=True,grav=True,B=40,tta=True,src=None):   # regional depth and its uncertainty, for given visible soundings
    P=[];U=[]; ship=D.full if src is None else src
    for a in range(0,len(c),B):
        i,j,ok=D.idx(torch.tensor(c[a:a+B],dtype=torch.float32,device=dev)); z=torch.where(ok,ship[i,j],9e4); f=D.f[:,i,j].transpose(0,1).float(); v=(z<0) if vis is None else torch.tensor(vis[a:a+B],device=dev)&(z<0); out=0; lv=0; n=0
        for r in range(4 if tta else 1):
            T_=lambda q,r=r:torch.rot90(q,r,(-2,-1)); x,b=inputs(T_(z),T_(v),T_(f),sound,grav)
            with torch.autocast("cuda",torch.bfloat16): o=m(x.contiguous(memory_format=torch.channels_last))
            p=torch.rot90(b[:,0]+500*o[:,0],-r,(-2,-1)); out=out+p; lv=lv+torch.rot90(o[:,1],-r,(-2,-1)); n+=1
        p=out/n; land=(z>0)&(z<8e4); fld=torch.where(v|land,z,p); pad=lambda q:F.pad(q[:,None],(80,)*4,mode="replicate"); lo=gauss(pad(fld),SIG)[:,0,80:-80,80:-80]; P.append(lo.cpu().numpy()); U.append((50*torch.exp(lv/n/2)*2).cpu().numpy())
    return np.concatenate(P),np.concatenate(U)

@torch.no_grad()
def predict_both(m,D,c,vis,sound=True,grav=True,B=40,tta=True,src=None):   # regional depth and its uncertainty, for given visible soundings
    P=[];P2=[];U=[]; ship=D.full if src is None else src
    for a in range(0,len(c),B):
        i,j,ok=D.idx(torch.tensor(c[a:a+B],dtype=torch.float32,device=dev)); z=torch.where(ok,ship[i,j],9e4); f=D.f[:,i,j].transpose(0,1).float(); v=(z<0) if vis is None else torch.tensor(vis[a:a+B],device=dev)&(z<0); out=0; lv=0; n=0
        for r in range(4 if tta else 1):
            T_=lambda q,r=r:torch.rot90(q,r,(-2,-1)); x,b=inputs(T_(z),T_(v),T_(f),sound,grav)
            with torch.autocast("cuda",torch.bfloat16): o=m(x.contiguous(memory_format=torch.channels_last))
            p=torch.rot90(b[:,0]+500*o[:,0],-r,(-2,-1)); out=out+p; lv=lv+torch.rot90(o[:,1],-r,(-2,-1)); n+=1
        p=out/n; land=(z>0)&(z<8e4); fld=torch.where(land,z,p); pad=lambda q:F.pad(q[:,None],(80,)*4,mode="replicate"); lo=gauss(pad(fld),SIG)[:,0,80:-80,80:-80]; P.append(lo.cpu().numpy()); P2.append(gauss(pad(torch.where(v|land,z,p)),SIG)[:,0,80:-80,80:-80].cpu().numpy()); U.append((50*torch.exp(lv/n/2)*2).cpu().numpy())
    return np.concatenate(P2),np.concatenate(P),np.concatenate(U)
