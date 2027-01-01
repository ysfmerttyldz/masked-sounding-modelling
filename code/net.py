import numpy as np, torch, torch.nn as nn, glob, sys, time
from core import RAD,X,Y,DISC,DS
dev="cuda" if torch.cuda.is_available() else "cpu"; q=RAD<=DISC; QX=torch.tensor(np.c_[X[q],Y[q]]/100,dtype=torch.float32,device=dev)
M=["spline","kriging","in","F0","F1","F2"]; USE=[0,1,2,4,5]
def load(tag):
    R=[np.load(f) for f in sorted(glob.glob(f"data/gen_{tag}_?.npz"))]; d={k:np.concatenate([r[k] for r in R]) for k in R[0].files}; o=np.lexsort((d["D"],d["s"])); return {k:v[o] for k,v in d.items()}
def xyz(S): a,b=np.radians(S[:,0]),np.radians(S[:,1]); return np.c_[np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)]
def tensors(d):
    f=d["f"].copy(); f[:,:5]/=30; f[:,5]=np.log1p(np.nan_to_num(f[:,5],nan=0)/100); a=f[:,6]; na=~np.isfinite(a); f[:,6]=np.where(na,0,np.sqrt(np.maximum(np.nan_to_num(a),0))/6); f[:,7]=np.log1p(f[:,7]/50)
    C=d["C"]; t=d["tok"]; w=np.arange(t.shape[1])[None]<d["nt"][:,None]; res=t[...,2]-t[...,3]; k=np.where(w[:,:32]&(t[:,:32,5]==0),1.,np.nan)
    with np.errstate(all="ignore"): import warnings; warnings.simplefilter("ignore"); st=np.stack([np.nanstd(t[:,:32,2]*k,1),np.nanstd(res[:,:32]*k,1),np.nanmean(res[:,:32]*k,1)],1)/500; st=np.nan_to_num(st)
    dn=np.maximum(np.where(w,np.hypot(t[...,0],t[...,1]),1e4).min(1),10); g=np.c_[np.log(d["D"]/50),np.log(dn/50),st,np.log1p(np.maximum(st[:,:2],0)*5)]
    P=C[:,USE]; ref=P.mean(1,keepdims=True); cf=np.concatenate([(P-ref)/500,np.log1p(abs(P-ref)/50),ref/3000,f,na[:,None]],1).transpose(0,2,1); cf=np.concatenate([cf,np.repeat(g[:,None],cf.shape[1],1)],2)
    r=np.hypot(t[...,0],t[...,1]); m=(np.where(w,t[...,2],np.nan)[:,:32]); m=np.nan_to_num(np.nanmean(m,1))[:,None]
    tk=np.stack([(t[...,2]-m)/500,np.clip(res,-4000,4000)/500,t[...,3]/3000,np.log1p(t[...,4])/3,t[...,5],np.log(np.maximum(r,1)/50)],-1)*w[...,None]
    T=lambda x,ty=torch.float32:torch.tensor(np.asarray(x),dtype=ty,device=dev)
    return dict(cf=T(cf),tk=T(tk),xy=T(t[...,:2]/100),w=T(w,torch.bool),P=T(P),y=T(d["y"]),te=T(d["te"]))
class Gate(nn.Module):
    def __init__(s,n,att):
        super().__init__(); s.att=att; h=64; s.q=nn.Sequential(nn.Linear(n,h),nn.GELU(),nn.Dropout(.1),nn.Linear(h,h),nn.GELU())
        if att:
            s.t=nn.Sequential(nn.Linear(8,h),nn.GELU(),nn.Linear(h,h)); s.enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(h,4,128,.1,batch_first=True,norm_first=True),2,enable_nested_tensor=False); s.pq=nn.Linear(2,h); s.ca=nn.MultiheadAttention(h,4,batch_first=True); s.d=nn.Linear(h,1); nn.init.zeros_(s.d.weight); nn.init.zeros_(s.d.bias)
        s.o=nn.Linear(h,len(USE)); nn.init.zeros_(s.o.weight)
    def forward(s,b,R):
        h=s.q(b["cf"])
        if s.att:
            t=s.enc(s.t(torch.cat([b["tk"],b["xy"]@R],-1)),src_key_padding_mask=~b["w"]); h=h+s.ca(h+s.pq(QX@R)[None].expand(len(h),-1,-1),t,t,key_padding_mask=~b["w"])[0]
        w=s.o(h).softmax(-1); out=(w*b["P"].transpose(1,2)).sum(-1)
        return out+(300*s.d(h)[...,0] if s.att else 0)
def rot(rng):
    a=rng.uniform(0,2*np.pi); f=rng.choice([-1,1]); return torch.tensor([[np.cos(a),-np.sin(a)*f],[np.sin(a),np.cos(a)*f]],dtype=torch.float32,device=dev)
def fit_predict(A,tr,B,te,att,seeds=3,ep=30):
    out=0; mu,sd=A["cf"][tr].mean((0,1)),A["cf"][tr].std((0,1))+1e-3
    norm=lambda b:{**b,"cf":(b["cf"]-mu)/sd}; tr=torch.tensor(tr,device=dev); te=torch.tensor(te,device=dev)
    for sd_ in range(seeds):
        torch.manual_seed(sd_); rng=np.random.default_rng(sd_); m=Gate(A["cf"].shape[2],att).to(dev); o=torch.optim.AdamW(m.parameters(),2e-3 if not att else 1e-3,weight_decay=.01); n=len(tr); S=ep*(n//128); sch=torch.optim.lr_scheduler.OneCycleLR(o,2e-3 if not att else 1e-3,total_steps=S+1)
        for e in range(ep):
            p=tr[torch.randperm(n,device=dev)]
            for i in range(n//128):
                b=norm({k:v[p[i*128:i*128+128]] for k,v in A.items()}); e2=((m(b,rot(rng))-b["y"])**2*b["te"]).sum(1)/b["te"].sum(1); l=(e2+900).sqrt().mean()/100; o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.); o.step(); sch.step()
        m.eval()
        with torch.no_grad(): 
            for r in range(4 if att else 1): R=rot(rng); out=out+torch.cat([m(norm({k:v[j] for k,v in B.items()}),R) for j in te.split(512)])/(4 if att else 1)/seeds
    return out.cpu().numpy()
mse=lambda P,d:((P-d["y"])**2*d["te"]).sum(1)/d["te"].sum(1)
