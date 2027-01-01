from msn import *; import json   # usage: dev4.py name steps key=value ...
name,steps=sys.argv[1],int(sys.argv[2]); kw={k:eval(v) for k,v in (a.split("=",1) for a in sys.argv[3:])}
S=np.load("data/sites_dev.npy"); fo=np.load("data/fold_old.npy")[:460]; te=np.where(np.isin(fo,(0,1,2)))[0]; D=Data(S[te,:2]); D.c=torch.tensor(S[np.setdiff1d(np.arange(len(fo)),te),:2],dtype=torch.float32,device=dev) if kw.pop("sites",False) else D.c; 
if "frac" in kw:   # only a fixed part of the training soundings may be a target; the inputs do not change. frac=(share,"cells" or "blocks")
    fr,how=kw.pop("frac"); part="deg" in kw; bd=kw.pop("deg",3); ok=(D.tr<0).cpu().numpy(); g=np.random.default_rng(5+kw.get("seed",0))
    if how=="cells": sel=ok&(g.random(ok.shape)<fr)
    else:
        la=np.arange(1920)//(12*bd); w=np.maximum(1,np.round(12*bd/np.cos(np.radians(la*bd-80+bd/2)))).astype(int); lab=la[:,None]*10000+np.arange(4320)[None]//w[np.arange(1920)][:,None]; u,inv=np.unique(lab,return_inverse=True); inv=inv.reshape(lab.shape); n=np.bincount(inv[ok],minlength=len(u)); o=g.permutation(len(u)); c=np.cumsum(n[o])/n.sum(); use=np.zeros(len(u),bool); use[o[:np.searchsorted(c,fr)+1]]=True; sel=ok&use[inv]
        if part: last=o[np.searchsorted(c,fr)]; q=np.flatnonzero(ok&(inv==last)); sel.flat[g.permutation(q)[:sel.sum()-round(fr*ok.sum())]]=False   # exact share
    D.tgt=torch.tensor(sel,device=dev); print("targets:",how,bd if how=="blocks" else "","share of training soundings",round(sel.sum()/ok.sum(),4),flush=True)
print("window centres",len(D.c),flush=True); m=train(D,steps,tag=name,**kw); torch.save(m.state_dict(),f"data/msn_{name}.pt")
from collections import defaultdict
R=[np.load(f"data/real_dev_{p}.npz") for p in range(10)]; s=np.concatenate([r["s"] for r in R]).astype(int); y,te_,dist,Dc=[np.concatenate([r[k] for r in R]) for k in("y","te","dist","D")]; mk=np.concatenate([np.load(f"data/mask_dev_{p}.npz")["m"] for p in range(10)]); k=np.where(np.isin(s,te))[0]
V=np.unpackbits(mk[k],axis=1)[:,:161*161].reshape(-1,161,161)[:,:160,:160].astype(bool); P,U=predict(m,D,S[s[k],:2],V,kw.get("sound",True),kw.get("grav",True)); q=(D.R<=50).cpu().numpy(); assert q.sum()==y.shape[1]; w=(te_&(dist>=10))[k]
e=(((P[:,q]-y[k])**2*w).sum(1)/w.sum(1)); np.savez(f"data/dev4_{name}.npz",i=k,e=e,p=P[:,q],u=U[:,q]); d=Dc[k]; B=((0,15),(15,25),(25,50),(50,1e5)); r=[np.sqrt(e[(d>=a)&(d<b)].mean()) for a,b in B]; print("RESULT",name,json.dumps({a:str(b) for a,b in kw.items()}),"".join(f"{x:6.0f}" for x in r),f" geo {np.exp(np.mean(np.log(r))):.1f}",flush=True)
