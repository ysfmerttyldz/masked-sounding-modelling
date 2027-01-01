# share of training windows without any target, by target experiment (same selection as dev5.py)
import numpy as np, torch
from msn import *
S=np.load("data/sites_dev.npy"); fo=np.load("data/fold_old.npy")[:460]; te=np.where(np.isin(fo,(0,1,2)))[0]; D=Data(S[te,:2]); ok=(D.tr<0).cpu().numpy()
la=np.arange(1920)//36; w=np.maximum(1,np.round(36/np.cos(np.radians(la*3-80+1.5)))).astype(int); lab=la[:,None]*10000+np.arange(4320)[None]//w[la*0+np.arange(1920)][:,None]; u,inv=np.unique(lab,return_inverse=True); inv=inv.reshape(lab.shape); n=np.bincount(inv[ok],minlength=len(u))
for how,fr in(("cells",.001),("cells",.005),("cells",.015),("blocks",.015),("blocks",.05),("blocks",.1),("blocks",.25)):
    R=[]
    for sd in(0,1,2):
        g=np.random.default_rng(5+sd)
        if how=="cells": sel=ok&(g.random(ok.shape)<fr)
        else: o=g.permutation(len(u)); c=np.cumsum(n[o])/n.sum(); use=np.zeros(len(u),bool); use[o[:np.searchsorted(c,fr)+1]]=True; sel=ok&use[inv]
        D.tgt=torch.tensor(sel,device=dev); torch.manual_seed(sd); t=torch.cat([D.batch(12,"track")[2].flatten(1).sum(1) for _ in range(50)]).cpu().numpy(); R.append(((t==0).mean()*100,np.median(t[t>0]),t.mean()))
    print(how,fr,"empty %",[round(r[0]) for r in R],"median targets in the others",[int(r[1]) for r in R],"mean targets per window",[round(float(r[2]),1) for r in R],flush=True)
