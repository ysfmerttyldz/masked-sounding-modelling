import numpy as np
S=np.load("data/sites_dev.npy"); a=np.nan_to_num(np.load("data/g5.npz")["ship"],nan=9e4)<0; print("sounding cells",a.sum())
for bd in(1,3,10):
    la=np.arange(1920)//(12*bd); w=np.maximum(1,np.round(12*bd/np.cos(np.radians(la*bd-80+bd/2)))).astype(int); lab=la[:,None]*10000+np.arange(4320)[None]//w[:,None]; u,inv=np.unique(lab,return_inverse=True); inv=inv.reshape(lab.shape); n=np.bincount(inv[a],minlength=len(u))
    if bd==3: l3=(np.arange(1920)//36)[:,None]*10000+np.arange(4320)[None]//np.maximum(1,np.round(36/np.cos(np.radians((np.arange(1920)//36)*3-78.5)))).astype(int)[:,None]; print("3 degree labels identical to before:",(l3==lab).all())
    for s in(0,1,2): g=np.random.default_rng(5+s); o=g.permutation(len(u)); c=np.cumsum(n[o])/n.sum(); k=np.searchsorted(c,.05)+1; print(bd,"deg seed",s,"blocks with soundings",(n[o[:k]]>0).sum(),"share",round(c[k-1],4))
