# frozen network on every test point: overall score. Results are saved per point. usage: full.py [max cells]
from msn import *; from scipy.ndimage import map_coordinates; import time
lim=int(sys.argv[1]) if len(sys.argv)>1 else None; t0=time.time(); D=Data(); xy=np.load("bench/gebco.npy"); n=len(xy); r=.6; a=np.floor((xy[:,1]+80)/r).astype(int); b=np.floor((xy[:,0]+180)/(r/np.cos(np.radians((a+.5)*r-80)))).astype(int); u,inv=np.unique(a.astype(np.int64)*10000+b,return_inverse=True); o=np.argsort(inv,kind="stable"); st=np.r_[0,np.cumsum(np.bincount(inv))]; la=(u//10000+.5)*r-80; lo=(u%10000+.5)*r/np.cos(np.radians(la))-180; c=np.c_[la,lo]; del a,b,inv
use=np.arange(len(c)) if lim is None else np.random.default_rng(0).choice(len(c),lim,replace=False); print(len(c),"cells,",n,"points",flush=True); sio=np.load("data/sio5.npy"); fill=lambda g:torch.tensor(np.where(np.isfinite(g),g,sio),device=dev); G=[fill(np.load("data/mean_pub.npz")["g"]),fill(np.load("data/uon5.npy"))]; m=Net(28).to(dev,memory_format=torch.channels_last).eval(); m.load_state_dict(torch.load("data/msn_final_s0.pt")); T=np.full((3,n),np.nan,"f4"); B=40
for q in range(0,len(use),B):
    cb=c[use[q:q+B]]; P=predict(m,D,cb,None)[0]
    with torch.no_grad(): i,j,ok=D.idx(torch.tensor(cb,dtype=torch.float32,device=dev)); z=torch.where(ok,D.full[i,j],9e4); land=(z>0)&(z<8e4); x=torch.nan_to_num(torch.stack([torch.where(land,z,g[i,j]) for g in G],1).float()); L=gauss(F.pad(x.flatten(0,1)[:,None],(80,)*4,mode="replicate"),SIG)[:,0,80:-80,80:-80].reshape(len(cb),2,160,160).cpu().numpy()
    for h,s in enumerate(use[q:q+B]):
        k=o[st[s]:st[s+1]]; f0=np.radians(c[s,0]); f1=np.radians(xy[k,1]); dl=np.radians(xy[k,0]-c[s,1]); cc=np.arccos(np.clip(np.sin(f0)*np.sin(f1)+np.cos(f0)*np.cos(f1)*np.cos(dl),-1,1)); kk=np.where(cc<1e-9,1,cc/np.maximum(np.sin(cc),1e-12))*6371; co=[kk*(np.cos(f0)*np.sin(f1)-np.sin(f0)*np.cos(f1)*np.cos(dl))/10+80,kk*np.cos(f1)*np.sin(dl)/10+80]
        for e,g in enumerate((P[h],L[h,0],L[h,1])): T[e,k]=map_coordinates(g,co,order=1,mode="nearest")
    if (q//B)%50==0: print(q+len(cb),"cells",round(time.time()-t0),"s",flush=True)
np.save("data/full_low.npy" if lim is None else "data/full_low_tst.npy",T); print("done",round(time.time()-t0),"s",flush=True)
