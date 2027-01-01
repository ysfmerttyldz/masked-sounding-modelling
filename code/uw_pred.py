# regional depth and its predicted uncertainty at far test points (public d>=25 km, blind) with the frozen network
from msn import *; from scipy.ndimage import map_coordinates
xy=np.load("bench/gebco.npy",mmap_mode="r"); q=np.where(np.load("bench/dist.npy")>=25)[0]; A=np.asarray(xy[q])[:,[1,0]]; Z=np.load("data/new26_cells.npz"); K=np.load("data/new26_blind.npy"); X=np.r_[A,np.c_[Z["la"][K],Z["lo"][K]]].astype("f8"); del Z
D=Data(); m=Net(28).to(dev,memory_format=torch.channels_last).eval(); m.load_state_dict(torch.load("data/msn_final_s0.pt")); r=.6; a=np.floor((X[:,0]+80)/r).astype(int); b=np.floor((X[:,1]+180)/(r/np.cos(np.radians((a+.5)*r-80)))).astype(int); u,inv=np.unique(a.astype(np.int64)*10000+b,return_inverse=True); o=np.argsort(inv,kind="stable"); st=np.r_[0,np.cumsum(np.bincount(inv))]; la=(u//10000+.5)*r-80; c=np.c_[la,(u%10000+.5)*r/np.cos(np.radians(la))-180]; R=np.full((2,len(X)),np.nan,"f4"); print(len(c),"cells",len(X),"points",flush=True); t=time.time()
for s0 in range(0,len(c),40):
    G=predict(m,D,c[s0:s0+40],None)
    for h,s in enumerate(range(s0,min(s0+40,len(c)))):
        k=o[st[s]:st[s+1]]; f0=np.radians(c[s,0]); f1=np.radians(X[k,0]); dl=np.radians(X[k,1]-c[s,1]); cc=np.arccos(np.clip(np.sin(f0)*np.sin(f1)+np.cos(f0)*np.cos(f1)*np.cos(dl),-1,1)); kk=np.where(cc<1e-9,1,cc/np.maximum(np.sin(cc),1e-12))*6371; co=[kk*(np.cos(f0)*np.sin(f1)-np.sin(f0)*np.cos(f1)*np.cos(dl))/10+80,kk*np.cos(f1)*np.sin(dl)/10+80]
        for e in(0,1): R[e,k]=map_coordinates(G[e][h],co,order=1,mode="nearest")
    if (s0//40)%40==0: print(s0,round(time.time()-t),"s",flush=True)
np.savez("data/uw.npz",q=q,R=R,n=len(q)); print("done",round(time.time()-t),"s")
