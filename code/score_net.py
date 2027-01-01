# regional depth of one network at the blind cells and at the public points of half B beyond 25 km. No depth of a test is read here. usage: file name att(0/1)
from msn import *; from scipy.ndimage import map_coordinates; import time
f,name,att=sys.argv[1],sys.argv[2],bool(int(sys.argv[3])); D=Data(); m=Net(28,att=att).to(dev,memory_format=torch.channels_last).eval(); m.load_state_dict(torch.load(f)); t0=time.time()
def run(xy):
    n=len(xy); r=.6; a=np.floor((xy[:,1]+80)/r).astype(int); b=np.floor((xy[:,0]+180)/(r/np.cos(np.radians((a+.5)*r-80)))).astype(int); u,inv=np.unique(a.astype(np.int64)*10000+b,return_inverse=True); o=np.argsort(inv,kind="stable"); st=np.r_[0,np.cumsum(np.bincount(inv))]; la=(u//10000+.5)*r-80; lo=(u%10000+.5)*r/np.cos(np.radians(la))-180; c=np.c_[la,lo]; T=np.full(n,np.nan,"f4"); print(name,len(c),"windows",n,"points",flush=True)
    for q in range(0,len(c),20):
        P=predict(m,D,c[q:q+20],None,B=20)[0]
        for h,s in enumerate(range(q,min(q+20,len(c)))):
            k=o[st[s]:st[s+1]]; f0=np.radians(c[s,0]); f1=np.radians(xy[k,1]); dl=np.radians(xy[k,0]-c[s,1]); cc=np.arccos(np.clip(np.sin(f0)*np.sin(f1)+np.cos(f0)*np.cos(f1)*np.cos(dl),-1,1)); kk=np.where(cc<1e-9,1,cc/np.maximum(np.sin(cc),1e-12))*6371; T[k]=map_coordinates(P[h],[kk*(np.cos(f0)*np.sin(f1)-np.sin(f0)*np.cos(f1)*np.cos(dl))/10+80,kk*np.cos(f1)*np.sin(dl)/10+80],order=1,mode="nearest")
    print(name,"done",round(time.time()-t0),"s",flush=True); return T
Z=np.load("data/new26_cells.npz"); K=np.load("data/new26_blind.npy"); bl=run(np.c_[Z["lo"][K],Z["la"][K]].astype("f8"))
xy=np.load("bench/gebco.npy",mmap_mode="r"); d=np.load("bench/dist.npy"); k=np.where(d>=25)[0]; p=np.asarray(xy[k][:,:2]).astype("f8"); a=np.floor((p[:,1]+80)/3).astype(int); b=a*1000+np.floor((p[:,0]+180)/(3/np.cos(np.radians((a+.5)*3-80)))).astype(int); g=~np.isin(b,np.load("data/halfA.npy"))&(abs(p[:,1])<75); k=k[g]; pu=run(p[g]); np.savez(f"data/score_{name}.npz",blind=bl,k=k,public=pu)
