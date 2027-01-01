# regional depths at the new cells; no measured depth is used. frozen network with both filtered maps, and the plain U-Nets
from msn import *; from scipy.ndimage import map_coordinates; import netCDF4 as nc
Z=np.load("data/pang_cells.npz"); w=Z["d"]>=10; la0,lo0=Z["la"][w],Z["lo"][w]; xy=np.c_[lo0,la0]; n=len(xy); D=Data(); r=.6; a=np.floor((xy[:,1]+80)/r).astype(int); b=np.floor((xy[:,0]+180)/(r/np.cos(np.radians((a+.5)*r-80)))).astype(int); u,inv=np.unique(a.astype(np.int64)*10000+b,return_inverse=True); o=np.argsort(inv,kind="stable"); st=np.r_[0,np.cumsum(np.bincount(inv))]; la=(u//10000+.5)*r-80; lo=(u%10000+.5)*r/np.cos(np.radians(la))-180; c=np.c_[la,lo]; print(len(c),"windows",n,"cells",flush=True)
sio=np.load("data/sio5.npy"); fill=lambda g:torch.tensor(np.where(np.isfinite(g),g,sio),device=dev); G=[fill(np.load("data/mean_pub.npz")["g"]),fill(np.load("data/uon5.npy"))]; T={}
for name,f,att in(("ours","data/msn_final_s0.pt",True),("simple0","data/msn_fsimple_0.pt",False),("simple1","data/msn_fsimple_1.pt",False)):
    m=Net(28,att=att).to(dev,memory_format=torch.channels_last).eval(); m.load_state_dict(torch.load(f)); first=name=="ours"; T[name]=np.full(n,np.nan)
    if first: T["Mlow"]=np.full(n,np.nan); T["Ulow"]=np.full(n,np.nan)
    for q in range(0,len(c),20):
        cb=c[q:q+20]; P=predict(m,D,cb,None,B=20)[0]
        if first:
            with torch.no_grad(): i,j,ok=D.idx(torch.tensor(cb,dtype=torch.float32,device=dev)); z=torch.where(ok,D.full[i,j],9e4); land=(z>0)&(z<8e4); x=torch.nan_to_num(torch.stack([torch.where(land,z,g[i,j]) for g in G],1).float()); L=gauss(F.pad(x.flatten(0,1)[:,None],(80,)*4,mode="replicate"),SIG)[:,0,80:-80,80:-80].reshape(len(cb),2,160,160).cpu().numpy()
        for h,s in enumerate(range(q,q+len(cb))):
            k=o[st[s]:st[s+1]]; f0=np.radians(c[s,0]); f1=np.radians(xy[k,1]); dl=np.radians(xy[k,0]-c[s,1]); cc=np.arccos(np.clip(np.sin(f0)*np.sin(f1)+np.cos(f0)*np.cos(f1)*np.cos(dl),-1,1)); kk=np.where(cc<1e-9,1,cc/np.maximum(np.sin(cc),1e-12))*6371; co=[kk*(np.cos(f0)*np.sin(f1)-np.sin(f0)*np.cos(f1)*np.cos(dl))/10+80,kk*np.cos(f1)*np.sin(dl)/10+80]
            for nm,g in ((name,P[h]),)+((("Mlow",L[h,0]),("Ulow",L[h,1])) if first else ()): T[nm][k]=map_coordinates(g,co,order=1,mode="nearest")
def at(f):
    D=nc.Dataset(f); v=D[[k for k in D.variables if D[k].ndim==2][0]]; A=np.asarray(D[[k for k in D.variables if k in("lat","y","latitude")][0]][:]); O=np.asarray(D[[k for k in D.variables if k in("lon","x","longitude")][0]][:]); nr=lambda a,q:np.searchsorted((a[1:]+a[:-1])/2,q); I,J=nr(A,la0),nr(O,lo0); p=np.full(n,np.nan)
    for a in range(0,len(A),600): k=(I>=a)&(I<a+600); p[k]=np.ma.filled(v[a:a+600],np.nan)[I[k]-a,J[k]] if k.any() else p[k]
    return p
np.savez("data/pang_pred.npz",M=at("bench/MEAN.nc"),U=at("bench/UON_DNN.nc"),**T); print("done",{k:round(float(np.isfinite(v).mean()),3) for k,v in T.items()})
