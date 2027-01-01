# kriging of the residuals of the published mean at training soundings. No test depth is read. usage: set part parts. No test depth is read.
import sys,os,time,json
for t in("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[t]="1"
from core import *; from scipy.ndimage import map_coordinates, binary_dilation; import lightgbm as lgb
name,part,K=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); Q=tuple(json.load(open("data/reskrig.json"))); GM=np.load("data/mean_pub.npz")["g"]; near=RAD<=150; T3=np.c_[X[near],Y[near]]; ship=Z["ship"]
if name=="blind": C_=np.load("data/new26_cells.npz"); B_=np.load("data/new26_blind.npy"); kk=np.where(C_["d"][B_]>=25)[0]; xy=np.c_[C_["lo"][B_[kk]],C_["la"][B_[kk]]].astype("f8")
else:
    P=np.load("bench/gebco.npy",mmap_mode="r"); kk=np.unique(np.concatenate([np.load(f"data/bpred{v}_{q}.npy",mmap_mode="r")[:,1] for v in("","2") for q in range(4)]).astype(int)); q=np.asarray(P[kk][:,:2]).astype("f8"); a=np.floor((q[:,1]+80)/3).astype(int); A=np.isin(a*1000+np.floor((q[:,0]+180)/(3/np.cos(np.radians((a+.5)*3-80)))).astype(int),np.load("data/halfA.npy")); d=np.load("bench/dist.npy")[kk]; g=(A&(d>=25)) if name=="A" else ~A; kk=kk[g]; xy=q[g]
r=.6; a=np.floor((xy[:,1]+80)/r).astype(int); b=np.floor((xy[:,0]+180)/(r/np.cos(np.radians((a+.5)*r-80)))).astype(int); u,inv=np.unique(a.astype(np.int64)*10000+b,return_inverse=True); o=np.argsort(inv,kind="stable"); st=np.r_[0,np.cumsum(np.bincount(inv))]; la=(u//10000+.5)*r-80; lo=(u%10000+.5)*r/np.cos(np.radians(la))-180; I=np.arange(0,len(u),3 if name=="A" else 1)[part::K]
if part==0: print(name,len(u),"windows",len(kk),"points",flush=True)
KK=[]; O=[]; t=time.time()
for s in I:
    i,j,ok=window(la[s],lo[s]); h=np.where(ok,ship[i,j],np.nan).astype("f8"); land=h>0; r0=np.where(h<0,np.clip(h-GM[i,j],-3000,3000),np.nan); x,v,m=thin(r0); C=[]
    for u_ in(0,1):
        M=cov(cdist(x,x),Q)+(1e7 if u_ else 0); M[np.diag_indices_from(M)]+=Q[4]/m; g=np.zeros((N,N)); g[near]=((cov(cdist(T3,x),Q)+(1e7 if u_ else 0))@cho_solve(cho_factor(M,lower=True),v))*(~land[near]); C.append(low(g))
    k=o[st[s]:st[s+1]]; f0,f1=np.radians(la[s]),np.radians(xy[k,1]); dl=np.radians(xy[k,0]-lo[s]); cc=np.arccos(np.clip(np.sin(f0)*np.sin(f1)+np.cos(f0)*np.cos(f1)*np.cos(dl),-1,1)); q=np.where(cc<1e-9,1,cc/np.maximum(np.sin(cc),1e-12))*6371; co=np.array([q*(np.cos(f0)*np.sin(f1)-np.sin(f0)*np.cos(f1)*np.cos(dl))/H+c,q*np.cos(f1)*np.sin(dl)/H+c]); KK.append(kk[k]); O.append(np.stack([map_coordinates(x,co,order=1,mode="nearest") for x in C]))
np.savez(f"data/resk_{name}_{part}.npz",k=np.concatenate(KK),v=np.concatenate(O,1).astype("f4")); print(name,part,"done",len(I),"windows",round(time.time()-t),"s",flush=True)
