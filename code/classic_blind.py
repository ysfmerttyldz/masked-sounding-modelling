# spline and kriging at the blind points; no depth of the blind test is read here
import sys,os,time
for t in("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[t]="1"
from core import *; from scipy.ndimage import map_coordinates
part,K=int(sys.argv[1]),int(sys.argv[2]); lim=int(sys.argv[3]) if len(sys.argv)>3 else None; src=open("gen.py").read(); exec(src[src.index("QS="):src.index("idx=")])
W=np.load("data/new26_cells.npz"); kk_=np.load("data/new26_blind.npy"); xy=np.c_[W["lo"][kk_],W["la"][kk_]].astype("f8"); n=len(xy); r=.6; a=np.floor((xy[:,1]+80)/r).astype(int); b=np.floor((xy[:,0]+180)/(r/np.cos(np.radians((a+.5)*r-80)))).astype(int); u,inv=np.unique(a.astype(np.int64)*10000+b,return_inverse=True); o=np.argsort(inv,kind="stable"); st=np.r_[0,np.cumsum(np.bincount(inv))]; la=(u//10000+.5)*r-80; lo=(u%10000+.5)*r/np.cos(np.radians(la))-180
if part==0: print(len(u),"windows",flush=True)
ship=Z["ship"]; I=np.arange(part,len(u),K)[:lim]; KK=[]; O=[]; t=time.time()
for s in I:
    i,j,ok=window(la[s],lo[s]); h=np.where(ok,ship[i,j],np.nan).astype("f8"); land=h>0
    g=np.zeros((N,N)); g[near]=krige(h,QS,T3,True); C=[low(spline(h)),low(g)]
    k=o[st[s]:st[s+1]]; f0,f1=np.radians(la[s]),np.radians(xy[k,1]); dl=np.radians(xy[k,0]-lo[s]); cc=np.arccos(np.clip(np.sin(f0)*np.sin(f1)+np.cos(f0)*np.cos(f1)*np.cos(dl),-1,1)); q=np.where(cc<1e-9,1,cc/np.maximum(np.sin(cc),1e-12))*6371
    co=np.array([q*(np.cos(f0)*np.sin(f1)-np.sin(f0)*np.cos(f1)*np.cos(dl))/H+c,q*np.cos(f1)*np.sin(dl)/H+c]); KK.append(k); O.append(np.stack([map_coordinates(x,co,order=1,mode="nearest") for x in C]))
if lim: print(part,"seconds per window",(time.time()-t)/len(I),"example",O[0][:,:2].round(),flush=True)
else: np.savez(f"data/classic_blind_{part}.npz",k=np.concatenate(KK),v=np.concatenate(O,1)); print("done",part,round(time.time()-t),flush=True)
