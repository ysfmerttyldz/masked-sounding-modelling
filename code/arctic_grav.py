# networks of 2,000 steps with and without sediment and crustal age, north of 75 N and elsewhere, beyond 50 km (public test, after opening)
import msn; from msn import *; from scipy.ndimage import map_coordinates; import os
xy=np.load("bench/gebco.npy",mmap_mode="r"); d=np.load("bench/dist.npy"); k=np.where((d>=50)&(xy[:,2]<0))[0]; p=np.asarray(xy[k]).astype("f8"); M=np.load("data/mean_pub.npz")["p"][k]; TL=np.load("data/full_low.npy",mmap_mode="r")[:,k]; ok=np.isfinite(M)&np.isfinite(np.asarray(TL)).all(0); k,p,M=k[ok],p[ok],M[ok]; TL=np.asarray(TL)[:,ok]
north=p[:,1]>=75; south=abs(p[:,1])<75; r=.6; a=np.floor((p[:,1]+80)/r).astype(int); b=np.floor((p[:,0]+180)/(r/np.cos(np.radians((a+.5)*r-80)))).astype(int); u,inv=np.unique(a.astype(np.int64)*10000+b,return_inverse=True); la=(u//10000+.5)*r-80; lo=(u%10000+.5)*r/np.cos(np.radians(la))-180
g=np.random.default_rng(0); el=np.where(abs(la)<75)[0]; use=np.sort(np.r_[np.where(la>=75)[0],g.choice(el,min(400,len(el)),replace=False)]); D=Data(); orig=msn.inputs; E={}
def run(f,geo):
    m=Net(28).to(dev,memory_format=torch.channels_last).eval(); m.load_state_dict(torch.load(f)); F0=D.f.clone()
    if not geo: D.f[7:11]=0
    T=np.full(len(k),np.nan); c=np.c_[la,lo][use]
    for q in range(0,len(c),20):
        P=predict(m,D,c[q:q+20],None,B=20)[0]
        for h,s in enumerate(use[q:q+20]):
            z=np.where(inv==s)[0]; f0=np.radians(la[s]); f1=np.radians(p[z,1]); dl=np.radians(p[z,0]-lo[s]); cc=np.arccos(np.clip(np.sin(f0)*np.sin(f1)+np.cos(f0)*np.cos(f1)*np.cos(dl),-1,1)); kk=np.where(cc<1e-9,1,cc/np.maximum(np.sin(cc),1e-12))*6371; T[z]=map_coordinates(P[h],[kk*(np.cos(f0)*np.sin(f1)-np.sin(f0)*np.cos(f1)*np.cos(dl))/10+80,kk*np.cos(f1)*np.sin(dl)/10+80],order=1,mode="nearest")
    D.f=F0; return T
NG={"no SWOT":("data/msn_a_noswot.pt","noswot"),"no gravity":("data/msn_a_nogravity.pt",False)}
for n,f,geo in(("full 0","data/msn_a_full.pt",1),("full 1","data/msn_a_full1.pt",1),("no SWOT","data/msn_a_noswot.pt",1),("no gravity","data/msn_a_nogravity.pt",1)):
    orig2=msn.inputs; GV=NG.get(n,(0,True))[1]; msn.inputs=(lambda z,v,f_,soundings=True,gravity=True:orig2(z,v,f_,soundings,GV)); globals()["inputs"]=msn.inputs
    if os.path.exists(f): E[n]=M-TL[1]+run(f,geo)-p[:,2]; msn.inputs=orig2; print(n,"done",flush=True)
E["mean of five"]=M-p[:,2]; E["main network"]=M-TL[1]+TL[0]-p[:,2]; bl=np.floor((p[:,1]+80)/3).astype(int)*1000+np.floor((p[:,0]+180)/(3/np.cos(np.radians((np.floor((p[:,1]+80)/3)+.5)*3-80)))).astype(int); fin=np.isfinite(np.stack(list(E.values()))).all(0)
for t,z in(("north of 75 N",north&fin),("below 75, sample",south&fin)):
    ub,bi=np.unique(bl[z],return_inverse=True); I=np.random.default_rng(0).integers(0,len(ub),(4000,len(ub))); S={n:np.bincount(bi,e[z]**2) for n,e in E.items()}; print(t,z.sum(),"points",len(ub),"blocks",{n:round(float(np.sqrt(s.sum()/z.sum()))) for n,s in S.items()})
    if "no geology 1" in S: c=np.bincount(bi)[I].sum(1); q=lambda n:np.sqrt(S[n][I].sum(1)/c); w=(q("no geology 0")+q("no geology 1")-q("full 0")-q("full 1"))/2; print("   without minus with geology",round(float(w.mean()),1),np.quantile(w,(.025,.975)).round(1))
np.savez("data/arctic_grav.npz",k=k,**{n.replace(" ","_"):v for n,v in E.items()})
from core import window,spline,low; from core import Z as Z5
Ts=np.full(len(k),np.nan)
for s in use:
    i,j,o=window(la[s],lo[s]); h=np.where(o,Z5["ship"][i,j],np.nan).astype("f8"); h[h>0]=np.nan if (h<0).sum()>30 else 0
    if np.isfinite(h).sum()<10: continue
    P=low(spline(h)); z=np.where(inv==s)[0]; f0=np.radians(la[s]); f1=np.radians(p[z,1]); dl=np.radians(p[z,0]-lo[s]); cc=np.arccos(np.clip(np.sin(f0)*np.sin(f1)+np.cos(f0)*np.cos(f1)*np.cos(dl),-1,1)); kk=np.where(cc<1e-9,1,cc/np.maximum(np.sin(cc),1e-12))*6371; Ts[z]=map_coordinates(P,[kk*(np.cos(f0)*np.sin(f1)-np.sin(f0)*np.cos(f1)*np.cos(dl))/10+80,kk*np.cos(f1)*np.sin(dl)/10+80],order=1,mode="nearest")
E["spline"]=M-TL[1]+Ts-p[:,2]; fin=np.isfinite(np.stack(list(E.values()))).all(0)
for t,z in(("north of 75 N",north&fin),("below 75, sample",south&fin)): print("with spline",t,z.sum(),{n:(round(float(np.sqrt((e[z]**2).mean()))),"bias",round(float(e[z].mean()))) for n,e in E.items()})
z=north&fin&(p[:,0]<-120)&(p[:,0]>-160); print("Canada Basin 160-120W",z.sum(),{n:(round(float(np.sqrt((e[z]**2).mean()))),"bias",round(float(e[z].mean()))) for n,e in E.items()})
