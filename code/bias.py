# simple baseline: only a smooth bias of the published mean is removed (residuals at training soundings, normalized Gaussian). Width chosen on half A.
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
s=np.load("data/g5.npz")["ship"].astype("f8"); g=np.load("data/mean_pub.npz")["g"].astype("f8"); ok=np.isfinite(s)&(s<0)&np.isfinite(g); r=np.where(ok,np.clip(s-g,-3000,3000),0.); print("residual at training cells: rms",r[ok].std().round(1),"mean",r[ok].mean().round(1),flush=True)
L=-80+(np.arange(1920)+.5)/12; dy=6371*np.pi/180/12; F=np.fft.rfftfreq(4320); cs=np.cos(np.radians(L))
def sm(z,S): z=gaussian_filter1d(z,S/dy,axis=0,mode="constant",truncate=3); return np.fft.irfft(np.fft.rfft(z,axis=1)*np.exp(-2*(np.pi*F[None]*(S/dy/cs)[:,None])**2),4320,axis=1)
W=(25.3,60,120,200,300,500); B={}
for S in W: a=ok*cs[:,None]; n=sm(a,S); B[S]=np.where(n>1e-6,sm(r*a,S)/np.maximum(n,1e-9),0).astype("f4")
at=lambda S,la,lo:map_coordinates(np.pad(B[S],((0,0),(1,1)),mode="wrap"),[(la+80)*12-.5,(lo+180)*12+.5],order=1,mode="nearest")
blk=lambda la,lo:np.floor((la+80)/3).astype(int)*1000+np.floor((lo+180)/(3/np.cos(np.radians((np.floor((la+80)/3)+.5)*3-80)))).astype(int)
def rep(n,E,b,d,R):
    for a,c in R:
        z=(d>=a)&(d<c)&np.isfinite(np.stack(list(E.values()))).all(0); ub,i=np.unique(b[z],return_inverse=True); I=np.random.default_rng(0).integers(0,len(ub),(2000,len(ub))); Q={k:np.bincount(i,e[z]**2) for k,e in E.items()}
        print(n,a,c,z.sum(),{k:round(float(np.sqrt(v.sum()/z.sum())),1) for k,v in Q.items()},flush=True)
        for S in W: h=lambda A,C:f"{100*(1-np.sqrt(Q[A].sum()/Q[C].sum())):.1f} {np.quantile(100*(1-np.sqrt(Q[A][I].sum(1)/Q[C][I].sum(1))),(.025,.975)).round(1)}"; print("    ",S,"over mean",h(S,"mean"),"| ours over it",h("ours",S))
xy=np.load("bench/gebco.npy",mmap_mode="r"); d=np.load("bench/dist.npy"); k=np.where(d>=10)[0]; la,lo,y=np.asarray(xy[k,1]).astype("f8"),np.asarray(xy[k,0]).astype("f8"),np.asarray(xy[k,2]).astype("f8"); q=abs(la)<75; k,la,lo,y=k[q],la[q],lo[q],y[q]; M=np.load("data/mean_pub.npz")["p"][k].astype("f8"); T=np.load("data/full_low.npy")[:,k]; b=blk(la,lo); A=np.isin(b,np.load("data/halfA.npy")); E={"mean":M-y,"ours":M-T[1]+T[0]-y,**{S:M+at(S,la,lo)-y for S in W}}
rep("half A",{a:v[A] for a,v in E.items()},b[A],d[k][A],((25,400),)); rep("half B",{a:v[~A] for a,v in E.items()},b[~A],d[k][~A],((10,25),(25,400),(50,400)))
Z=np.load("data/new26_cells.npz"); K=np.load("data/new26_blind.npy"); la,lo,d=(Z[q][K].astype("f8") for q in("la","lo","d")); y=np.load("data/blind_y.npz")["y"]; P=np.load("data/blind_pub.npz"); T=np.load("data/blind_low.npy"); o=(y<0)&np.isfinite(P["U"]); E={"mean":P["M"]-y,"ours":P["M"]-T[1]+T[0]-y,**{S:P["M"]+at(S,la,lo)-y for S in W}}; rep("blind",{a:v[o] for a,v in E.items()},blk(la,lo)[o],d[o],((25,400),(50,400)))
