# are far cells harder because of the distance or because of where they lie? regional error of the mean of five models, matched cells
import numpy as np
xy=np.load("bench/gebco.npy"); d=np.load("bench/dist.npy"); M=np.load("data/mean_pub.npz")["p"]; k=np.isfinite(M)&(xy[:,2]<0)&(abs(xy[:,1])<75); lo,la,y=xy[k].T.astype("f8"); d=d[k]; e=M[k]-y; r=.6; a=np.floor((la+80)/r).astype(int); w=r/np.cos(np.radians((a+.5)*r-80)); c=a*10000+np.floor((lo+180)/w).astype(int)
Z=np.load("data/g5.npz"); ii=np.floor((la+80)*12).astype(int).clip(0,1919); jj=np.floor((lo+180)*12).astype(int)%4320; hp=Z["g25"]-Z["g100"]; hp=np.nan_to_num(hp); from scipy.ndimage import uniform_filter; ro=np.sqrt(np.maximum(uniform_filter(hp**2,13),0)); sed=np.log1p(np.nan_to_num(Z["sed"])); F=[ro[ii,jj],sed[ii,jj],np.nan_to_num(Z["age"])[ii,jj]]
def cells(z):
    u,i=np.unique(c[z],return_inverse=True); n=np.bincount(i); f=lambda v:np.bincount(i,v[z])/n; q=n>=20; return np.stack([f(-y)/1000,f(la),np.log(f(F[0])+.5),f(F[1]),f(F[2])],1)[q],f(e)[q],f(lo)[q]
near=cells(d<10); rng=np.random.default_rng(0)
blk=lambda x,lo:np.floor((x[:,1]+80)/3).astype(int)*1000+np.floor((lo+180)/(3/np.cos(np.radians((np.floor((x[:,1]+80)/3)+.5)*3-80)))).astype(int)
S=np.array([.5,8,.35,.5,20.])   # scales: depth km, latitude, log roughness, log sediment, age
rm=lambda v:np.sqrt((v**2).mean())
for t,z,cols in(("25-50 km",(d>=25)&(d<50),(0,1,2,3)),("50-400 km",d>=50,(0,1,2,3)),("50-400 km, also crustal age",d>=50,(0,1,2,3,4)),("50-400 km, no latitude",d>=50,(0,2,3))):
    far=cells(z); A=near[0][:,cols]/S[list(cols)]; X=far[0][:,cols]/S[list(cols)]; from scipy.spatial import cKDTree; D,I=cKDTree(A).query(X,k=5); g=D.max(1)<1.5; fe=far[1][g]; ne=near[1][I[g]]; b=blk(far[0],far[2])[g]; ub,bi=np.unique(b,return_inverse=True); sf=np.bincount(bi,fe**2); sn=np.bincount(bi,(ne**2).mean(1)); n=np.bincount(bi); J=rng.integers(0,len(ub),(2000,len(ub))); q=np.sqrt(sf[J].sum(1)/sn[J].sum(1))
    print(f"{t:30} far cells {len(far[1])} matched {g.sum()} blocks {len(ub)} | all far {rm(far[1]):.0f}, all near {rm(near[1]):.0f} | matched far {rm(fe):.0f}, matched near {rm(ne):.0f}, ratio {np.sqrt(sf.sum()/sn.sum()):.2f} [{np.quantile(q,.025):.2f}, {np.quantile(q,.975):.2f}] | mean differences far-near "+", ".join(f"{(far[0][g][:,m]-near[0][I[g]][:,:,m].mean(1)).mean():.2f}" for m in range(4)))
