# trees with SWOT, tuned on blocks of the training soundings; variogram of the held-out residuals. No test depth is read.
from core import *; import lightgbm as lgb, time, json; from scipy.optimize import least_squares
W=np.load("data/swot5.npz"); ship=Z["ship"]; I,J=np.where(np.isfinite(ship)&(ship<0)); COL=["g25","g50","g100","g200","g400","sed","age","coast"]; w=np.cos(np.radians(-80+(I+.5)/12)); tr=np.random.default_rng(7).choice(len(I),400000,replace=False,p=w/w.sum()); i,j=I[tr],J[tr]
F=np.stack([Z[k][i,j] for k in COL]+[W[k][i,j] for k in("sg","sv")],1); y=ship[i,j].astype("f8"); la=-80+(i+.5)/12; lo=-180+(j+.5)/12; r=np.floor((la+80)/3).astype(int); b=r*1000+np.floor((lo+180)/(3/np.cos(np.radians((r+.5)*3-80)))).astype(int); ub,bi=np.unique(b,return_inverse=True); fo=np.random.default_rng(3).integers(0,3,len(ub))[bi]; t=time.time()
mk=lambda n,l,m,lr:lgb.LGBMRegressor(n_estimators=n,learning_rate=lr,num_leaves=l,min_child_samples=m,subsample=.7,subsample_freq=1,colsample_bytree=.8,n_jobs=5,verbose=-1,random_state=0)
def cv(p,f=F):
    o=np.zeros(len(y))
    for q in range(3): o[fo==q]=mk(*p).fit(f[fo!=q],y[fo!=q]).predict(f[fo==q],num_threads=5)
    return y-o
base=cv((400,63,200,.05),F[:,:8]); print("without SWOT, old setting",round(float(np.sqrt((base**2).mean())),1),flush=True); best=None
for p in((400,63,200,.05),(400,15,200,.05),(400,31,1000,.05),(800,63,1000,.05),(800,127,1000,.03),(800,31,3000,.03)):
    e=cv(p); s=float(np.sqrt((e**2).mean())); print(p,round(s,1),round(time.time()-t),"s",flush=True)
    if best is None or s<best[0]: best=(s,p,e)
_,p,e=best; mk(*p).fit(F,y).booster_.save_model("data/m_swot.txt")
V=np.c_[np.cos(np.radians(la))*np.cos(np.radians(lo)),np.cos(np.radians(la))*np.sin(np.radians(lo)),np.sin(np.radians(la))]; ed=np.r_[0,10,15,20,30,40,60,80,120,160,240,320,480,640,900]; S=np.zeros(len(ed)-1); N_=S.copy(); e=np.clip(e,-3000,3000)
for q in np.array_split(np.random.default_rng(5).choice(len(y),4000,replace=False),40):
    d=6371*np.arccos(np.clip(V[q]@V.T,-1,1)); g=.5*(e[q][:,None]-e[None])**2; k=np.digitize(d,ed)-1; k[d<1e-3]=99; ok=k<len(S); S+=np.bincount(k[ok],g[ok],len(S)); N_+=np.bincount(k[ok],minlength=len(S))
G_=S/N_; h=.5*(ed[1:]+ed[:-1]); f=lambda x:np.exp(x[4])+np.exp(x[0])*(1-np.exp(-h/np.exp(x[1])))+np.exp(x[2])*(1-np.exp(-h/np.exp(x[3])))
R=least_squares(lambda x:np.log(f(x)/G_),np.log([1e5,25,2e5,200,1e3]),bounds=(np.log([1e3,5,1e3,60,1]),np.log([1e6,80,1e6,3000,1e5]))); q=np.exp(R.x); print("semivariance",G_.round(-2),"fit",f(R.x).round(-2),"variogram",q.round(1)); json.dump(dict(setting=p,q=list(q)),open("data/m_swot.json","w"))
