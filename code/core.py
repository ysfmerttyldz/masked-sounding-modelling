import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.ndimage import gaussian_filter
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
H=10.; N=161; c=(N-1)//2; SIG=135*np.sqrt(np.log(2)/2)/np.pi   # 10 km grid, 1600 km wide; W1 filter
ax=(np.arange(N)-c)*H; X,Y=np.meshgrid(ax,ax); RAD=np.hypot(X,Y); DS=(10,25,50,100,200,400); DISC=50
Z=np.load("data/g5.npz"); 
def window(la0,lo0):   # azimuthal equidistant grid -> indices of the 5' grid
    r=RAD/6371; az=np.arctan2(X,Y); p=np.radians(la0)
    la=np.arcsin(np.sin(p)*np.cos(r)+np.cos(p)*np.sin(r)*np.cos(az))
    lo=np.radians(lo0)+np.arctan2(np.sin(az)*np.sin(r)*np.cos(p),np.cos(r)-np.sin(p)*np.sin(la))
    i=np.floor((np.degrees(la)+80)*12).astype(int); j=np.floor((np.degrees(lo)+180)*12).astype(int)%4320
    ok=(i>=0)&(i<1920); return np.clip(i,0,1919),j,ok
e=np.ones(N); D1=sp.diags([e[:-1],-2*e,e[:-1]],[-1,0,1]).tolil(); D1[0,0]=D1[-1,-1]=-1; D1=D1.tocsr()
L=sp.kron(sp.eye(N),D1)+sp.kron(D1,sp.eye(N)); T=.35
P=((1-T)*L@L-T*L).tocsc()   # spline in tension
def spline(z):   # exact at the data, spline in tension between them
    k=np.isfinite(z).ravel(); v=np.where(k,z.ravel(),0.); u=~k; out=v.copy()
    A=P[u][:,u]; out[u]=splu(A.tocsc(),permc_spec="MMD_AT_PLUS_A",options=dict(SymmetricMode=True)).solve(-(P[u][:,k]@v[k])); return out.reshape(N,N)
low=lambda z:gaussian_filter(z,SIG/H,mode="nearest")
def thin(z):   # data for kriging: 20 km blocks near, 50 km blocks far away
    b=np.where(RAD<350,20,50); b=np.where(np.maximum(abs(X),abs(Y))<=350,20,50); k=np.isfinite(z)
    key=(np.floor(X[k]/b[k]).astype(int)+500)*1000+np.floor(Y[k]/b[k]).astype(int)+500+(b[k]==50)*10**7
    u,inv=np.unique(key,return_inverse=True); m=np.bincount(inv); f=lambda q:np.bincount(inv,q[k])/m
    return np.c_[f(X),f(Y)],f(z),m
def cov(h,q): return q[0]*np.exp(-h/q[1])+q[2]*np.exp(-h/q[3])
def krige(z,q,target,mean_unknown,nug=None):
    xy,v,m=thin(z); C=cov(cdist(xy,xy),q)+(1e7 if mean_unknown else 0); C[np.diag_indices_from(C)]+=q[4]/m+25
    K=cov(cdist(target,xy),q)+(1e7 if mean_unknown else 0); f=cho_factor(C,lower=True)
    s=v.mean() if mean_unknown else 0.
    return K@cho_solve(f,v-s)+s
