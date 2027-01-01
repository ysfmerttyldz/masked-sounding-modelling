import numpy as np, netCDF4 as nc, time
from scipy.spatial import cKDTree
from scipy.interpolate import RegularGridInterpolator as RGI
t=time.time(); G="raw/"
def coarse(f):
    v=nc.Dataset(f)["z"]; out=np.full((1920,4320),np.nan,"f4"); cnt=np.zeros((1920,4320),"i1")
    for i in range(0,9600,480):
        a=np.ma.filled(v[i:i+480],np.nan).reshape(96,5,4320,5); n=np.isfinite(a).sum((1,3))
        out[i//5:i//5+96]=np.where(n>0,np.nansum(a,(1,3))/np.maximum(n,1),np.nan); cnt[i//5:i//5+96]=n
    return out,cnt
ship,n=coarse("data/topo_ship.nc"); grav,_=coarse(G+"grav_34.1.nc")
lat=-80+(np.arange(1920)+.5)/12; lon=-180+(np.arange(4320)+.5)/12
LA,LO=np.meshgrid(lat,lon,indexing="ij")
s=nc.Dataset(G+"GlobSed-v3.nc"); z=np.ma.filled(s["z"][:],np.nan)
sed=RGI((s["lat"][:].data,s["lon"][:].data),z)((LA,LO)).astype("f4")
a=nc.Dataset(G+"age.2020.1.GTS2012.1m.nc")["z"]; la=np.round((lat+90)*60).astype(int); lo=np.round((lon+180)*60).astype(int)
age=np.ma.filled(a[la.min():la.max()+1],np.nan)[la-la.min()][:,lo].astype("f4")
def low(x,sig):  # Gaussian with sigma in km on the sphere
    x=np.nan_to_num(x); f=np.fft.rfftfreq(4320)
    k=np.maximum(np.cos(np.radians(lat)),.17)*9.266
    x=np.fft.irfft(np.fft.rfft(x,axis=1)*np.exp(-2*(np.pi*f[None]*(sig/k)[:,None])**2),4320,axis=1)
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(x,sig/9.266,axis=0,mode="nearest").astype("f4")
g={f"g{q}":low(grav,q) for q in (25,50,100,200,400)}
xyz=np.stack([np.cos(np.radians(LA))*np.cos(np.radians(LO)),np.cos(np.radians(LA))*np.sin(np.radians(LO)),np.sin(np.radians(LA))],-1)
land=ship>0
print("sounded ocean cells",(np.isfinite(ship)&~land).sum(),"land",land.sum(),"median count",np.median(n[n>0]))
r=cKDTree(xyz[land]).query(xyz.reshape(-1,3),workers=8)[0].reshape(LA.shape)
coast=(6371*2*np.arcsin(np.clip(r/2,0,1))).astype("f4")
np.savez("data/g5.npz",ship=ship,n=n,sed=sed,age=age,coast=coast,**g)
for k,v in dict(ship=ship,sed=sed,age=age,coast=coast,**g).items(): print(k,np.isnan(v).mean().round(3),np.nanpercentile(v,[1,50,99]).round(1))
print(round(time.time()-t),"s")
