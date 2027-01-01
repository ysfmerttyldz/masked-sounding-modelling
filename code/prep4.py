import numpy as np, netCDF4 as nc
Z=np.load("data/g5.npz"); out={}
for k,f in(("sg","grav_SWOT_01"),("sv","vgg_SWOT_01")):
    v=nc.Dataset(f"bench/{f}.nc"); la=v["lat"][:]; assert la[0]<la[-1] and abs(la[0]+80)<.02,(la[0],la[-1]); lo=v["lon"][:]; print(f,float(la[0]),float(lo[0])); a=np.empty((1920,4320),"f4")
    for i in range(0,9600,960): a[i//5:i//5+192]=np.nanmean(np.ma.filled(v["z"][i:i+960],np.nan).reshape(192,5,4320,5),(1,3))
    if lo[0]>=0: a=np.roll(a,2160,1)
    out[k]=a; print(k,np.isfinite(a).mean(),np.nanstd(a),"corr with g25",np.corrcoef(np.nan_to_num(a[300:1500]).ravel(),Z["g25"][300:1500].ravel())[0,1])
np.savez("data/swot5.npz",**out)
