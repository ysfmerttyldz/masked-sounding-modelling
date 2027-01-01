import netCDF4 as nc, zipfile, numpy as np, os, shutil, time
t=time.time(); z=zipfile.ZipFile("gebco24/tid.zip"); n=[k for k in z.namelist() if k.lower().endswith(".nc")][0]; f="gebco24/tid24.nc"
with z.open(n) as a,open(f,"wb") as b: shutil.copyfileobj(a,b,1<<24)
print(n,os.path.getsize(f)/1e9,"GB",round(time.time()-t),"s",flush=True); D=nc.Dataset(f); v=D["tid"]; la=D["lat"][:]; lo=D["lon"][:]; print(v.shape,float(la[0]),float(lo[0])); assert la[0]<la[-1] and lo[0]<-179.9 and v.shape==(43200,86400); N=np.zeros((10800,21600),"u1")
for i in range(0,43200,1200): a=np.asarray(v[i:i+1200]); N[i//4:i//4+300]=((a>=10)&(a<=17)).reshape(300,4,21600,4).sum((1,3))
D.close(); os.remove(f); np.savez_compressed("data/tid24.npz",N=N); print("done",round(time.time()-t),"s")
