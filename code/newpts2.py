import numpy as np, rasterio, zipfile, time
t=time.time(); Z=np.load("data/new26_cells.npz"); la,lo,d,o=(Z[k] for k in("la","lo","d","o")); m=np.zeros((10800,21600),"u1")
for n in zipfile.ZipFile("gebco26/tid.zip").namelist():
    if not n.endswith(".tif"): continue
    f=rasterio.open("zip://gebco26/tid.zip!"+n); k=(f.read(1)==11).reshape(5400,4,5400,4).sum((1,3)).astype("u1")[::-1]; i=round((f.bounds.bottom+90)*60); j=round((f.bounds.left+180)*60); m[i:i+5400,j:j+5400]=k
n11=m[np.floor((la+90)*60).astype(int),np.floor((lo+180)*60).astype(int)]; i5=np.floor((la+80)*12).astype(int); j5=np.floor((lo+180)*12).astype(int)%4320
sio=np.load("data/sio5.npy")[i5,j5]; uon=np.load("data/uon5.npy")[i5,j5]; land=np.load("data/g5.npz")["ship"][i5,j5]>0; sea=(sio<0)&~land; print(round(time.time()-t),"s"); np.savez("data/new26_sel.npz",n11=n11,sea=sea,uon=np.isfinite(uon),sio=sio)
r=np.floor((la+80)/3).astype(int); b=r*1000+np.floor((lo+180)/(3/np.cos(np.radians((r+.5)*3-80)))).astype(int); far=(d>=25)&(abs(la)<75); print("beyond 25 km, all:",far.sum()," on land:",(far&~sea).sum()," multibeam code only & sea:",(far&sea&(n11>=8)).sum()," combined code & sea:",(far&sea&(n11<8)).sum())
for nm,q in(("60S-75N",(la>-60)&(la<75)),("75S-60S",(la<=-60)&(la>-75))):
    for c,w in(("multibeam only",n11>=8),("combined code",n11<8)):
        print(f"\n{nm}, sea, UON has values, {c}: cells / blocks by distance to old test points")
        for a0,a1 in((10,25),(25,50),(50,100),(100,999),(25,999)):
            z=q&w&sea&np.isfinite(uon)&(d>=a0)&(d<a1); print(f"  {a0}-{a1} km"+"".join(f"  >{x} km: {(z&(o>x)).sum()} / {len(np.unique(b[z&(o>x)]))}" for x in(2,10,25)))
z=(la>-60)&(la<75)&(n11>=8)&sea&(d>=25)&(o>10); u,c=np.unique(b[z],return_counts=True); print("\nlargest blocks (multibeam, north of 60S):"); [print("  ",round(la[z][b[z]==u[k]].mean(),1),round(lo[z][b[z]==u[k]].mean(),1),c[k],"mean depth SIO",round(float(sio[z][b[z]==u[k]].mean()))) for k in np.argsort(-c)[:12]]; h=np.load("data/halfA.npy"); print("blocks",len(u),"in old half A",np.isin(u,h).sum(),"share of cells in the 10 largest",round(np.sort(c)[-10:].sum()/c.sum(),2)); print(round(time.time()-t),"s")
