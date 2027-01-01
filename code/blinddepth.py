# depth = mean of the code 11 cells inside each 1' cell; tiles are read inside the zip files
import numpy as np, rasterio, zipfile, time
t=time.time(); Z=np.load("data/new26_cells.npz"); K=np.load("data/new26_blind.npy"); I=np.floor((Z["la"][K]+90)*60).astype(int); J=np.floor((Z["lo"][K]+180)*60).astype(int); y=np.full(len(K),np.nan); sd=y.copy(); c=np.zeros(len(K),int); D={n.split("gebco_2026_")[1]:n for n in zipfile.ZipFile("gebco26/depth.zip").namelist() if n.endswith(".tif")}
for n in zipfile.ZipFile("gebco26/tid.zip").namelist():
    if not n.endswith(".tif"): continue
    f=rasterio.open("zip://gebco26/tid.zip!"+n); g=rasterio.open("zip://gebco26/depth.zip!"+D[n.split("gebco_2026_tid_")[1]]); assert max(abs(a-b) for a,b in zip(f.bounds,g.bounds))<1e-6 and f.shape==g.shape; i0=round((f.bounds.bottom+90)*60); j0=round((f.bounds.left+180)*60); q=np.where((I>=i0)&(I<i0+5400)&(J>=j0)&(J<j0+5400))[0]
    if not len(q): continue
    a=f.read(1); z=g.read(1); r=(5399-(I[q]-i0))*4; s=(J[q]-j0)*4; R=r[:,None,None]+np.arange(4)[None,:,None]; S=s[:,None,None]+np.arange(4)[None,None,:]; w=a[R,S]==11; v=np.where(w,z[R,S],np.nan).reshape(len(q),-1); y[q]=np.nanmean(v,1); sd[q]=np.nanstd(v,1); c[q]=w.sum((1,2)); del a,z; print(n[:34],len(q),round(time.time()-t),"s",flush=True)
assert (c>=8).all(); np.savez("data/blind_y.npz",y=y,sd=sd); print("depths read",np.isfinite(y).mean())
