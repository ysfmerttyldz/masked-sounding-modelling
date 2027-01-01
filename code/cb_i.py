import numpy as np; from scipy.ndimage import gaussian_filter
Z=np.load("data/g5.npz"); W=np.load("data/swot5.npz"); sg,sv=W["sg"],W["sv"]; LA=-80+(np.arange(1920)+.5)/12; LO=-180+(np.arange(4320)+.5)/12; sea=Z["coast"]>30
print("SWOT files",W.files); print("lat band | share finite, share exactly 0, sd gravity, sd gradient | g25 sd | ocean only, longitudes: all / 160-120W / 130-120W")
for a,b in((50,60),(60,65),(65,70),(70,72),(72,74),(74,75),(75,76),(76,77),(77,78),(78,79),(79,80)):
    i=(LA>=a)&(LA<b); o=""
    for l,h in((-180,180),(-160,-120),(-130,-120)):
        m=i[:,None]&(LO[None]>=l)&(LO[None]<h)&sea
        if m.sum()<20: o+=" | -"; continue
        f=np.isfinite(sg[m]); o+=f" | {f.mean():.2f} {np.mean(sg[m]==0):.2f} {np.nanstd(sg[m]):.0f} {np.nanstd(sv[m]):.0f} / {np.nanstd(Z['g25'][m]):.0f}"
    print(a,b,o)
# fine texture: gradient minus its neighbours, per latitude, and agreement of SWOT gravity with g25
hp=lambda q:np.nan_to_num(q)-gaussian_filter(np.nan_to_num(q),(1.5,1.5))
H=hp(sv)
for a,b in((-75,-65),(-65,-50),(50,60),(60,70),(70,74),(74,76),(76,77),(77,78)):
    m=((LA>=a)&(LA<b))[:,None]&sea; c=m&(LO[None]>-160)&(LO[None]<-120); print("lat",a,b,"texture of gradient, median abs: all",np.median(abs(H[m])).round(1),"Canada B.",np.median(abs(H[c])).round(1) if c.any() else None,"corr SWOT gravity with g25",np.corrcoef(np.nan_to_num(sg[m]),np.nan_to_num(Z['g25'][m]))[0,1].round(3))
xy=np.load("bench/gebco.npy",mmap_mode="r"); k=np.load("data/arc_loc2000_0.npz")["k"]; p=np.asarray(xy[k]).astype("f8"); i=((p[:,1]+80)*12).astype(int); j=((p[:,0]+180)*12).astype(int)%4320; e=(p[:,0]>-130)&(p[:,0]<-120); print("gradient at east points, quantiles",np.nanquantile(sv[i[e],j[e]],(.05,.25,.5,.75,.95)).round(1),"all ocean",np.nanquantile(sv[sea],(.05,.25,.5,.75,.95)).round(1))
