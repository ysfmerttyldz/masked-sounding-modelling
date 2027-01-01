# ships against training soundings on the 12 extra files (check only)
import numpy as np,glob,os,json,netCDF4 as nc,rawmb
N={o[1]:o[0] for o in json.load(open("data/pang_files.json"))}; s=nc.Dataset("data/topo_ship.nc")["z"]; Q={}
for f in sorted(glob.glob("pangaea_check/*")):
    if not f.endswith((".all",".s7k")): continue
    c=N[os.path.basename(f).split("__")[0]]; a=(rawmb.all_(f)[0] if f.endswith("all") else rawmb.s7k_xyz(f)).astype("f8"); i=np.floor((a[:,0]+80)*60).astype(int); j=np.floor((a[:,1]+180)*60).astype(int)%21600; k=i*21600+j; u,g,n=np.unique(k,return_inverse=True,return_counts=True); o=np.argsort(g,kind="stable"); st=np.r_[0,np.cumsum(n)]; i0=i.min()-2; T=np.ma.filled(s[i0:i.max()+3],np.nan).astype("f8"); r=[]
    for q in np.where(n>=20)[0]:
        z=np.median(a[o[st[q]:st[q+1]],2]); m=np.median(abs(a[o[st[q]:st[q+1]],2]-z)); t=T[u[q]//21600-i0,u[q]%21600]
        if m<=.05*abs(z) and t<0: r.append((z-t)/abs(t)*100)
    r=np.array(r); sh="Sonne" if c[0]=="S" else "Polarstern" if c[0]=="P" else "Meteor"; Q.setdefault(sh,[]).append(r); print(c,os.path.basename(f)[8:],"cells",len(r),"median (positive = shallower) %.2f%%, median absolute %.2f%%"%(np.median(r),np.median(abs(r))) if len(r) else "")
for k,v in Q.items(): v=np.concatenate(v); print("SHIP",k,len(v),"cells, median %.2f%%, median absolute %.2f%%"%(np.median(v),np.median(abs(v))))
