# nearest 8 cells of the regular 1' grids (all rows allowed for these tables), exact edges of the value bins. usage: te_grid.py
import numpy as np,torch,netCDF4,sys; Q=np.load("te_data/points.npz"); la,lo=Q["la"],Q["lo"]; N=len(la)
v3=lambda a,o:np.stack([np.cos(np.radians(a))*np.cos(np.radians(o)),np.cos(np.radians(a))*np.sin(np.radians(o)),np.sin(np.radians(a))],-1)
i0=np.floor((la+80)*60).astype(int); j0=np.floor((lo+180)*60).astype(int); I=np.zeros((N,8),int); J=np.zeros((N,8),int)
for s in range(0,N,2000):
    e=slice(s,s+2000); w=int(np.ceil(4/np.cos(np.radians(abs(la[e]).max()))))+1; di,dj=(x.ravel() for x in np.meshgrid(np.arange(-4,5),np.arange(-w,w+1),indexing="ij")); i=np.clip(i0[e,None]+di,0,9599); bad=(i0[e,None]+di<0)|(i0[e,None]+di>9599); j=(j0[e,None]+dj)%21600; d=((v3(-80+(i+.5)/60,-180+(j+.5)/60)-v3(la[e],lo[e])[:,None])**2).sum(-1); d[bad]=9; o=np.argsort(d,1)[:,:8]; I[e]=np.take_along_axis(i,o,1); J[e]=np.take_along_axis(j,o,1)
glat=(-80+(I+.5)/60).astype("f4"); glon=(-180+(J+.5)/60).astype("f4"); np.savez("te_data/grid_ix.npz",I=I,J=J)
import te_stub; sys.path.insert(0,"te_code/src")
from hashlib import blake2b
def split():   # train blocks of 1 degree, as in the code of the authors
    import importlib.util as il; sp=il.spec_from_file_location("te_d","te_code/src/data.py"); D=il.module_from_spec(sp); sys.modules["te_d"]=D; sp.loader.exec_module(D); return np.array([[D._assign_block_split(f"{a}:{o}",{"train":.9,"val":.05,"test":.05},1)=="train" for o in range(-180,180)] for a in range(-80,80)])
tr=split(); print("train blocks",tr.mean().round(3)); m=np.repeat(np.repeat(tr,60,0),60,1)
L={"swot_workshop_gravity_anomaly":"grav_SWOT_01","swot_workshop_vertical_gravity_gradient":"vgg_SWOT_01","swot_workshop_band_pass_gravity":"grav_on_topo","swot_workshop_band_pass_vertical_gravity_gradient":"vgg_on_topo","swot_workshop_low_pass_topography":"topo_low"}; G={**L,**{k:None for k in("swot_workshop_east_vertical_deflection","swot_workshop_north_vertical_deflection","sandro_low_pass_gravity_anomaly")}}
import yaml,os; sys.path.insert(0,"te_code/src"); from value_codecs import ContinuousBinCodec as CB
for n,f in G.items():
    if os.path.exists(f"te_data/ctx/{n}.npz"): continue
    if f: w=netCDF4.Dataset(f"bench/{f}.nc"); y=np.asarray(w["lat"][:2] if "lat" in w.variables else w["y"][:2]); x=np.asarray(w["lon"][:2] if "lon" in w.variables else w["x"][:2]); assert abs(y[0]+80-1/120)<1e-3 and y[1]>y[0]; g=np.asarray(w["z"][:],"f4"); g=np.roll(g,-int(round(((-180+1/120-x[0])%360)*60)),1)
    else:
        if not os.path.exists(f"te_data/{n}.ok"): print("not yet",n); continue
        z=os.path.getsize(f"te_data/{n}.npy")-9600*21600*4; assert 0<z<1000; g=np.memmap(f"te_data/{n}.npy","f4","r",offset=z,shape=(9600,21600))
    t=torch.as_tensor(np.asarray(g)[m]); t=t[torch.isfinite(t)].cuda().sort()[0]; p=np.linspace(0,1,129)*(len(t)-1); a=np.floor(p).astype(int); b=np.minimum(a+1,len(t)-1); ta=t[torch.as_tensor(a).cuda()].cpu().numpy().astype("f8"); tb=t[torch.as_tensor(b).cuda()].cpu().numpy().astype("f8"); ed=(ta+(tb-ta)*(p-a)).astype("f4"); del t; torch.cuda.empty_cache(); val=np.asarray(g[I,J]); assert np.isfinite(val).all(); c=CB(n,ed)
    np.savez(f"te_data/ctx/{n}.npz",x=np.stack([np.zeros_like(glat),np.deg2rad(glat),np.deg2rad(glon)],-1).astype("f4"),y=c.encode_two_hot(val),depth=np.array([0,1e-6]),edges=ed,vm=np.array([0.,1.]),cats=np.array([],dtype=str)); print(n,"edges",ed[[0,1,64,-2,-1]],flush=True)
