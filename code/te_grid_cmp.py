# do our .nc grids hold the same values as the tables of the authors? one row group is read from each remote table
import urllib.request as u,io,numpy as np,pyarrow.parquet as pq,netCDF4
class R(io.RawIOBase):
    def __init__(s,n): s.U=f"https://huggingface.co/datasets/omalled/transparent-earth-data/resolve/3338d0764b1b0d49979684a86fb84a6690e23f92/data/parquet/{n}_AI_ready.parquet"; s.p=0; s.n=int(u.urlopen(u.Request(s.U,headers={"User-Agent":"research-client","Range":"bytes=0-0"})).headers["Content-Range"].split("/")[1])
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s,o,w=0): s.p={0:0,1:s.p,2:s.n}[w]+o; return s.p
    def read(s,k=-1):
        k=s.n-s.p if k<0 else k
        if k==0: return b""
        b=u.urlopen(u.Request(s.U,headers={"User-Agent":"research-client","Range":f"bytes={s.p}-{s.p+k-1}"}),timeout=60).read(); s.p+=len(b); return b
if __name__=="__main__":
    for n,f in(("swot_workshop_gravity_anomaly","grav_SWOT_01"),("swot_workshop_vertical_gravity_gradient","vgg_SWOT_01"),("swot_workshop_band_pass_gravity","grav_on_topo"),("swot_workshop_band_pass_vertical_gravity_gradient","vgg_on_topo"),("swot_workshop_low_pass_topography","topo_low"),("swot_workshop_east_vertical_deflection",None),("swot_workshop_north_vertical_deflection",None),("sandro_low_pass_gravity_anomaly",None)):
        p=pq.ParquetFile(R(n)); c=[k for k in p.schema_arrow.names if k not in("lat","lon","depth_m")]; i=p.num_row_groups//3; st=sum(p.metadata.row_group(j).num_rows for j in range(i)); print(n,p.metadata.num_rows,c,"row groups",p.num_row_groups,flush=True); g=p.read_row_group(i).to_pandas(); print("   depth",g.depth_m.min(),g.depth_m.max(),"lat",g.lat.min(),g.lat.max(),"lon step",np.diff(g.lon[:3]))
        if f:
            w=netCDF4.Dataset(f"bench/{f}.nc"); la,lo=(np.asarray(w[k][:]) for k in(("lat","lon") if "lat" in w.variables else("y","x"))); a=np.rint((g.lat.to_numpy()-la[0])/(la[1]-la[0])).astype(int); b=np.rint(((g.lon.to_numpy()-lo[0])%360)/(lo[1]-lo[0])).astype(int)%len(lo); z=np.asarray(w["z"][a.min():a.max()+1])[a-a.min(),b]; e=abs(z-g[c[0]].to_numpy()); print("   nc",w["z"].shape,"max difference",np.nanmax(e),"nan",np.isnan(e).sum())
