# value column of a grid of 9600 x 21600 cells from the remote table; order of rows checked by the statistics of every row group
import sys,time,numpy as np,pyarrow.parquet as pq; from te_grid_cmp import R; from concurrent.futures import ThreadPoolExecutor
n=sys.argv[1]; p=pq.ParquetFile(R(n)); c=[k for k in p.schema_arrow.names if k not in("lat","lon","depth_m")][0]; M=p.metadata; G=p.num_row_groups; s=np.r_[0,np.cumsum([M.row_group(i).num_rows for i in range(G)])]; assert s[-1]==9600*21600
for i in range(G):
    t=M.row_group(i).column(0).statistics; assert abs(t.min-(-80+(s[i]//21600+.5)/60))<1e-4 and abs(t.max-(-80+((s[i+1]-1)//21600+.5)/60))<1e-4,(i,t.min,t.max)
o=np.lib.format.open_memmap(f"te_data/{n}.npy","w+","f4",(s[-1],)); t0=time.time()
def f(k):
    for a in range(3):
        try: q=pq.ParquetFile(R(n),metadata=M); break
        except Exception as e: err=e; time.sleep(5)
    for i in range(k,G,4):
        for a in range(6):
            try: v=q.read_row_group(i,columns=[c])[c].to_numpy(); break
            except Exception as e: print("retry",i,type(e).__name__,flush=True); time.sleep(5); q=pq.ParquetFile(R(n),metadata=M)
        else: raise SystemExit("failed")
        o[s[i]:s[i+1]]=v
        if i%60==0: print(n,i,"of",G,round(time.time()-t0),"s",flush=True)
with ThreadPoolExecutor(4) as e: list(e.map(f,range(4)))
g=p.read_row_group(G//2).to_pandas(); a=np.rint((g.lat.to_numpy("f8")+80)*60-.5).astype(int); b=np.rint((g.lon.to_numpy("f8")+180)*60-.5).astype(int); o.flush(); print(n,"DONE, check of positions:",np.nanmax(abs(o[a*21600+b]-g[c].to_numpy())),"nan",int(np.isnan(o).sum()),flush=True)
