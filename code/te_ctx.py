# nearest rows of one table at a time (authors' own table class), stored for the fixed points. usage: te_ctx.py part parts | target
import te_stub,sys,os,gc,time; from pathlib import Path; Q=__import__("numpy").load("te_data/points.npz"); os.chdir("te_code/src"); sys.path.insert(0,".")
import numpy as np, data as D; from train import load_config; from pykdtree.kdtree import KDTree
cfg=load_config(Path("configs/bigbase5/v06_evaluation.yaml")); S=cfg["data"]["modalities"]; fr=cfg["data"]["block_split_fractions"]; clip=cfg["data"]["depth_normalization_clip"]; out=Path("../../te_data/ctx"); out.mkdir(exist_ok=True); E=D._lat_lon_depth_to_ecef(Q["la"],Q["lo"],np.zeros(len(Q["la"])))
GRID={"swot_workshop_low_pass_topography","swot_workshop_gravity_anomaly","swot_workshop_band_pass_gravity","swot_workshop_vertical_gravity_gradient","swot_workshop_band_pass_vertical_gravity_gradient","swot_workshop_east_vertical_deflection","swot_workshop_north_vertical_deflection","sandro_low_pass_gravity_anomaly"}; T="swot_workshop_bathymetry"
todo=[T] if sys.argv[1]=="target" else [s["name"] for s in S if s["name"] not in GRID|{T}][int(sys.argv[1])::int(sys.argv[2])]
for i,s in enumerate(S):
    n=s["name"]; f=out/f"{n}.npz"
    if n not in todo or f.exists(): continue
    t0=time.time(); s=dict(s); s["path"]=str(Path("../../te_data/tables")/s["path"])
    if not os.path.exists(s["path"]): print("MISSING",n,s["path"],flush=True); continue
    t=D.ModalityTable(D.ModalitySpec(**s),train_fraction=.9,block_split_fractions=fr,block_size_degrees=1.0,seed=1+i,block_seed=1,diagnostics=False,depth_normalization_clip=clip); R=t.rows_for_splits(["train","val"] if n==T else ["train","val","test"],"block"); k=min(32 if n==T else 8,len(R)); j=KDTree(t.ecef[R]).query(E,k=k)[1].reshape(len(E),k); r=R[j]
    y=D.encode_context_values(t,r,uses_two_hot_context=True); c=t.codec; cat=s["target_kind"]=="categorical"
    np.savez(f,x=t.base_features[r],y=y,depth=np.array([t.depth_mean,t.depth_std]),edges=np.zeros(0) if cat else c.bin_edges,vm=np.array([0,1] if cat else [c.value_mean,c.value_std]),cats=np.array(c.categories if cat else [],dtype=str)); print(n,len(t.lat),"rows",k,round(time.time()-t0,1),"s",flush=True); del t; gc.collect()
print("PART DONE",sys.argv[1:])
