from net3 import *; part,K=int(sys.argv[1]),int(sys.argv[2]); t=time.time()
o=load("dev"); r=loadr("dev"); V=xyz(np.load("data/sites_dev.npy")); fo=np.load("data/fold_old.npy"); so,sr=o["s"].astype(int),r["s"].astype(int); no=len(so); s=np.r_[so,sr]; r2={**r,"te":r["w10"]}
A4,B4=tensors(o),tensors(r); G={g:cat(prep(o,g),prep(r2,g)) for g in(0,1)}; out={}
for f in range(part,10,K):
    te=np.where((sr<460)&(fo[sr]==f))[0]; Q=V[:460][fo[:460]==f]; far=(V@Q.T).max(1)<LIM; tr=np.where(far[s])[0]; tr4=tr[tr<no]
    out[f"F4_{f}"]=fit_predict(A4,tr4,B4,te,1,seeds=1,ep=30)
    for g in(0,1): out[f"G{g+1}_{f}"]=fit(G[g],tr,G[g],te+no,g,seeds=1,ep=15)
    out[f"i_{f}"]=te; print(f,len(tr),len(te),round(time.time()-t),"s",flush=True)
np.savez(f"data/dev3_{part}.npz",**out)
