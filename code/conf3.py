from net3 import *; part,g=int(sys.argv[1]),int(sys.argv[2]); t=time.time()   # chosen network against F4 on the new sites
o,r,n,m=load("dev"),loadr("dev"),load("new"),loadr("new"); V=xyz(np.load("data/sites_dev.npy")); W=xyz(np.load("data/sites_new.npy")); fo=np.load("data/fold_new.npy"); no=len(o["s"]); s=np.r_[o["s"],r["s"]].astype(int); sm,sn=m["s"].astype(int),n["s"].astype(int)
A4,B4=tensors(o),tensors(m); A=cat(prep(o,g),prep({**r,"te":r["w10"]},g)); T=cat(prep(n,g),prep({**m,"te":m["w10"]},g)); nn0=len(sn); out={}
for f in range(part,10,3):
    a,b=np.where(fo[sn]==f)[0],np.where(fo[sm]==f)[0]; tr=np.where(((V@W[fo==f].T).max(1)<LIM)[s])[0]
    out[f"F4_{f}"]=fit_predict(A4,tr[tr<no],B4,b,1); p=fit(A,tr,T,np.r_[a,b+nn0],g,ep=15); out[f"Gold_{f}"],out[f"G_{f}"]=p[:len(a)],p[len(a):]; out[f"a_{f}"],out[f"b_{f}"]=a,b; print(f,round(time.time()-t),"s",flush=True)
np.savez(f"data/conf3_{part}.npz",**out)
