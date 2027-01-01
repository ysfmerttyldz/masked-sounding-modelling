import sys; from core import *; from scipy.ndimage import distance_transform_edt   # the same masks as gen3.py
tag,part,K=sys.argv[1],int(sys.argv[2]),10; S=np.load(f"data/sites_{tag}.npy"); ship=Z["ship"]; q0=RAD<=DISC; rng=np.random.default_rng(5000+part); DN=np.load("data/donors.npy"); O=[]; ss=[]; dd=[]
for s in np.arange(part,len(S),K):
    i,j,ok=window(*S[s,:2]); z=np.where(ok,ship[i,j],np.nan).astype("f8"); te=q0&(z<0)
    for e_ in range(3):
        for _ in range(20):
            d=DN[rng.integers(len(DN))]; i2,j2,ok2=window(*d[:2]); mk=np.rot90(ok2&(np.nan_to_num(ship[i2,j2],nan=1)<0),rng.integers(4)); mk=mk.T if rng.random()<.5 else mk
            h=z.copy(); h[~mk&(z<0)]=np.nan; dist=distance_transform_edt(~(h<0))*H if (h<0).any() else np.full(z.shape,1e4)
            if (h<0).sum()>=30 and (te&(dist>=10)).sum()>=10: break
        else: continue
        O.append(np.packbits(h<0)); ss.append(s); dd.append(dist[q0])
r=np.load(f"data/real_{tag}_{part}.npz"); assert (r["s"]==np.array(ss)).all() and np.allclose(r["dist"],np.array(dd)); np.savez(f"data/mask_{tag}_{part}.npz",m=np.array(O)); print(tag,part,len(O),"masks identical",flush=True)
