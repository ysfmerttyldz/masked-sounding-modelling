from core import *
ship=Z["ship"]; n=Z["n"]; oc=np.isfinite(ship)&(ship<0)
print("1' cells filled per 5' cell",np.percentile(n[oc],[10,25,50,75,90]))
rng=np.random.default_rng(0); I,J=np.where(oc); la=-80+(I+.5)/12; lo=-180+(J+.5)/12; k=abs(la)<65
I,J,la,lo=I[k],J[k],la[k],lo[k]; p=rng.choice(len(I),200000,replace=False,p=np.cos(np.radians(la))/np.cos(np.radians(la)).sum())
xyz=lambda a,b:np.stack([np.cos(np.radians(a))*np.cos(np.radians(b)),np.cos(np.radians(a))*np.sin(np.radians(b)),np.sin(np.radians(a))],-1)
S=[];Q=np.zeros((0,3)); near=RAD<=75; mid=RAD<=DISC
for q in p:
    v=xyz(la[q],lo[q])
    if len(Q) and (Q@v).max()>np.cos(700/6371): continue
    i,j,ok=window(la[q],lo[q]); z=np.where(ok,ship[i,j],np.nan); o=np.isfinite(z)
    if o[near].mean()<.5 or (z[mid]>0).any() or (o&mid).sum()<20: continue
    S.append((la[q],lo[q],o[near].mean(),np.nanmean(z[mid]))); Q=np.vstack([Q,v])
S=np.array(S); np.save("data/sites.npy",S); print(len(S),"sites; mean depth pct",np.percentile(S[:,3],[5,25,50,75,95]).round(),"coverage",np.median(S[:,2]).round(2))
print("shallower than 1 km:",(S[:,3]>-1000).sum())
