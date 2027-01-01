from core import *
S=np.load("data/sites.npy"); ship=Z["ship"]; oc=np.isfinite(ship)&(ship<0); I,J=np.where(oc); la=-80+(I+.5)/12; lo=-180+(J+.5)/12; k=abs(la)<65; la,lo=la[k],lo[k]
xyz=lambda a,b:np.stack([np.cos(np.radians(a))*np.cos(np.radians(b)),np.cos(np.radians(a))*np.sin(np.radians(b)),np.sin(np.radians(a))],-1)
O=xyz(S[:,0],S[:,1]); near=RAD<=75; mid=RAD<=DISC; w=np.cos(np.radians(la)); w/=w.sum(); km=lambda d:np.cos(d/6371)
def pick(seed,lo_old,hi_old,own,limit,m):
    p=np.random.default_rng(seed).choice(len(la),m,replace=False,p=w); V=xyz(la[p],lo[p]); d=(V@O.T).max(1); Q=np.zeros((0,3)); R=[]
    for q,v,dd in zip(p,V,d):
        if not(km(hi_old)<=dd<=km(lo_old)) or (len(Q) and (Q@v).max()>km(own)): continue
        i,j,ok=window(la[q],lo[q]); z=np.where(ok,ship[i,j],np.nan); o=np.isfinite(z)
        if o[near].mean()<.5 or (z[mid]>0).any() or (o&mid).sum()<20: continue
        R.append((la[q],lo[q],o[near].mean(),np.nanmean(z[mid]))); Q=np.vstack([Q,v])
        if len(R)==limit: break
    return np.array(R)
new=pick(11,300,20000,500,10**6,150000); np.save("data/sites_new.npy",new)
ex=pick(12,60,300,100,1500,150000); np.save("data/sites_extra.npy",ex)
print("new",len(new),"shallow",(new[:,3]>-1000).sum(),"extra",len(ex),"shallow",(ex[:,3]>-1000).sum())
fo=np.load("data/fold0.npy"); np.save("data/fold_old.npy",np.r_[fo,fo[(xyz(ex[:,0],ex[:,1])@O.T).argmax(1)]]); np.save("data/sites_dev.npy",np.vstack([S,ex]))
np.save("data/fold_new.npy",np.random.default_rng(6).permutation(len(new))%10)
