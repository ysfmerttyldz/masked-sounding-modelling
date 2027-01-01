# maps for the figures: held-out examples (median error in three ranges of distance) and one correction of a published map
from msn import *
S=np.load("data/sites_dev.npy"); R=[np.load(f"data/real_dev_{p}.npz") for p in range(10)]; s=np.concatenate([r["s"] for r in R]).astype(int); Dc=np.concatenate([r["D"] for r in R]); mk=np.concatenate([np.load(f"data/mask_dev_{p}.npz")["m"] for p in range(10)]); Z=np.load("data/dev4_main.npz"); k,e=Z["i"],Z["e"]; D=Data(); m=Net(28).to(dev).eval(); m.load_state_dict(torch.load("data/msn_main.pt")); O={}; rows=[]; used=set()
def maps(c,V,net):
    with torch.no_grad(): i,j,ok=D.idx(torch.tensor(c[None],dtype=torch.float32,device=dev)); z=torch.where(ok,D.full[i,j],9e4); f=D.f[:,i,j].transpose(0,1).float(); v=(torch.tensor(V[None],device=dev) if V is not None else torch.ones_like(z,dtype=torch.bool))&(z<0); x,b=inputs(z,v,f); o=net(x); return z[0].cpu().numpy(),v[0].cpu().numpy(),b[0,0].cpu().numpy(),(b[:,0]+500*o[:,0])[0].cpu().numpy(),(f[0,0]*35).cpu().numpy(),i[0].cpu().numpy(),j[0].cpu().numpy(),ok[0].cpu().numpy()
for n,(lo,hi) in enumerate(((15,30),(40,80),(100,400))):
    q=np.where((Dc[k]>=lo)&(Dc[k]<hi))[0]; q=q[np.argsort(e[q])]; h=len(q)//2; t=next(q[h+a] for a in (0,1,-1,2,-2,3,-3) if s[k[q[h+a]]] not in used); used.add(s[k[t]]); c=S[s[k[t]],:2].astype("f8"); V=np.unpackbits(mk[k[t]])[:161*161].reshape(161,161)[:160,:160].astype(bool); z,v,b,p,g,*_=maps(c,V,m)
    rows.append((c[0],c[1],Dc[k[t]],np.sqrt(e[t]),len(q))); print(rows[-1]); O.update({f"z{n}":z,f"v{n}":v,f"b{n}":b,f"p{n}":p,f"g{n}":g})
m.load_state_dict(torch.load("data/msn_final_s0.pt")); P=np.load("data/mean_pub.npz")["g"]; sio=np.load("data/sio5.npy"); P=np.where(np.isfinite(P),P,sio)
c=np.array([-52.,5.]); z,v,b,p,g,i,j,ok=maps(c,None,m); land=(z>0)&(z<8e4); d=np.where(land,z,P[i,j]); p2=np.where(v,z,p); p2=np.where(land,z,p2)
G=lambda a:gauss(torch.nn.functional.pad(torch.tensor(np.nan_to_num(a)[None,None],dtype=torch.float32,device=dev),(80,)*4,mode="replicate"),SIG)[0,0,80:-80,80:-80].cpu().numpy()
O.update(cd=d,cz=z,cv=v,cn=d-G(d)+G(p2),cc=G(p2)-G(d),cgd=G(d),cgz=G(p2),cland=land); np.savez("data/figmaps.npz",rows=np.array(rows),**O); print("change",np.nanpercentile(O["cc"],[1,25,50,75,99]).round())
