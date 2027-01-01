src=open("te_final.py").read().split('half=np.isin(b')[0]; exec(src)
BLu=np.load("data/blind_low.npy"); print("low shapes",BLu.shape,L.shape)
half=np.isin(b,np.load("data/halfA.npy")); ou=nan(); 
k=[None]
ou[j]=U[j]-np.load("bench/at_SIO_DNN_topo_low.npz")[np.load("bench/at_SIO_DNN_topo_low.npz").files[0]][ix[j]]*np.nan if False else np.nan
print({n:np.load("data/full_low.npy",mmap_mode="r").shape for n in("x",)}, grep:=None)
V["UON"]=U; r=np.random.default_rng(0)
for t,z in(("check",S==0),("public 10-25",S==2),("half B 25-50",(S==1)&~half&(d<50)),("half B 50+",(S==1)&~half&(d>=50)),("half B 25+",(S==1)&~half),("blind",S==3),("cruises",S==4)):
    z=z&np.isfinite(sum(V.values())); _,g=np.unique(b[z],return_inverse=True); nb=g.max()+1; W=[np.where(g==i)[0] for i in range(nb)]; A={k:abs(v-y)[z] for k,v in V.items()}; o=[]
    for _ in range(300): q=np.concatenate([W[i] for i in r.integers(0,nb,nb)]); o.append([np.median(A[k][q]) for k in("TE","mean","ours")])
    o=np.array(o); print(t,"median",{k:round(float(np.median(a)),1) for k,a in A.items()},"P60",{k:round(float(np.quantile(a,.6)),1) for k,a in A.items()},"median TE minus mean",np.quantile(o[:,0]-o[:,1],(.025,.975)).round(1),"TE minus ours",np.quantile(o[:,0]-o[:,2],(.025,.975)).round(1))
