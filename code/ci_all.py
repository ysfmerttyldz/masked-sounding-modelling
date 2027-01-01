import numpy as np, json; import basin as Q; from concurrent.futures import ThreadPoolExecutor
D=Q.load(); src=open("basin.py").read().replace('z&=~np.isin(b,np.load("data/halfA.npy"))','pass'); G={"__name__":"x"}; exec(src,G); D["public"]=G["load"]()["half B"]
def ci(a):
    n,t,z=a; la,lo,d,e0,e1,b=D[n]; u,i=np.unique(b[z],return_inverse=True); s0=np.bincount(i,e0[z]**2); s1=np.bincount(i,e1[z]**2); m=len(u); g=np.random.default_rng(1); H=[]
    for _ in range(100): W=g.multinomial(m,np.ones(m)/m,2000); H.append(100*(1-np.sqrt((W@s1)/(W@s0))))
    N=z.sum(); return n,t,[int(m),float(np.sqrt(s0.sum()/N)),float(np.sqrt(s1.sum()/N)),float(100*(1-np.sqrt(s1.sum()/s0.sum()))),*map(float,np.quantile(np.concatenate(H),[.025,.975]))]
J=[]
for n in("half B","blind","cruises"):
    la,lo,d=D[n][:3]; B=Q.basin(la,lo); k=d>=25; J+=[(n,"all",k)]+[(n,"without "+x,k&(B!=x)) for x in("Indian","Pacific","Atlantic","Southern")]+[(n,"only "+x,k&(B==x)) for x in("Indian","Pacific","Atlantic","Southern")]
for n in("public","blind"):
    la,d=D[n][0],D[n][2]
    for a,b in((-75,-60),(-60,-40),(-40,-20),(-20,0),(0,20),(20,60),(60,75)): J.append((n,f"lat {a} {b}",(d>=25)&(la>=a)&(la<b)))
    for a,b in((20,40),(40,60)): J.append((n,f"lat {a} {b}",(d>=25)&(la>=a)&(la<b)))
J=[j for j in J if j[2].sum()>0]
with ThreadPoolExecutor(6) as E: R=list(E.map(ci,J))
json.dump([[n,t,v] for n,t,v in R],open("ci_all.json","w")); [print(f"{n:8} {t:18}",v[0],*[round(x,2) for x in v[1:]]) for n,t,v in R]
