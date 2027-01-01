# explanatory, after the score: difference of the plain U-Net to the main network, resampling of cruises, share of blocks that improve, cells also in the blind test
src=open("pang_score.py").read().split("def rep(")[0]; exec(src); F=ok&(d>=25); r=np.random.default_rng(0)
def boot(g,z,f,n=4000): u,i=np.unique(g[z],return_inverse=True); S={k:np.bincount(i,v[z]**2) for k,v in E.items()}; N=np.bincount(i); v=[f({k:np.sqrt(s[j].sum()/N[j].sum()) for k,s in S.items()}) for j in (r.integers(0,len(u),len(u)) for _ in range(n))]; return f({k:np.sqrt(s.sum()/N.sum()) for k,s in S.items()}),np.quantile(v,(.025,.975))
for t,z in(("25-400",F),("50-400",F&(d>=50))):
    for k in("mean+simple0","mean+simple1"): print(t,k,"minus main (m)",*boot(b,z,lambda q:q[k]-q["mean+ours"]))
    print(t,"both plain minus main",*boot(b,z,lambda q:(q["mean+simple0"]+q["mean+simple1"])/2-q["mean+ours"]))
print("resampling cruises, main %",*boot(c,F,lambda q:100*(1-q["mean+ours"]/q["mean"])))
u,i=np.unique(b[F],return_inverse=True); s=lambda k:np.bincount(i,E[k][F]**2); n=np.bincount(i); g=1-np.sqrt(s("mean+ours")/s("mean")); print("blocks that improve",(g>0).mean().round(3),"median block %",np.median(100*g).round(1)); D=s("mean")-s("mean+ours"); o=np.argsort(-D); print("share of the net gain in best 5 blocks",D[o[:5]].sum()/D.sum()); 
for m in(3,5): k=o[m:]; print("without best",m,100*(1-np.sqrt(s("mean+ours")[k].sum()/s("mean")[k].sum())))
print("every block equal",100*(1-np.sqrt((s("mean+ours")/n).mean()/(s("mean")/n).mean()))); print("lat range",la[F].min(),la[F].max(),"25-50 cells",(F&(d<50)).sum(),">100 km",(F&(d>=100)).sum(),"main bias mean/ours",[round(float(E[k][F].mean()),1) for k in("mean","mean+ours")])
z=F&(d<50); print("25-50 main %",*boot(b,z,lambda q:100*(1-q["mean+ours"]/q["mean"])),{k:round(float(np.sqrt((v[z]**2).mean())),1) for k,v in E.items()},len(np.unique(b[z])))
