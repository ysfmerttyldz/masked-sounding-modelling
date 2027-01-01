# is the error of Transparent Earth regional? mean error per cell of 0.6 degrees, cells with at least 5 sampled points; and a plain average with ours
exec(open("te_score.py").read().split("half=np.isin")[0])
for k in("Transparent Earth","TE with soundings"): E[k+" and ours, average"]=(E[k]+E["mean + ours"])/2
for t,z in(("public 25+",S==1),("blind 25+",S==3),("cruises",S==4)):
    a=np.floor((la+80)/.6).astype(int); o=np.floor((lo+180)/(.6/np.cos(np.radians((a+.5)*.6-80)))).astype(int); _,g=np.unique((a*10000+o)[z],return_inverse=True); n=np.bincount(g); f=n>=5; print(t,"cells",f.sum())
    for k,v in E.items(): e=(v-y)[z]; c=np.bincount(g,e)/n; w=f[g]; print(f"   {k:38} all {np.sqrt((e**2).mean()):6.1f} | in these cells: regional {np.sqrt((c[g][w]**2).mean()):6.1f} detail {np.sqrt(((e-c[g])[w]**2).mean()):6.1f}")
