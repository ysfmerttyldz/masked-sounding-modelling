# where 20-75 N fails; and the system with the published mean kept at 20-75 N (explanatory)
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open("system.py").read())
z=far&(la>=20)&(la<75); rep("all public 20-75N",P,Ep,z); e0,e1=Ep[0]["mean"],Ep[0]["ours"]; b=blk(P["pla"].astype("f8"),P["plo"].astype("f8")); u,g=np.unique(b[z],return_inverse=True); s0,s1=np.bincount(g,e0[z]**2),np.bincount(g,e1[z]**2); n=np.bincount(g); dl=s1-s0; o=np.argsort(-dl); print("blocks",len(u),"ours better in",int((dl<0).sum()),"extra squared error total",dl.sum().round(-4))
for i in list(o[:5])+list(o[-5:]): k=np.where(z)[0][g==i]; print(f"  lat {la[k].mean():.0f} lon {P['plo'][k].mean():.0f} n {n[i]} half {'A' if pA[k[0]] else 'B'} mean {np.sqrt(s0[i]/n[i]):.0f} ours {np.sqrt(s1[i]/n[i]):.0f} bias mean {e0[k].mean():.0f} ours {e1[k].mean():.0f} share of extra {dl[i]/dl[dl>0].sum():.2f}")
for c in(1,2,3): kk=np.isin(g,o[c:]); r=lambda s:np.sqrt(s[o[c:]].sum()/n[o[c:]].sum()); print("without the worst",c,"mean",r(s0).round(1),"ours",r(s1).round(1))
for D,E in [(P,e) for e in Ep]+[(B,Eb),(C,Ec)]: l=D["pla"]; E["S4"]=np.where((l>=20)&(l<75),E["mean"],E["S1"]); E["S5"]=np.where(l>=20,E["mean"],E["ours"])
for t,D,E,q in(("all half B 25+",P,Ep,~pA&far),("blind 25+",B,Eb,B["pd"]>=25),("cruises",C,Ec,(C["pd"]>=25)&(C["pd"]<400)),("all public 25+",P,Ep,far)): rep(t,D,E,q)
