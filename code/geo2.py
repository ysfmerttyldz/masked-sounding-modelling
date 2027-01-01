exec(open("conf4rep.py").read().split("print(n,")[0])
def G(v,J): return np.exp(np.mean([.5*np.log(np.bincount(si[(d>=a)&(d<b)],v[(d>=a)&(d<b)],n)[J].sum(1)/np.bincount(si[(d>=a)&(d<b)],minlength=n)[J].sum(1)) for a,b in B],0))
for m in E: print("new sites geometric mean",m,G(E[m],J).round(1))
h=100*(1-G(E["MSN"],I)/G(E["G1"],I)); h=h[np.isfinite(h)]; print("MSN vs G1",100*(1-G(E["MSN"],J)/G(E["G1"],J)),np.quantile(h,[.025,.975]).round(1))
