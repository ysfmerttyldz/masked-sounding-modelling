# reader against the start depth and position that PANGAEA lists for the same file (no map, no prediction)
import csv,io,os,glob,urllib.request,numpy as np,rawmb,concurrent.futures as cf,collections
F=[f for f in glob.glob("pangaea_raw/*") if f.endswith((".all",".s7k"))]; by=collections.defaultdict(list); [by[os.path.basename(f).split("__")[0]].append(f) for f in F]
def g(n):
    x=urllib.request.urlopen(urllib.request.Request(f"https://doi.pangaea.de/10.1594/PANGAEA.{n}?format=textfile",headers={"User-Agent":"research-script/1.0"}),timeout=80).read().decode("utf8"); R=csv.DictReader(io.StringIO(x[x.find("*/")+2:].lstrip("\r\n")),delimiter="\t",quoting=csv.QUOTE_NONE); return n,{r["Binary"]:r for r in R}
for n,T in cf.ThreadPoolExecutor(3).map(g,by):
    o=[]
    for f in sorted(by[n])[::max(1,len(by[n])//12)]:
        r=T[os.path.basename(f).split("__")[1]]; a=(rawmb.all_(f)[0] if f.endswith("all") else rawmb.s7k_xyz(f))
        try: z=float(r["File start depth [m]"]); la,lo=float(r["File start latitude"]),float(r["File start longitude"])
        except ValueError: continue
        s=np.hypot((a[:,0]-la)*111.2,(a[:,1]-lo)*111.2*np.cos(np.radians(la))); k=s<1
        if k.sum()>5: o.append((100*(np.median(-a[k,2])/z-1),s.min()))
    o=np.array(o); print(n,"files",len(o),"depth against listed start depth, median %.2f%%, largest %.2f%%"%(np.median(o[:,0]),abs(o[:,0]).max()) if len(o) else "none")
