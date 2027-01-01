# downloads the selected raw files into a new folder; no file is opened
import sys; sys.path.insert(0,"."); import strip
import json,os,time,numpy as np,urllib.request,urllib.error,concurrent.futures as cf,shutil
O=json.load(open("data/pang_files.json")); Z=np.load("data/pang_track.npz"); far=np.unique(Z["F"][Z["d"]>30]); D="pangaea_raw"; os.makedirs(D,exist_ok=True); err=[]
def g(j):
    c,n,f=O[j][0],O[j][1],O[j][8]; assert os.path.basename(f)==f and f.endswith((".all",".s7k")),f
    p=f"{D}/{n}__{f}"
    if os.path.exists(p): return 0
    for a in range(12):
        if shutil.disk_usage(".").free<6e9: raise SystemExit("disk nearly full")
        try:
            with urllib.request.urlopen(urllib.request.Request(f"https://download.pangaea.de/dataset/{n}/files/{f}",headers={"User-Agent":"research-script/1.0"}),timeout=900) as r, open(p+".part","wb") as w: shutil.copyfileobj(r,w,1<<20); L=int(r.headers.get("Content-Length") or -1)
            s=os.path.getsize(p+".part")
            if s==L:
                if p.endswith(".all"): strip.strip_all(p+".part")
                else: strip.strip_s7k(p+".part")
                os.replace(p+".part",p); return s
            m=f"size {s} of {L}"
        except urllib.error.HTTPError as e:
            m=e.code
            if m in(401,403,404): break
            time.sleep(int(e.headers.get("Retry-After") or 0) if (e.headers.get("Retry-After") or "0").isdigit() else 0)
        except Exception as e: m=repr(e)[:80]
        time.sleep(min(300,20*(a+1)))
    err.append((c,f,m)); return 0
far=sorted(far,key=lambda j:(O[j][8].endswith("s7k"),O[j][0].startswith("SO308/1"),j)); far.insert(0,next(j for j in far if O[j][8].endswith("s7k"))); far=list(dict.fromkeys(far)); t=time.time(); b=0
with cf.ThreadPoolExecutor(4) as ex:
    for k,s in enumerate(ex.map(g,far)):
        b+=s
        if k%20==19: print(k+1,round(b/1e9,2),"GB",int(time.time()-t),"s, errors",len(err),flush=True)
print("DONE",len(far)-len(err),"files",round(b/1e9,2),"GB",int(time.time()-t),"s"); [print(*e) for e in err]
