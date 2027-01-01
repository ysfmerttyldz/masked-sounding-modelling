import json,urllib.request,hashlib,os,sys
from concurrent.futures import ThreadPoolExecutor
W=sys.argv[1:]; F=json.load(urllib.request.urlopen("https://api.figshare.com/v2/articles/30971977"))["files"]
def get(f):
    p="bench/"+f["name"]; h=hashlib.md5()
    if os.path.exists(p) and os.path.getsize(p)==f["size"]:
        with open(p,"rb") as i:
            while b:=i.read(1<<22): h.update(b)
    else:
        with urllib.request.urlopen(f["download_url"]) as r,open(p,"wb") as o:
            while b:=r.read(1<<20): o.write(b); h.update(b)
    print(f["name"],round(f["size"]/1e6),"MB","OK" if h.hexdigest()==f["computed_md5"] else "MD5 MISMATCH",flush=True)
S=[f for f in F if f["name"] in W]; print("total",round(sum(f["size"] for f in S)/1e9,2),"GB"); list(ThreadPoolExecutor(4).map(get,S))
