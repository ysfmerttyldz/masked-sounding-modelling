# small tables, benchmark points and text model for Transparent Earth; stops if less than 9 GB would stay free
import json,hashlib,os,shutil,subprocess,sys,urllib.request as u
H={"User-Agent":"research-client"}; J=lambda a:json.load(u.urlopen(u.Request("https://huggingface.co/api/"+a+"?blobs=true",headers=H),timeout=40))
what=sys.argv[1]; out=f"te_data/{what}"
if what=="tables": R="datasets/omalled/transparent-earth-data"; ok=lambda n,z:(n.startswith("data/parquet/") and z<1e9) or "paper1_gebco_test" in n or n.startswith("modality_catalog")
else: R="google/embeddinggemma-2"; ok=lambda n,z:True
d=J(R if what=="tables" else "models/"+R); rev=d["sha"]; F=[x for x in d["siblings"] if ok(x["rfilename"],x.get("size") or 0)]; print(len(F),"files",round(sum(x.get("size") or 0 for x in F)/1e9,2),"GB, revision",rev,flush=True); bad=0
for x in F:
    n=x["rfilename"]; assert ".." not in n and not n.startswith("/"); p=f"{out}/{n}"; z=x.get("size") or 0
    if os.path.exists(p) and os.path.getsize(p)==z: continue
    if shutil.disk_usage(".").free-z<9e9: print("STOP: disk",flush=True); sys.exit(1)
    os.makedirs(os.path.dirname(p),exist_ok=True); r=subprocess.run(["curl","-sfL","--retry","3","-m","900","-A","research-client","-o",p,f"https://huggingface.co/{R}/resolve/{rev}/{n}"]).returncode
    h=(x.get("lfs") or {}).get("sha256")
    if r or os.path.getsize(p)!=z or (h and hashlib.sha256(open(p,"rb").read()).hexdigest()!=h): bad+=1; print("BAD",n,flush=True)
print(what,"DONE, bad files:",bad)
