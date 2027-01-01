import json,os,hashlib,subprocess,urllib.request as u,yaml
R="omalled/transparent-earth-data"; v="3338d0764b1b0d49979684a86fb84a6690e23f92"; d=json.load(u.urlopen(u.Request(f"https://huggingface.co/api/datasets/{R}/revision/{v}?blobs=true",headers={"User-Agent":"research-client"}),timeout=40)); S={x["rfilename"]:x for x in d["siblings"]}
for p in sorted({m["path"] for m in yaml.safe_load(open("te_code/src/configs/bigbase5/v06_evaluation.yaml",encoding="utf8"))["data"]["modalities"]}):
    o="te_data/tables/"+p
    if os.path.exists(o): continue
    x=S.get(p)
    if not x: print("NOT IN DATASET",p); continue
    if x["size"]>2e8: print("large, separate",p); continue
    os.makedirs(os.path.dirname(o),exist_ok=True); r=subprocess.run(["curl","-sfL","--retry","3","-m","100","-A","research-client","-o",o,f"https://huggingface.co/datasets/{R}/resolve/{v}/{p}"]).returncode; h=(x.get("lfs") or {}).get("sha256"); print(p,round(x["size"]/1e6,1),"MB","ok" if r==0 and (not h or hashlib.sha256(open(o,"rb").read()).hexdigest()==h) else "BAD",flush=True)
