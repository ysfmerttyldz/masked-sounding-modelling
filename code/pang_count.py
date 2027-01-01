# positions and dates of raw multibeam files at PANGAEA; depth columns are dropped unread
import json,re,time,urllib.request,urllib.error,csv,io,html
L=json.load(open("data/pang_list.json")); O=[]
for u,h in L.items():
    t=re.sub(r"\s+"," ",h)
    if not re.search("Multibeam bathymetry raw",t) or not re.search("EM ?122|EM ?124|Hydrosweep",t): continue
    n=u.split(".")[-1]; c=(re.findall(r"during cruise ([A-Z]+ ?\d+[/\-_\d]*)",t) or ["?"])[0]; x=None
    for a in range(3):
        try: x=urllib.request.urlopen(urllib.request.Request(f"https://doi.pangaea.de/10.1594/PANGAEA.{n}?format=textfile",headers={"User-Agent":"research-script/1.0"}),timeout=120).read().decode("utf8"); break
        except urllib.error.HTTPError as e: err=e.code; time.sleep(5)
        except Exception as e: err=repr(e)[:80]; time.sleep(5)
    time.sleep(1)
    if x is None: print(c,n,"not read",err); continue
    i=x.find("*/"); H=x[:i]; R=list(csv.DictReader(io.StringIO(x[i+2:].lstrip("\r\n")),delimiter="\t",quoting=csv.QUOTE_NONE)); k=0
    f=lambda r,*q: next((r[z] for z in r if z and all(w in z.lower() for w in q) and r[z]),"")
    b=0
    for r in R:
        try: la0,lo0,la1,lo1=(float(f(r,"file",s,w)) for s in("start","stop") for w in("latitude","longitude"))
        except ValueError:
            try: la0,lo0=float(r["Latitude"]),float(r["Longitude"]); la1,lo1=la0,lo0
            except Exception: continue
            if "raw" not in f(r,"content").lower(): continue
        O.append([c,n,f(r,"file","start","date") or r.get("Date/Time",""),la0,lo0,la1,lo1,f(r,"size"),f(r,"binary") ]); k+=1
    lic=re.search(r"License:\s*([^(]*)",H); print(c,n,"files",k,"of",len(R),"|",(lic.group(1).strip() if lic else "?"),"|",O[-1][2] if k else "")
json.dump(O,open("data/pang_files.json","w"))
