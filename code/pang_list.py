# lists PANGAEA multibeam data sets (title, dates, box); no depth is requested
import urllib.request,urllib.parse,json,re
def g(u): return urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":"research-script/1.0"}),timeout=60).read().decode("utf8","replace")
R={}
for q in('multibeam bathymetry raw data entire dataset','multibeam bathymetry raw data SONNE','multibeam bathymetry raw data MERIAN','multibeam bathymetry raw data METEOR','multibeam bathymetry raw data POLARSTERN'):
    for o in range(0,500,100):
        try: d=json.loads(g("https://www.pangaea.de/advanced/search.php?"+urllib.parse.urlencode(dict(q=q,count=100,offset=o,mindate="2024-10-11"))))
        except Exception as e: print(q,o,e); break
        for r in d.get("results",[]): R[r["URI"]]=re.sub("<[^>]+>"," ",r["html"])
        if len(d.get("results",[]))<100: break
    print(q,d.get("totalCount"),len(R))
json.dump(R,open("data/pang_list.json","w"))
for u,h in R.items():
    if re.search("multibeam|bathym",h,re.I): print(u,re.sub(r"\s+"," ",h)[:230])
