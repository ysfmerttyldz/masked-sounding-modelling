# sizes and footers of the large tables (only the last bytes are read)
import json,urllib.request as u
H={"User-Agent":"research-client"}; R="omalled/transparent-earth-data"; d=json.load(u.urlopen(u.Request(f"https://huggingface.co/api/datasets/{R}?blobs=true",headers=H),timeout=40))
for x in sorted(d["siblings"],key=lambda x:-(x.get("size") or 0))[:14]: print(x["rfilename"],round(x["size"]/1e9,2))
print([x["rfilename"] for x in d["siblings"] if not x["rfilename"].endswith(".parquet")][:40])
