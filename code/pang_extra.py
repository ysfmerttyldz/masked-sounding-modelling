import json,numpy as np,netCDF4 as nc
from scipy.spatial import cKDTree
O=json.load(open("data/pang_files.json")); Z=np.load("data/pang_track.npz"); s=nc.Dataset("data/topo_ship.nc")["z"]; w=Z["d"]<8; la,lo,F=Z["la"][w],Z["lo"][w],Z["F"][w]; S=np.zeros((9600,21600),bool)
for i in range(0,9600,800): S[i:i+800]=np.ma.filled(s[i:i+800],np.nan)<0
hit=S[np.clip(np.floor((la+80)*60).astype(int),0,9599),np.floor((lo+180)*60).astype(int)%21600]; n=np.bincount(F,hit,len(O)); t=0
for ship,cr in(("Sonne",("SO308/1","SO308/2")),("Meteor",("M217/3","M211","M205","M217/1")),("Polarstern",("PS145/2","PS146","PS151"))):
    j=[k for k in np.argsort(-n) if O[k][0] in cr and O[k][2]>="2024-10-11" and n[k]>=3]; pick=[]; seen={}
    for k in j:
        if seen.get(O[k][0],0)<2 and len(pick)<4 and all(abs(O[k][3]-O[q][3])+abs(O[k][4]-O[q][4])>2 for q in pick): pick.append(k); seen[O[k][0]]=seen.get(O[k][0],0)+1
    for k in pick: print(ship,O[k][0],O[k][8],O[k][7],"track cells with training sounding",int(n[k]),round(O[k][3],1),round(O[k][4],1))
