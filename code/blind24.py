import numpy as np
from scipy.ndimage import maximum_filter
s=open("blindscore.py").read(); exec(s[:s.index('rep("25-400')])   # same data, errors and score function
N=np.load("data/tid24.npz")["N"]; X=maximum_filter(N,(3,3),mode=("nearest","wrap")); i=np.floor((la+90)*60).astype(int); j=np.floor((lo+180)*60).astype(int); new=X[i,j]==0; print("cells with no direct sounding in GEBCO_2024 in or next to them:",new.sum(),"share",new.mean().round(3))
for t,a,c in(("NEW 25-400 km",25,999),("NEW 10-25 km",10,25),("NEW 25-50 km",25,50),("NEW 50-400 km",50,999)): rep(t,ok&new&(d>=a)&(d<c))
rep("ALREADY IN 2024, 25-400 km",ok&~new&(d>=25))
