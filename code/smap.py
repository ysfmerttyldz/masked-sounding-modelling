# plain U-Net that also receives topo_low; in training a simulated older map that does not give the hidden soundings away. usage: smap.py file args
import sys, os, math, numpy as np, torch, msn
i0=msn.Data.__init__; in0=msn.inputs; SIM=[False]
def init(s,*a,**k): i0(s,*a,**k); L=np.load("data/low5.npy"); s.f=torch.cat([s.f.float(),torch.tensor(np.nan_to_num(L)/1000,device=msn.dev)[None]])
def grf(B,lo,hi,dev):   # smooth random fields with unit variance, one width (in cells) per window
    o=torch.empty(B,1,msn.NW,msn.NW,device=dev); sg=torch.exp(torch.rand(B)*math.log(hi/lo)+math.log(lo)).tolist()
    for b in range(B):
        n=max(4,int(round(msn.NW/sg[b]))); x=torch.nn.functional.interpolate(torch.randn(1,1,n+3,n+3,device=dev),size=(msn.NW,msn.NW),mode="bicubic",align_corners=True); o[b]=(x-x.mean())[0]/x.std()
    return o
def inputs(z,vis,f,soundings=True,gravity=True):
    W=1000*f[:,12:13]; x,base=in0(z,vis,f[:,:12],soundings,gravity); v=vis.float()[:,None]
    if SIM[0]:
        B=len(z); I=msn.gauss(torch.nn.functional.pad(base,(25,)*4,mode="replicate"),msn.SIG)[:,:,25:-25,25:-25]; near=(msn.gfast(v,4.)/.06).clamp(max=1)   # 1 where visible soundings are within about 40 km
        a=torch.sigmoid(3*(grf(B,8,40,z.device)+1.2*torch.randn(B,1,1,1,device=z.device))); A=torch.exp(torch.rand(B,1,1,1,device=z.device)*math.log(15)+math.log(20)); W=near*W+(1-near)*(I+a*(W-I)+A*grf(B,5,30,z.device))
    return torch.cat([x,(W+4000)/2000,(W-base)/500],1),base
msn.Data.__init__=init; msn.inputs=inputs; tr0=msn.train
N0=msn.Net; msn.Net=lambda n,**k: N0(30 if n==28 else n,**k)
def train(*a,**k):
    SIM[0]=True
    try: return tr0(*a,**k)
    finally: SIM[0]=False
msn.train=train
if __name__=="__main__": f=sys.argv[1]; sys.argv=sys.argv[1:]; exec(open(f).read())
