# standard training: gravity, geology and the wide map as inputs, soundings minus wide map as target, nothing hidden and no sounding as input. usage: file args
import sys, os, numpy as np, torch, msn, nohide
if not os.path.exists("data/low5.npy"):
    import netCDF4; z=np.asarray(netCDF4.Dataset("bench/topo_low.nc")["z"][:],"f4"); np.save("data/low5.npy",z.reshape(1920,5,4320,5).mean((1,3)))
i0=msn.Data.__init__
def init(s,*a,**k): i0(s,*a,**k); L=np.load("data/low5.npy"); s.f=torch.cat([s.f.float(),torch.tensor(np.nan_to_num(L)/1000,device=msn.dev)[None]])
def inputs(z,vis,f,soundings=True,gravity=True):
    base=1000*f[:,12:13]; f=f[:,:12]; n=len(msn.SC); land=(z>0)&(z<8e4); O=torch.zeros_like(base); return torch.cat([(base+4000)/2000,O.expand(-1,2*n+1,-1,-1),land.float()[:,None],torch.where(land,z,0.)[:,None]/1000,f],1),base
msn.Data.__init__=init; msn.inputs=inputs
if __name__=="__main__": f=sys.argv[1]; sys.argv=sys.argv[1:]; exec(open(f).read())
