# one smooth map of the soundings as the only input on soundings. usage: smooth.py hide|all file args
import sys, torch, torch.nn.functional as F, msn
i0=msn.inputs
def inputs(z,vis,f,soundings=True,gravity=True):
    x,b=i0(z,vis,f); p=lambda q:F.pad(q,(80,)*4,mode="replicate"); b=msn.gauss(p(b),msn.SIG)[:,:,80:-80,80:-80]; n=x.shape[1]-f.shape[1]
    x=torch.cat([(b+4000)/2000,torch.zeros_like(x[:,1:n-2]),x[:,n-2:]],1); return x,b
msn.inputs=inputs
if __name__=="__main__":
    how,f=sys.argv[1:3]; sys.argv=sys.argv[2:]
    if how=="all": import nohide
    exec(open(f).read())
