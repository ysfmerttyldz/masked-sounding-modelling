# mask of random points without circles; everything else unchanged. usage: nogap.py script args   (dev5.py or final_simple.py)
import sys, math, torch, msn
_b=msn.Data.batch
def batch(s,B,mask="track"):
    if mask!="none": return _b(s,B,mask)
    dev=msn.dev; c=s.c[torch.randint(len(s.c),(B,),device=dev)]; c=torch.stack([(c[:,0]+4*(torch.rand(B,device=dev)-.5)).clamp(-78,78),c[:,1]],1); ang=torch.rand(B,device=dev)*2*math.pi; fl=torch.where(torch.rand(B,device=dev)<.5,-1.,1.)
    i,j,ok=s.idx(c,ang,fl); z=torch.where(ok,s.tr[i,j],9e4); f=s.f[:,i,j].transpose(0,1).float(); known=z<0; keep=torch.rand(B,msn.NW,msn.NW,device=dev)<torch.exp(-torch.rand(B,1,1,device=dev)*5)*.6
    return z,known&keep,known&~keep,f
msn.Data.batch=batch
if __name__=="__main__": f=sys.argv[1]; sys.argv=sys.argv[1:]; exec(open(f).read())
