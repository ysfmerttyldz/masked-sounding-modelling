import net; from net import *
LIM=np.cos(600/6371)
def loadr(tag):
    R=[np.load(f) for f in sorted(glob.glob(f"data/real_{tag}_?.npz"))]; d={k:np.concatenate([r[k] for r in R]) for k in R[0].files}; d["w10"]=d["te"]&(d["dist"]>=10); return d
def neard(d):   # distance of every predicted point, and of the centre, to the nearest block of soundings (km)
    t=d["tok"]; k=(np.arange(t.shape[1])[None]<d["nt"][:,None])&(t[...,5]==0); Q=np.c_[X[q],Y[q]]
    return np.stack([np.where(k[i][None],np.hypot(Q[:,None,0]-t[i][None,:,0],Q[:,None,1]-t[i][None,:,1]),1e4).min(1) for i in range(len(t))]), np.maximum(np.where(k,np.hypot(t[...,0],t[...,1]),1e4).min(1),8)
def prep(d,local):   # same inputs for old gaps, new gaps and the shared cells
    nd,c0=neard(d); e={**d,"D":np.minimum(c0,1000)}; A=tensors(e)
    if local: x=torch.tensor(np.log(np.clip(nd,10,1000)/50),dtype=torch.float32,device=dev)[...,None]; A["cf"]=torch.cat([A["cf"],x],2)
    return A
class Cross(nn.Module):   # attention that depends on the distance between the point and the soundings
    def __init__(s,h,n): super().__init__(); s.n=n; s.q=nn.Linear(h,h); s.kv=nn.Linear(h,2*h); s.o=nn.Linear(h,h); s.b=nn.Parameter(torch.tensor([0.,.5,1.,2.]))
    def forward(s,h,t,dd,mask):
        B,Q,H=h.shape; K=t.shape[1]; r=lambda x,m:x.reshape(B,m,s.n,-1).transpose(1,2); k,v=s.kv(t).chunk(2,-1); a=r(s.q(h),Q)@r(k,K).transpose(-1,-2)/(H//s.n)**.5
        a=(a-s.b[None,:,None,None]*torch.log(dd[:,None]+.1)).masked_fill(~mask[:,None,None],-1e4 if a.dtype==torch.float16 else -1e9).softmax(-1); return s.o((a@r(v,K)).transpose(1,2).reshape(B,Q,H))
class GateD(Gate):
    def __init__(s,n,att): super().__init__(n,att); s.ca=None; s.cr=Cross(64,4)
    def forward(s,b,R):
        h=s.q(b["cf"]); t=s.enc(s.t(torch.cat([b["tk"],b["xy"]@R],-1)),src_key_padding_mask=~b["w"]); dd=torch.cdist(QX[None].expand(len(h),-1,-1),b["xy"]); h=h+s.cr(h+s.pq(QX@R)[None].expand(len(h),-1,-1),t,dd,b["w"])
        return (s.o(h).softmax(-1)*b["P"].transpose(1,2)).sum(-1)+300*s.d(h)[...,0]
def cat(a,b): return {k:torch.cat([a[k],b[k]]) for k in a}
def fit(A,tr,B,te,local,**k): net.Gate=GateD if local else Gate; r=net.fit_predict(A,tr,B,te,1,**k); net.Gate=Gate; return r
