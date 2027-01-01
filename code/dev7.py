# dev5.py, but every training window contains at least one target; windows without a target are drawn again
import msn, torch
_b=msn.Data.batch; cnt=[0,0]
def _n(s,B,mask="track"):
    P=[]; n=0
    while n<B:
        o=_b(s,B,mask); k=o[2].flatten(1).any(1); cnt[0]+=len(k); cnt[1]+=int(k.sum()); P.append([x[k] for x in o]); n+=int(k.sum())
    return tuple(torch.cat([p[i] for p in P])[:B] for i in range(4))
msn.Data.batch=_n
if __name__=="__main__": exec(open("dev5.py").read()); print("windows drawn and used",cnt)
