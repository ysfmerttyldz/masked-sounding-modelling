# further training on windows in the Arctic (training soundings only). usage: [smap.py|standard.py] local.py start.pt name steps gravity(1/0) seed
import msn; from msn import *
st,name,steps,gr,seed=sys.argv[1],sys.argv[2],int(sys.argv[3]),bool(int(sys.argv[4])),int(sys.argv[5]); D=Data(); I,J=torch.where(D.tr<0); la=-80+(I.float()+.5)/12; w=la>65; I,J,la=I[w],J[w],la[w]; p=torch.cos(torch.deg2rad(la)); k=torch.multinomial(p[torch.randperm(len(p),device=dev)[:2**23]] if len(p)>2**23 else p,min(300000,len(p)),replacement=True); D.c=torch.stack([la[k],-180+(J[k].float()+.5)/12],1); print(len(la),"training soundings north of 65")
m=msn.train(D,steps,B=16,mask="random",reg=False,att=False,seed=seed,lr=1e-4,log=500,tag=name,init=st,grav=gr); torch.save(m.state_dict(),f"data/msn_{name}.pt")
