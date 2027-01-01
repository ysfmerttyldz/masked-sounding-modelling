from msn import *   # the 2,500 further steps on all training soundings
n,s,mk=sys.argv[1],int(sys.argv[2]),sys.argv[3]; D=Data(); m=train(D,2500,B=16,lr=3e-4,init=f"data/msn_{n}5k_{s}.pt",seed=101+s,log=500,mask=mk,reg=False,att=False,tag=f"final {n} {s}"); torch.save(m.state_dict(),f"data/msn_f{n}_{s}.pt")
