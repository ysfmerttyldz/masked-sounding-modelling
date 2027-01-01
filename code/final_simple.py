from msn import *   # plain U-Net: the 2,500 further steps of final4.py, on all training soundings
s=int(sys.argv[1]); D=Data(); m=train(D,2500,B=16,lr=3e-4,init=f"data/msn_simple5k_{s}.pt",seed=101+s,log=500,mask="random",reg=False,att=False,tag=f"final simple {s}"); torch.save(m.state_dict(),f"data/msn_fsimple_{s}.pt")
