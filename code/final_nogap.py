from msn import *   # plain U-Net: the 2,500 further steps of final4.py, on all training soundings
s=int(sys.argv[1]); D=Data(); m=train(D,2500,B=16,lr=3e-4,init=f"data/msn_gsimple5k_{s}.pt",seed=101+s,log=500,mask="none",reg=False,att=False,tag=f"final no gaps {s}"); torch.save(m.state_dict(),f"data/msn_fgsimple_{s}.pt")
