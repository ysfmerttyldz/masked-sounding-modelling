from msn import *   # repeat of final4.py with another seed
s=int(sys.argv[1]); D=Data(); m=train(D,2500,B=16,lr=3e-4,init=f"data/msn_r{s}.pt",seed=s+100,log=500,tag=f"final r{s}"); torch.save(m.state_dict(),f"data/msn_rf{s}_s0.pt")
