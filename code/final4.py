from msn import *   # network for the shared test: all training soundings, starts from the main version (which saw fewer of them)
D=Data(); m=train(D,2500,B=16,lr=3e-4,init="data/msn_main.pt",seed=1,log=500,tag="final"); torch.save(m.state_dict(),"data/msn_final_s0.pt")
