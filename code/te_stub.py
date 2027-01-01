import sys,types; m=types.ModuleType("torch.utils.tensorboard"); m.SummaryWriter=object; sys.modules["torch.utils.tensorboard"]=m   # only the training log needs it
r=types.ModuleType("resource"); r.RLIMIT_NOFILE=7; r.getrlimit=lambda k:(65536,65536); r.setrlimit=lambda k,v:None; r.RLIM_INFINITY=-1; r.error=OSError; sys.modules["resource"]=r   # Unix only, file limit
