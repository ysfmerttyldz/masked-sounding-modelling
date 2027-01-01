# regional depth of further networks at the new cells; no measured depth is used. usage: file name att(0/1)
import re
src=open("score_net.py").read(); i=src.index("Z=np.load(\"data/new26_cells.npz\")"); exec(src[:i])
Z=np.load("data/pang_cells.npz"); w=Z["d"]>=10; np.save(f"data/pang_{name}.npy",run(np.c_[Z["lo"][w],Z["la"][w]].astype("f8")))
