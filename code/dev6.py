# dev5.py, but sediment thickness and crustal age are set to zero in training and in the test
import msn
_f=msn.inputs
def _g(z,vis,f,*a,**k): f=f.clone(); f[:,7:11]=0; return _f(z,vis,f,*a,**k)
msn.inputs=_g
if __name__=="__main__": exec(open("dev5.py").read())
