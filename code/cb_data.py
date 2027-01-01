import sys; sys.argv=["x","none"]; src0=open("cb_f.py").read(); exec(src0[:src0.index("def rep(")])
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; plt.rcParams.update({"font.family":"Arial","font.size":8,"axes.spines.top":False,"axes.spines.right":False})
R=6371; pr=lambda la,lo:(R*2*np.tan(np.radians(90-la)/2)*np.sin(np.radians(lo+135)),-R*2*np.tan(np.radians(90-la)/2)*np.cos(np.radians(lo+135)))
x0,y0=pr(75.9,-122.5); x1,y1=pr(77.6,-136.); t=np.linspace(0,1,120); x=x0+(x1-x0)*t; yy=y0+(y1-y0)*t; r=np.hypot(x,yy); la=90-2*np.degrees(np.arctan(r/2/R)); lo=np.degrees(np.arctan2(x,-yy))-135; L=t*np.hypot(x1-x0,y1-y0)
ln=np.c_[lo,la]; a=run(ln); m.load_state_dict(torch.load("data/msn_locng2000_0.pt")); p0=msn.predict; predict=lambda *q,**k:p0(*q,grav=False,**k); b=run(ln); gi=lambda A:np.nan_to_num(A)[((la+80)*12).astype(int),((lo+180)*12).astype(int)%4320]; Z=np.load("data/g5.npz")
T=torch.tensor(np.where(g>0,0,g)[None,None,1700:,:],dtype=torch.float32); w1=gi(g)
E1=M-T1+np.load("data/arc_loc2000_0.npz")["t"][z]-y; E5=M-y; px,py=pr(p[:,1],p[:,0]); S=D.full.cpu().numpy(); I,J=np.where((S<0)&(LA[:,None]>71)&(LO[None]>-165)&(LO[None]<-105)); sx,sy=pr(LA[I],LO[J]); I2,J2=np.where((g>0)&(LA[:,None]>70)&(LO[None]>-170)&(LO[None]<-95)); lx,ly=pr(LA[I2],LO[J2])

near=np.abs((px-x0)*(y1-y0)-(py-y0)*(x1-x0))/np.hypot(x1-x0,y1-y0)<12; al=((px-x0)*(x1-x0)+(py-y0)*(y1-y0))/np.hypot(x1-x0,y1-y0); q=near&(al>0)&(al<L[-1]); np.savez('data/fig_canada.npz',e1=E1,e5=E5,px=px,py=py,sx=sx,sy=sy,lx=lx,ly=ly,x=x,y=yy,L=L,w1=w1,a=a,b=b,al=al[q],yy=y[q])
