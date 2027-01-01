# figures of the paper, common style: closed axes, no grid lines, thin coast lines, Robinson maps, aligned panels
import sys; A0=sys.argv[1:]; s_=open("figs7.py",encoding="utf8").read(); sys.argv=["x"]; exec(s_[:s_.index("def tests()")]); from matplotlib.colors import ListedColormap,BoundaryNorm; from matplotlib.lines import Line2D; from scipy.ndimage import gaussian_filter
plt.rcParams.update({"font.size":7,"axes.titlesize":7.5,"axes.labelsize":7,"xtick.labelsize":6.5,"ytick.labelsize":6.5,"legend.fontsize":6.5,"axes.spines.top":True,"axes.spines.right":True,"axes.edgecolor":"#222","axes.linewidth":.5,"xtick.major.size":2.2,"ytick.major.size":2.2,"xtick.major.width":.5,"ytick.major.width":.5,"legend.frameon":False}); LAND="#d2d2d2"; mi=lambda v:f"{v:g}".replace("-","−")
def L(f,x,y,l,t="",dx=.13): f.text(x/W_,y/H_,l,fontsize=8.5,fontweight="bold",va="baseline",ha="left",color=INK); f.text((x+dx)/W_,y/H_,t,fontsize=7.5,va="baseline",ha="left",color=INK)
def fig(w,h): global W_,H_; W_,H_=w,h; return plt.figure(figsize=(w,h))
def ax(f,x,y,w,h): return f.add_axes([x/W_,y/H_,w/W_,h/H_])
def cbar(f,I,x,y,w,h,t,lab,o="vertical",ext="neither",labs=None): a=ax(f,x,y,w,h); b=f.colorbar(I,cax=a,orientation=o,extend=ext); b.set_ticks(t,labels=labs or [mi(v) for v in t]); b.outline.set_linewidth(.5); b.set_label(lab,fontsize=6.5,labelpad=2); a.tick_params(labelsize=6,length=1.8,pad=1.5,width=.5); b.minorticks_off(); return b
RX=np.array([1,.9986,.9954,.99,.9822,.973,.96,.9427,.9216,.8962,.8679,.835,.7986,.7597,.7186,.6732,.6213,.5722,.5322]); RY=np.array([0,.062,.124,.186,.248,.31,.372,.434,.4958,.5571,.6176,.6769,.7346,.7903,.8435,.8936,.9394,.9761,1])
def rob(lo,la): a=abs(np.asarray(la,float)); return .8487*np.interp(a,np.arange(0,91,5),RX)*np.radians(lo),1.3523*np.interp(a,np.arange(0,91,5),RY)*np.sign(la)
LT=77; YM=float(rob(0,LT)[1]); XM=.8487*np.pi
def land():
    global LD
    if "LD" not in globals(): s=np.load("data/g5.npz")["ship"]; m=(np.nan_to_num(s,nan=-1)>0).astype("f4"); LD=m.reshape(960,2,2160,2).mean((1,3)); from scipy.ndimage import binary_closing; LAT=-80+(np.arange(960)+.5)/6; c=binary_closing(np.pad(LD>.5,((20,20),(0,0)),mode="edge"),np.ones((15,1)))[20:-20]; h=abs(LAT)>72; LD[h]=np.maximum(LD,c)[h]; q=np.where((LAT<-70)&(LAT>-76.5))[0]; on=(LD[q]>.5).any(0); lo_=LAT<-75.5; LD[np.ix_(lo_,on)]=1
    return LD
def globe(f,x,y,w,sea="white"):
    a=ax(f,x,y,w,w*YM/XM); a.axis("off"); a.set_xlim(-XM*1.003,XM*1.003); a.set_ylim(-YM*1.006,YM*1.006); q=np.linspace(-LT,LT,161); e=np.r_[np.c_[rob(np.full(161,-180.),q)],np.c_[rob(np.full(161,180.),q)][:, ::1]] if 0 else None
    l,lb=rob(np.full(161,-180.),q),rob(np.full(161,180.),q[::-1]); P=np.c_[np.r_[l[0],lb[0]],np.r_[l[1],lb[1]]]; a.add_patch(plt.Polygon(P,closed=True,fc=sea,ec="none",zorder=0)); a.add_patch(plt.Polygon(P,closed=True,fc="none",ec="#222",lw=.5,zorder=9))
    m=land(); oe,ae=-180+np.arange(2161)/6,-80+np.arange(961)/6; X,Y=rob(*np.meshgrid(oe,ae)); a.pcolormesh(X,Y,np.where(m>.5,1.,np.nan),cmap=ListedColormap([LAND]),rasterized=True,zorder=2); X,Y=rob(*np.meshgrid((oe[1:]+oe[:-1])/2,(ae[1:]+ae[:-1])/2)); a.contour(X,Y,gaussian_filter(m,.8,mode="nearest"),[.5],colors="#4a4a4a",linewidths=.25,zorder=4); return a
def cells(a,la,lo,V,st,**k): # values on a grid of st degrees
    ae=np.arange(-80,80+st/2,st); oe=np.arange(-180,180+st/2,st); return a.pcolormesh(*rob(*np.meshgrid(oe,ae)),V,rasterized=True,**k)
def sq(a,z,ld,cm,lo,hi,ext=80): I=im(a,z,ld,cm,lo,hi,None,ext); [p.set_linewidth(.5) for p in a.spines.values()]; return I
def method():
    Z=np.load("data/fig1.npz"); M=np.load("data/figmaps.npz"); f=fig(5.5,4.0); ld=Z["land"]; al,vi,p,g=(Z[k] for k in("al","vi","p","g")); hid=np.where(np.isfinite(al)&~np.isfinite(vi),al,np.nan); lo,hi=-5500,0
    for y,h,c in((2.07,1.91,"#eef3f9"),(.02,1.97,"#f7f3ee")): f.patches.append(FancyBboxPatch((.02/W_,y/H_),5.46/W_,h/H_,transform=f.transFigure,boxstyle="round,pad=0,rounding_size=.012",fc=c,ec="none",mutation_aspect=W_/H_,zorder=-5))
    L(f,.1,3.81,"a","Training: hide soundings and recover them"); s=1.06; y=2.5; X=[.1,1.27,3.0,4.3]
    for d in(.07,.035): b=ax(f,X[1]+d,y+d,s,s); b.set_xticks([]); b.set_yticks([]); b.set_facecolor("#c9d8ea" if d>.05 else "#e6d3c3")
    for x,z,t,c,l,u in zip(X,(vi,g,p,hid),("Visible soundings","Gravity and geology","Predicted depth","Hidden soundings"),(DEEP,"RdBu_r",DEEP,DEEP),(lo,-60,lo,lo),(hi,60,hi,hi)): a=ax(f,x,y,s,s); I=sq(a,z,ld,c,l,u); J=I if c is DEEP else None; f.text((x+s/2)/W_,(y+s+(.1 if x==X[1] else .05))/H_,t,ha="center",va="bottom",fontsize=7); K=J or K if "K" in dir() and J is None else J
    n=ax(f,2.5,y+.08,.37,.9); n.set_xlim(0,1); n.set_ylim(-.5,.5); n.axis("off"); hs=(.9,.64,.42,.24); w=.085
    for x,q in zip((0,.115,.23,.345),hs): [n.add_patch(plt.Rectangle((a0,-q/2),w,q,fc=c,ec="none")) for a0,c in((x,"#8db9ea"),(1-w-x,B_))]
    n.add_patch(plt.Rectangle((.455,-.12),.09,.24,fc="#0b3c7d",ec="none")); f.text(2.685/W_,(y+s+.05)/H_,"Network",ha="center",va="bottom",fontsize=7); ym=(y+s/2)/H_
    ar=lambda x0,x1,yy=ym,st="-|>",c="#222",**k:f.patches.append(FancyArrowPatch((x0/W_,yy),(x1/W_,yy),transform=f.transFigure,arrowstyle=st,mutation_scale=6,color=c,lw=.8,shrinkA=0,shrinkB=0,**k)); ar(2.4,2.49); ar(2.88,2.985); ar(4.075,4.285,st="<|-|>",c="#c4501a"); f.text(4.18/W_,(y-.06)/H_,"loss only at the hidden soundings",ha="center",va="top",fontsize=6.5,color="#b3440f"); cbar(f,K,.3,y-.13,1.9,.05,[-5000,-4000,-3000,-2000,-1000,0],"Depth (km)","horizontal",labs=["−5","−4","−3","−2","−1","0"])
    L(f,.1,1.82,"b","Use: replace the regional depth of a published map"); s=1.3; y=.2; X=[.1,1.6,3.1]; ld=M["cland"]; lo,hi=np.nanpercentile(M["cd"],[1,99]); R=[]
    for x,z,t,c,l,u in zip(X,(M["cd"],M["cc"],M["cn"]),("Published map","Change of the regional depth","Corrected map"),(DEEP,DIV,DEEP),(lo,-400,lo),(hi,400,hi)): a=ax(f,x,y,s,s); R.append(sq(a,z,ld,c,l,u)); f.text((x+s/2)/W_,(y+s+.05)/H_,t,ha="center",va="bottom",fontsize=7)
    for x,t in((1.5,"+"),(3.0,"=")): f.text(x/W_,(y+s/2)/H_,t,ha="center",va="center",fontsize=11,color="#222")
    cbar(f,R[0],4.47,y,.06,s,[-5000,-4000,-3000],"Depth (km)",labs=["−5","−4","−3"]); cbar(f,R[1],4.95,y,.06,s,[-400,-200,0,200,400],"Change (m)"); save(f,"fig_method")
def tests():
    f=fig(5.5,1.86); sh=np.load("data/g5.npz")["ship"]; LA=-80+(np.arange(1920)+.5)/12; LO=-180+(np.arange(4320)+.5)/12; I,J=np.where(sh<0); gA,gO=np.meshgrid(-80+(np.arange(480)+.5)/3,-180+(np.arange(1080)+.5)/3,indexing="ij"); d=cKDTree(X3(LA[I],LO[J])).query(X3(gA.ravel(),gO.ravel()),workers=8)[0].reshape(gA.shape); w=land().reshape(480,2,1080,2).mean((1,3))<.5
    st=2; n=w.reshape(80,6,180,6).sum((1,3)); V=100*((d>25)&w).reshape(80,6,180,6).sum((1,3))/np.maximum(n,1); V[(n<4)]=np.nan; la=-80+(np.arange(80)+.5)*2; V[abs(la)>=75]=np.nan; cm=LinearSegmentedColormap.from_list("b",["#f7fafd","#bcd7f3","#5a9be0","#1f5fae","#08264f"])
    L(f,.02,1.74,"a","Ocean area far from soundings"); a=globe(f,.02,.36,2.68); h=cells(a,None,None,V,2,cmap=cm,vmin=0,vmax=60,zorder=1); cbar(f,h,.62,.28,1.5,.05,[0,20,40,60],"Share of the area beyond 25 km (%)","horizontal","max")
    L(f,2.8,1.74,"b","Test points beyond 25 km"); a=globe(f,2.8,.36,2.68); xy=np.load("bench/gebco.npy",mmap_mode="r"); dd=np.load("bench/dist.npy"); p=np.asarray(xy[np.where(dd>=25)[0]][:,:2]); p=p[abs(p[:,1])<75]; Z=np.load("data/new26_cells.npz"); K=np.load("data/new26_blind.npy"); K=K[Z["d"][K]>=25]; C=np.load("data/pang_cells.npz"); m=(C["d"]>=25)&(C["d"]<400); H=[]
    for q,c,t,z,s in((p,"#9a9a9a","Public test set",5,.9),(np.c_[Z["lo"][K],Z["la"][K]],PU,"Blind test",6,.9),(np.c_[C["lo"],C["la"]][m],GN,"New cruises",7,2.2)): u=np.unique(np.round(q*3)/3,axis=0); a.scatter(*rob(u[:,0],u[:,1]),s=s,c=c,lw=0,rasterized=True,zorder=z); H.append(Line2D([],[],ls="",marker="s",ms=4,mfc=c,mec="none",label=t))
    f.legend(handles=H,loc="center",bbox_to_anchor=(4.14/W_,.24/H_),ncol=3,handletextpad=.1,columnspacing=1.1); save(f,"fig_tests")
def split():
    S=np.load("data/figdata.npz")["split"]; f=fig(5.5,3.5); x=np.arange(6); xl=["0–4","4–10","10–25","25–50","50–75","75–400"]; TY=2.12
    for k,l,t,X in((0,"a","Regional error",.42),(1,"b","Detail error",3.05)):
        a=ax(f,X,TY,2.3,1.18); L(f,X,TY+1.25,l,t)
        for o,c,n,mk,ls in((k,O_,"Mean of five models","s","-"),(k+2,B_,"With our regional depth","o","-" if k==0 else (0,(3,2)))): v=S[:,o]; a.fill_between(x,v[:,1],v[:,2],color=c,alpha=.16,lw=0); a.plot(x,v[:,0],color=c,lw=1.3,marker=mk,ms=3.2,label=n,ls=ls)
        a.set_xticks(x,xl); a.set_xlim(-.25,5.25); a.set_ylim(0,300); a.set_yticks([0,100,200,300]); a.set_xlabel("Distance to the nearest training sounding (km)")
        if k: a.set_yticklabels([]); a.text(2.5,128,"the two curves coincide",ha="center",fontsize=6.5,color="#444")
        else: a.set_ylabel("RMSE (m)"); a.legend(loc="upper left",handlelength=1.8,borderaxespad=.3)
    Q=np.load("data/scale.npy"); a=ax(f,.42,.36,2.3,1.18); L(f,.42,1.61,"c","Improvement by point separation"); x=np.arange(len(Q)); sg=Q[:,10]>0
    for X,q,g in zip(x,Q,sg): a.plot([X,X],q[10:12] if 0 else [q[9],q[10]] if 0 else [q[-3],q[-2]],color=B_ if q[-3]>0 else "#8f8f8f",lw=1.2); a.plot(X,q[-4],"o",color=B_ if q[-3]>0 else "#8f8f8f",ms=3.4,mew=0)
    a.axhline(0,color="#222",lw=.5,ls=(0,(3,2))); a.set_xticks(np.arange(len(Q)+1)-.5,["1.5","3","6","12","25","50","75","100","150","200","300","400"]); a.tick_params(axis="x",labelsize=6); a.set_xlim(-.5,len(Q)-.5); a.set_ylim(-8,38); a.set_yticks([0,10,20,30]); a.set_xlabel("Distance between two points (km)"); a.set_ylabel("Improvement (%)")
    a=ax(f,3.6,.36,1.75,1.18); L(f,3.05,1.61,"d","Where the reduction comes from"); N=["Public, half B","Blind test","New cruises"]; V=[94.2,96.6,97.2]
    for k,v in enumerate(V): a.barh(-k,v,.52,color=B_,lw=0,label="Regional" if k==0 else None); a.barh(-k,100-v,.52,left=v,color="#cfcfcf",lw=0,label="Detail" if k==0 else None); a.text(v-3,-k,f"{v:.0f}%",ha="right",va="center",fontsize=6.5,color="white")
    a.set_yticks([0,-1,-2],N); a.set_xlim(0,100); a.set_ylim(-2.5,1.15); a.set_xticks([0,25,50,75,100]); a.set_xlabel("Share of the reduction (%)"); a.legend(loc="upper left",ncol=2,handlelength=1,handleheight=.8,borderaxespad=.2,columnspacing=1)
    save(f,"fig_split")
def results():
    f=fig(5.5,2.0); a=ax(f,1.13,.36,1.62,1.45); L(f,.02,1.87,"a","Improvement in the three tests")
    R=[("Public, half B",16.0,10.0,22.0,1),("25–50 km",12.6,5.4,19.4,0),("50–400 km",23.8,16.3,30.8,0),("Blind test",11.9,8.3,15.4,1),("25–50 km",9.9,6.8,13.5,0),("50–400 km",19.1,10.3,25.3,0),("New cruises",16.4,11.4,21.5,1),("50–400 km",21.2,15.0,27.3,0),("without SO308/1",6.9,1.7,11.9,0)]; y=0; Y=[]
    for i,(n,v,l,h,b) in enumerate(R):
        y-=1.4 if b and i else (1 if i else 0); Y.append(y); c=B_ if b else "#7aa9dd"; a.errorbar(v,y,xerr=[[v-l],[h-v]],fmt="D" if b else "o",color=c,ms=4 if b else 3,lw=1.1,capsize=1.8,capthick=.8)
        if b and i: a.axhline(y+.7,color="#bbb",lw=.4)
    a.set_yticks(Y,[r[0] for r in R]); [t.set_fontweight("bold" if r[4] else "normal") for t,r in zip(a.get_yticklabels(),R)]; a.axvline(0,color="#222",lw=.5,ls=(0,(3,2))); a.set_xlim(-3,33); a.set_ylim(Y[-1]-.7,.7); a.set_xlabel("Improvement of the mean of five (%)")
    a=ax(f,3.83,.36,1.62,1.45); L(f,2.93,1.87,"b","Other sources of the regional depth"); N=["Interpolation","Kriging","Spline","Regression kriging","Boosted trees","Our network"]; P=[23.4,20.6,18.0,10.5,0.5,-16.3]; Q=[17.9,17.7,15.8,7.7,3.7,-11.9]; w=.36
    for i,(u,v) in enumerate(zip(P,Q)): o=i==5; a.barh(-i+w/2,u,w,color=B_ if o else "#8f8f8f",lw=0); a.barh(-i-w/2,v,w,color="#9cc3ee" if o else "#cfcfcf",lw=0)
    a.plot([0],[-4+w/2],"|",color="#8f8f8f",ms=5); a.axvline(0,color="#222",lw=.5); a.set_yticks(-np.arange(6),N); a.get_yticklabels()[-1].set_fontweight("bold"); a.set_ylim(-5.6,.6); a.set_xlim(-22,29); a.set_xlabel("Change of the RMSE (%)"); a.legend(handles=[plt.Rectangle((0,0),1,1,fc="#8f8f8f",label="Public, half B"),plt.Rectangle((0,0),1,1,fc="#cfcfcf",label="Blind test")],loc="lower right",handlelength=1,handleheight=.8,borderaxespad=.3); a.text(-21,-.0,"better",fontsize=6.5,color="#444",va="center"); a.annotate("",(-21,-.5),(-10,-.5),arrowprops=dict(arrowstyle="-|>",lw=.6,color="#444",mutation_scale=5)); save(f,"fig_results")
def gmap():
    F=np.load("data/figdata.npz"); f=fig(5.5,3.9); mw=3.45; mh=mw*YM/XM; T=[-67.5,-50,-30,-10,10,40,67.5]; EX=[-75,-60,-40,-20,0,20,60,75]
    R_={(n,k):v for n,k,v in __import__("json").load(open("ci_all.json"))}; VP={k:[(r[3],r[4],r[5]) if r[0]>=10 else (r[3],None,None) for r in(R_[c,"lat "+b] for b in("-75 -60","-60 -40","-40 -20","-20 0","0 20","20 60","60 75"))] for k,c in(("blind","blind"),("pub","public"))}; ry=lambda q:float(rob(0,q)[1])
    for k,l,l2,t,y in(("blind","a","b","Blind test",2.08),("pub","c","d","Public test set",.3)):
        q=F[k]; q=q[q[:,5]>=50]; L(f,.02,y+mh+.07,l,t); a=globe(f,.02,y,mw); P=[]
        for r in q: xs=np.linspace(r[1],r[2],6); P.append(np.r_[np.c_[rob(xs,np.full(6,r[0]))],np.c_[rob(xs[::-1],np.full(6,r[0]+5))]])
        pc=PolyCollection(P,array=q[:,4]-q[:,3],cmap=DIV,norm=TwoSlopeNorm(0,-80,80),edgecolors="#777",linewidths=.15,zorder=3); a.add_collection(pc); a.plot(*rob(np.linspace(-180,180,50),np.full(50,20.)),color="#222",lw=.6,ls=(0,(4,2)),zorder=8)
        b=ax(f,4.42,y,1.05,mh); L(f,4.42,y+mh+.07,l2,"Blind, by latitude" if k=="blind" else "Public, by latitude"); b.axhspan(ry(20),ry(80),color="#f1f1f1",lw=0); b.axvline(0,color="#222",lw=.5,ls=(0,(3,2)))
        for (v,lo,hi),e0,e1 in zip(VP[k],EX[:-1],EX[1:]):
            c=ry((e0+e1)/2); cl=B_ if (lo or -1)>0 else "#8f8f8f"
            if lo is None: b.plot(v,c,"o",mfc="white",mec="#8f8f8f",ms=3.6,mew=.9); continue
            L0=max(lo,-58); b.plot([L0,hi],[c,c],color=cl,lw=1.1); b.plot(v,c,"o",color=cl,ms=3.6)
            if lo<-60: b.annotate("",(-64,c),(-56,c),arrowprops=dict(arrowstyle="-|>",lw=1.1,color=cl,mutation_scale=6,shrinkA=0,shrinkB=0))
        b.set_ylim(-YM*1.006,YM*1.006); b.set_yticks([ry(v) for v in(-60,-40,-20,0,20,40,60)],["60°S","40°S","20°S","0°","20°N","40°N","60°N"]); b.set_xlim(-66,42); b.set_xticks([-50,-25,0,25],["−50","−25","0","25"] if k=="pub" else [""]*4); k=="blind" and b.tick_params(axis="x",length=0); k=="pub" and b.set_xlabel("Improvement (%)",labelpad=1.5)
    cbar(f,pc,3.6,.65,.06,2.6,[-80,-40,0,40,80],"Change of the RMSE (m)","vertical","both"); save(f,"fig_map")
def cruise():
    C=np.load("data/pang_cells.npz"); P=np.load("data/pang_pred.npz"); M=P["M"]; N=M-P["Mlow"]+P["ours"]; ok=(C["d"]>=25)&(C["d"]<400); m=ok&(C["c"]=="SO308/1")&(C["lo"]>73); f=fig(5.5,2.3); w=.5; u,i=np.unique(np.floor(C["lo"][m]/w).astype(int),return_inverse=True); n=np.bincount(i); x=(u+.5)*w; r=lambda v:np.sqrt(np.bincount(i,(v-C["y"])[m]**2)/n); e0,e1=r(M),r(N); k=n>=20; print("bins",len(u),"used",k.sum(),"better in",(e1<e0)[k].sum()); dp=-np.bincount(i,C["y"][m])/n/1000
    g=lambda v:np.bincount(i,v[m])/n; ym,mm,om=g(C["y"]),g(M),g(N); uk=u[k]; br=np.where(np.diff(uk)>1)[0]+1; ins=lambda v:np.insert(v[k].astype(float),br,np.nan); X=ins(x); np.savez("data/fig_section.npz",x=x[k],y=ym[k],m=mm[k],o=om[k])
    a=ax(f,.42,1.3,3.1,.78); L(f,.42,2.15,"a","Cruise SO308/1, southern Indian Ocean")
    for v,c_,mk,ms,lb in((ym,INK,"D",2.2,"Measured"),(mm,O_,"s",2.4,"Mean of five models"),(om,B_,"o",2.4,"With our regional depth")): a.plot(X,-ins(v)/1000,color=c_,lw=.9,marker=mk,ms=ms,mew=0,label=lb)
    a.set_ylim(6.1,2.4); a.set_yticks([3,4,5,6]); a.set_xlim(73,107.5); a.set_xticks([75,85,95,105],[]); a.set_ylabel("Depth (km)"); a.legend(loc="upper right",handlelength=1.4,borderaxespad=.2,labelspacing=.15,fontsize=6.3)
    b=ax(f,.42,.36,3.1,.84); b.axhline(0,color="#222",lw=.5,ls=(0,(3,2)))
    for v,c_,mk in((mm,O_,"s"),(om,B_,"o")): b.plot(X,ins(v-ym),color=c_,lw=.9,marker=mk,ms=2.4,mew=0)
    b.set_xlim(73,107.5); b.set_xticks([75,85,95,105],["75°E","85°E","95°E","105°E"]); b.set_ylabel("Mean error (m)"); b.set_yticks([-500,0,500],["−500","0","500"]); [z.yaxis.set_label_coords(-.095,.5) for z in(a,b)]; e_0,e_1=(mm-ym)[k],(om-ym)[k]; print("mean abs of bin error",abs(e_0).mean(),abs(e_1).mean(),"rms",(e_0**2).mean()**.5,(e_1**2).mean()**.5,"closer",(abs(e_1)<abs(e_0)).sum(),k.sum()); [print(round(float(p),2),round(float(q)),round(float(r_)),round(float(z))) for p,q,r_,z in zip(x[k],e_0,e_1,ym[k])]
    c=ax(f,4.3,.36,1.15,1.72); L(f,3.72,2.15,"b","Nine cruises"); T=[("SO308/1",258,209),("SO308/2",169,155),("M217/3",82,77),("PS145/2",78,67),("PS151",127,126),("PS146",92,93),("M211",113,119),("M205",132,123),("M217/1",169,105)]
    for j,(t,p,o) in enumerate(T): c.plot([p,o],[-j,-j],color="#9cc3ee" if o<p else "#f3b795",lw=1.8,zorder=1,solid_capstyle="butt"); c.plot(p,-j,"s",color=O_,ms=3.4,mew=0); c.plot(o,-j,"o",color=B_,ms=3.7,mew=0)
    c.set_yticks(-np.arange(9),[t[0] for t in T]); c.set_xlim(40,285); c.set_xticks([50,150,250]); c.set_ylim(-8.6,.6); c.set_xlabel("RMSE (m)"); save(f,"fig_cruise")
def train():
    T=["Blind test","Public, half B","New cruises","Without SO308/1"]; V=[[(12.3,12.7),(18.4,18.0),(11.9,15.7),(7.8,7.8)],[(6.1,5.3),(11.3,10.6),(9.9,5.8),(11.1,12.1)],[(-4.6,-4.6),(-8.4,-8.7),(-5.1,-5.9),(-3,-3.3)],[(-12.8,-12.7),(-19.3,-18.6),(-14.4,-14.4),(7.5,7.6)],[(-17.9,-18.2),(-23.5,-23.6),(-16,-16.5),(6.4,5.8)]]; N=["Hidden, soundings as input (ours)","Hidden, smooth map as input","Not hidden, wide map as input","Not hidden, smooth map as input","Not hidden, soundings as input"]; CO=[B_,"#9cc3ee","#f3b795",O_,"#9a3c0e"]; f=fig(5.5,2.0); a=ax(f,.42,.58,5.03,1.36); w=.155
    for j in range(4):
        for i in range(5): v=V[i][j]; x=j+(i-2)*w*1.08; a.bar(x,np.mean(v),w,color=CO[i],lw=0,label=N[i] if j==0 else None); a.plot([x-.025,x+.025],v,"o",color="#222",ms=1.7,mew=0,zorder=4)
        if j: a.axvline(j-.5,color="#bbb",lw=.4)
    a.axhline(0,color="#222",lw=.5); a.set_xlim(-.5,3.5); a.set_xticks(range(4),T,fontsize=7); a.tick_params(axis="x",length=0); a.set_ylim(-27,22); a.set_yticks([-20,-10,0,10,20],["−20","−10","0","10","20"]); a.set_ylabel("Improvement (%)"); h,l=a.get_legend_handles_labels(); o=[0,1,2,3,4]; f.legend([h[i] for i in o],[l[i] for i in o],loc="upper center",bbox_to_anchor=(.53,.38/H_),ncol=3,handlelength=1,handleheight=.8,columnspacing=1.2,handletextpad=.4); save(f,"fig_train")
pr_=lambda la,lo:(6371*2*np.tan(np.radians(90-la)/2)*np.sin(np.radians(lo+135)),-6371*2*np.tan(np.radians(90-la)/2)*np.cos(np.radians(lo+135)))
def canada():
    Z=np.load("data/fig_canada.npz"); f=fig(5.5,2.5); w=2.28; h=w*.44; 
    for l,t,e,y in(("a","Our network",Z["e1"],1.33),("b","Mean of five models",Z["e5"],.1)):
        A=ax(f,.02,y,w,h); L(f,.02,y+h+.06,l,t); A.scatter(Z["sx"],Z["sy"],s=.5,c="#9a9a9a",lw=0,rasterized=True); H=A.scatter(Z["px"],Z["py"],s=1.6,c=e,cmap=DIV,vmin=-600,vmax=600,lw=0,rasterized=True); [A.plot(*pr_(np.linspace(68,84,60),np.full(60,g)),color="#8a8a8a",lw=.35,zorder=3) for g in(-110,-120,-130,-140,-150,-160)]; [A.plot(*pr_(np.full(90,g),np.linspace(-175,-95,90)),color="#8a8a8a",lw=.35,zorder=3) for g in(74,76,78)]; [A.text(*pr_(tl,g),f"{-g}°W",fontsize=5.5,color="#444",ha="center",va="center",zorder=7,bbox=dict(fc="white",ec="none",pad=.4)) for g,tl in((-130,74.25),(-120,73.9),(-140,74.5))]; A.plot(Z["x"],Z["y"],color=INK,lw=.8,ls=(0,(4,2))); A.scatter(Z["lx"],Z["ly"],s=4,c=LAND,marker="s",lw=0,rasterized=True,zorder=4); A.set_xlim(-640,640); A.set_ylim(-1850,-1850+1280*.44); A.set_xticks([]); A.set_yticks([])
    A.plot([-600,-400],[-1815,-1815],color=INK,lw=1.2,zorder=6); A.text(-500,-1800,"200 km",ha="center",va="bottom",fontsize=6.5,zorder=6,bbox=dict(fc="white",ec="none",alpha=.9,pad=.5)); cbar(f,H,2.4,.35,.06,1.7,[-600,-300,0,300,600],"Error (m)","vertical","both")
    a=ax(f,3.5,.36,1.88,1.94); L(f,3.5,2.37,"c","Section across the slope"); a.plot(Z["L"],-Z["w1"]/1000,color="#8f8f8f",lw=1.3,label="Wide map"); a.plot(Z["L"],-Z["a"]/1000,color=B_,lw=1.3,label="Our network"); a.plot(Z["al"],-Z["yy"]/1000,".",color=INK,ms=1.8,mec="none",rasterized=True); i=lambda v:np.interp(2000,-v[40:],Z["L"][40:]); u,v=np.median(Z["al"][abs(Z["yy"]+2000)<60]),i(Z["a"]); a.annotate("",(v,2),(u,2),arrowprops=dict(arrowstyle="<|-|>",color="#222",lw=.7,mutation_scale=5,shrinkA=0,shrinkB=0)); a.text(v+8,2,f"{v-u:.0f} km",fontsize=6.5,va="center"); h_,l_=a.get_legend_handles_labels(); a.legend(h_+[Line2D([],[],ls="",marker=".",ms=4,color=INK,mec="none")],l_+["Measured"],loc="upper right",handlelength=1.5,borderaxespad=.3); a.set_xlim(0,400); a.set_ylim(3.8,0); a.set_yticks([0,1,2,3]); a.set_xlabel("Distance along the section (km)"); a.set_ylabel("Depth (km)"); save(f,"fig_canada")
def targets():
    t=s_.index; q=open("figs6.py",encoding="utf8").read(); b=q[q.index("def targets()"):q.index("A=dict(method")]; pre=b[b.index("R=["):b.index("f=plt.figure")]; G=dict(globals()); exec("\n".join(l.strip() for l in pre.strip().split("\n")),G); r0=b[b.index('sh=np.load'):b.index('\n    for m,y,l')].split("; print(")[0]; exec(r0,G); rn,geo,al,c1,c2=(G[k] for k in("rn","geo","al","c1","c2")); f=fig(5.5,2.08); gw=1.76; gh=gw*YM/XM
    for m,y,l,t_,co,s in((c1,1.1,"a","Spread over the ocean",B_,.06),(c2,.02,"b","In a few blocks",O_,.3)): L(f,.02,y+gh+.05,l,t_); a=globe(f,.02,y,gw); i,j=np.where(m); a.scatter(*rob(-180+(j+.5)/12,-80+(i+.5)/12),s=s,c=co,lw=0,rasterized=True,zorder=3)
    a=ax(f,2.6,.36,2.8,1.52); L(f,2.6,1.95,"c","Error of the regional depth")
    for V,co,mk,nm in(((("n_c001",.1),("n_c005",.5),("n_c015",1.5),("n_c05",5),("n_c25",25)),B_,"o","Spread"),((("n_b015",1.5),("n_b05",5),("n_b10",10),("n_b25",25),("n_b50",50),("n_b75",75)),O_,"s","In blocks")):
        Q=[(x,[geo(z) for z in rn(v)]) for v,x in V]+[(100,al)]; a.plot([q[0] for q in Q],[np.mean(q[1]) for q in Q],color=co,lw=1.3,marker=mk,ms=3.4,label=nm); [a.plot([x]*len(v),v,"_",color=co,ms=4,mew=.7) for x,v in Q if len(v)>1]; [a.plot(x,v[0],mk,mfc="white",ms=3.4,mec=co,mew=.9,zorder=5) for x,v in Q if len(v)==1]
    a.plot(7.8,np.mean([geo(z) for z in rn("n_center")]),"D",color="#555",ms=3.4,ls="",label="Only near the window centre"); a.set_xscale("log"); k=[.1,.5,1.5,5,25,100]; a.set_xticks(k,[f"{x:g}" for x in k]); a.minorticks_off(); a.set_xlim(.08,125); a.set_ylim(60,230); a.set_yticks([60,100,140,180,220]); a.set_xlabel("Training soundings used as targets (%)"); a.set_ylabel("RMSE (m)"); a.legend(loc="upper right",handlelength=1.5,borderaxespad=.3); save(f,"fig_targets")
def examples():
    M=np.load("data/figmaps.npz"); s=1.15; f=fig(5.5,3.76)
    for c,t in enumerate(("Visible soundings","Interpolation","Our network","All soundings")): L(f,.19+c*(s+.05),3.67,"abcd"[c],t)
    for n in range(3):
        la,lo_,dd,e,_=M["rows"][n]; z,v,b,p=(M[f"{k}{n}"] for k in("z","v","b","p")); ld=(z>0)&(z<8e4); al=np.where(z<0,z,np.nan); lo,hi=np.nanpercentile(al[30:130,30:130],[2,98]); y=3.6-(n+1)*s-n*.05
        f.text(.1/W_,(y+s/2)/H_,f"Gap of {dd:.0f} km",rotation=90,ha="center",va="center",fontsize=7)
        for c,q in enumerate((np.where(v,al,np.nan),b,p,al)):
            a=ax(f,.19+c*(s+.05),y,s,s); I=im(a,q,ld,DEEP,lo,hi,50,50); [w.set_linewidth(.5) for w in a.spines.values()]; a.patches[-1].set(edgecolor="#e0242a",linewidth=.9)
            if c in(1,2): a.text(.035,.035,f"{(e if c==2 else M['ierr'][n]):.0f} m",transform=a.transAxes,fontsize=6.5,color=INK,bbox=dict(fc="white",ec="none",pad=1.3))
            if c==0 and n==0: a.plot([34,54],[34,34],color=INK,lw=1.2,solid_capstyle="butt"); a.text(44,35.5,"200 km",ha="center",va="bottom",fontsize=6.5,bbox=dict(fc="white",ec="none",alpha=.9,pad=.5))
        k=np.linspace(lo,hi,4)[1:3]; k=np.round(k,-2); cbar(f,I,5.0,y,.06,s,list(k),"Depth (km)",labs=[f"{v/1000:.1f}".replace("-","−") for v in k])
    save(f,"fig_examples")
F_=dict(method=method,examples=examples,tests=tests,split=split,results=results,map=gmap,cruise=cruise,train=train,canada=canada,targets=targets)
for q in(A0 or F_): F_[q]()
