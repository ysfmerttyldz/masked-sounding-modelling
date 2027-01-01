# figures of the paper at their printed size (5.5 in); blue = ours, orange = published, grey = context
import numpy as np, sys, glob, re, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.collections import PolyCollection; from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm; from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle
plt.rcParams.update({"font.family":"Arial","mathtext.fontset":"dejavusans","font.size":7.5,"axes.titlesize":8,"axes.labelsize":7.5,"xtick.labelsize":7,"ytick.labelsize":7,"legend.fontsize":7.5,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#555","axes.linewidth":.6,"xtick.color":"#333","ytick.color":"#333","xtick.major.size":2.5,"ytick.major.size":2.5,"xtick.major.width":.6,"ytick.major.width":.6,"axes.labelcolor":"#111","pdf.fonttype":42})
B_,O_,INK="#1f6fc6","#e8662a","#111111"; DIV=LinearSegmentedColormap.from_list("d",["#0b3c7d","#2b7bd0","#9cc6f0","#f3f3f3","#f6bd9b","#e8662a","#8f3409"]); DEEP=LinearSegmentedColormap.from_list("deep",["#1b1036","#3a3470","#3f5f97","#45879f","#5cb0a5","#9ad6ae","#eef6c4"]); LAND="#c4c4c4"
def save(f,n):
    from matplotlib.transforms import Bbox; f.canvas.draw(); t=f.get_tightbbox(f.canvas.get_renderer()); b=Bbox([[0,t.y0-.02],[f.get_figwidth(),t.y1+.02]]); plt.rcParams["savefig.bbox"]=None; f.savefig(f"paper/figs/{n}.pdf",dpi=400,bbox_inches=b); f.savefig(f"paper/figs/{n}.png",dpi=250,bbox_inches=b); plt.close(f); print(n)
def tag(f,x,y,l,t="",**k): f.text(x,y,l,fontsize=9,fontweight="bold",va="bottom",ha="left",color=INK); f.text(x+.024,y+.001,t,fontsize=8,va="bottom",ha="left",color=INK,**k)
def im(a,z,land,cm,lo,hi,circ=None,ext=80):
    a.set_facecolor("white"); a.imshow(np.where(land,1.,np.nan),origin="lower",cmap=LinearSegmentedColormap.from_list("l",[LAND,LAND])); I=a.imshow(np.where(land,np.nan,z),origin="lower",cmap=cm,vmin=lo,vmax=hi,interpolation="nearest")
    if land.any(): a.contour(land.astype(float),[.5],colors="#555",linewidths=.4)
    a.set_xticks([]); a.set_yticks([]); [(q.set_visible(True),q.set_linewidth(.6)) for q in a.spines.values()]; a.set_xlim(79.5-ext,79.5+ext); a.set_ylim(79.5-ext,79.5+ext)
    if circ: a.add_patch(Circle((79.5,79.5),circ/10,fill=False,ec="#e0242a",lw=1.1))
    return I
def bar(f,I,x,y,w,h,ticks,lab,labs=None,o="horizontal"):
    c=f.add_axes([x,y,w,h]); b=f.colorbar(I,cax=c,orientation=o); b.set_ticks(ticks,labels=labs or [f"{t:g}".replace("-","−") for t in ticks]); b.outline.set_linewidth(.4); b.set_label(lab,fontsize=7,labelpad=1.5); c.tick_params(labelsize=6.5,length=2,pad=1.5); return b
def method():
    Z=np.load("data/fig1.npz"); M=np.load("data/figmaps.npz"); W,H=5.5,3.6; f=plt.figure(figsize=(W,H)); s=.205; h=s*W/H; Y=.605; X=(.005,.225,.575,.79); land=Z["land"]; al,vi,p,g=(Z[k] for k in("al","vi","p","g")); lo,hi=-5500,0; hid=np.where(np.isfinite(al)&~np.isfinite(vi),al,np.nan)
    tag(f,.0,.955,"a","Training: hide soundings and recover them")
    for x,z,t,c,l,u in zip(X,(vi,g,p,hid),("Visible soundings","Gravity and geology","Predicted depth","Hidden soundings"),(DEEP,"RdBu_r",DEEP,DEEP),(lo,-60,lo,lo),(hi,60,hi,hi)): a=f.add_axes([x,Y-.005,s,h]); I=im(a,z,land,c,l,u); a.set_title(t,fontsize=7.5,pad=3); I0=I if c is DEEP else None; J=I if c is DEEP else J
    # the network: four levels down, Transformer layers at the coarsest level, four levels up
    n=f.add_axes([.459,Y-.005,.088,h]); n.set_xlim(0,1); n.set_ylim(-.5,.5); n.axis("off"); hs=(.66,.48,.32,.18); w=.085; xs=[.0,.115,.23,.345]
    for x,q in zip(xs,hs): [n.add_patch(FancyBboxPatch((X0,-q/2),w,q,boxstyle="round,pad=0,rounding_size=.02",fc=c,ec="none")) for X0,c in((x,"#8db9ea"),(1-w-x,B_))]
    n.add_patch(FancyBboxPatch((.45,-.09),.1,.18,boxstyle="round,pad=0,rounding_size=.02",fc="#0b3c7d",ec="none")); n.set_title("Network",fontsize=7.5,pad=3)
    ar=lambda x0,x1,y,st="-|>",c="#333":f.patches.append(FancyArrowPatch((x0,y),(x1,y),transform=f.transFigure,arrowstyle=st,mutation_scale=7,color=c,lw=1,shrinkA=0,shrinkB=0)); ym=Y+h/2-.005; ar(.433,.456,ym); ar(.553,.572,ym)
    f.patches.append(FancyArrowPatch((X[2]+s*.6,Y-.012),(X[3]+s*.4,Y-.012),transform=f.transFigure,arrowstyle="<|-|>",mutation_scale=7,color=O_,lw=1,connectionstyle="arc3,rad=.28")); f.text((X[2]+X[3]+s)/2,Y-.1,"loss at hidden soundings only",ha="center",va="center",fontsize=7,color="#b3440f"); bar(f,J,.09,Y-.05,.25,.017,[-5000,-3000,-1000],"Depth (m)")
    tag(f,.0,.4,"b","Use: replace the regional depth of a published map"); Y2=.02; land=M["cland"]; lo,hi=np.nanpercentile(M["cd"],[1,99]); X2=(.005,.29,.575); T=("Published map","Change of the regional depth","Corrected map")
    for x,z,t,c,l,u in zip(X2,(M["cd"],M["cc"],M["cn"]),T,(DEEP,DIV,DEEP),(lo,-400,lo),(hi,400,hi)): a=f.add_axes([x,Y2,s,h]); q=im(a,z,land,c,l,u); a.set_title(t,fontsize=7.5,pad=3); K=q if c is DIV else (globals().__setitem__("D_",q) or globals().get("K_")); globals().__setitem__("K_",K)
    for x,t in((.2475,"+"),(.5325,"=")): f.text(x+.003,Y2+h/2,t,ha="center",va="center",fontsize=14,color="#333")
    bar(f,D_,.815,Y2+.22,.17,.017,[-5000,-3000],"Depth (m)"); bar(f,K_,.815,Y2+.07,.17,.017,[-300,0,300],"Change (m)"); save(f,"fig_method")
def split():
    S=np.load("data/figdata.npz")["split"]; f,ax=plt.subplots(1,2,figsize=(5.5,1.95),sharey=True); f.subplots_adjust(left=.085,right=.98,bottom=.2,top=.87,wspace=.07); x=np.arange(6); xl=["0–4","4–10","10–25","25–50","50–75","75–400"]
    for a,k,l,t in((ax[0],0,"a","Regional error"),(ax[1],1,"b","Detail error")):
        for o,c,n,mk in((k,O_,"Mean of five published models","s"),(k+2,B_,"With our regional depth","o")): v=S[:,o]; a.fill_between(x,v[:,1],v[:,2],color=c,alpha=.17,lw=0); a.plot(x,v[:,0],color=c,lw=1.7,marker=mk,ms=4.2,mec="white",mew=.6,label=n,ls="-" if k==0 or c==O_ else (0,(3,2)))
        a.set_xticks(x,xl); a.set_ylim(0,300); a.set_yticks([0,100,200,300]); a.grid(axis="y",color="#e4e4e4",lw=.5); a.set_axisbelow(True); a.set_title(t,loc="left",x=.05,pad=4); a.text(0,1.02,l,transform=a.transAxes,fontsize=9,fontweight="bold",va="bottom"); a.set_xlabel("Distance to the nearest training sounding (km)")
    ax[0].set_ylabel("RMSE (m)"); ax[1].annotate("both curves coincide",(3,S[3,1,0]),(3,165),ha="center",fontsize=7.5,color="#444",arrowprops=dict(arrowstyle="-",color="#888",lw=.6)); ax[0].legend(frameon=False,loc="upper left",borderpad=.1,handlelength=1.8); save(f,"fig_split")
def world(f,r):
    global LM
    if "LM" not in globals(): ship=np.load("data/g5.npz")["ship"]; LM=np.where(np.nanmax(np.nan_to_num(ship,nan=-1).reshape(480,4,1080,4),(1,3))>0,1.,np.nan)
    a=f.add_axes(r,projection="mollweide"); a.pcolormesh(np.radians(-180+np.arange(1081)/3),np.radians(-80+np.arange(481)/3),LM,cmap=LinearSegmentedColormap.from_list("l",[LAND,LAND]),rasterized=True); a.set_xticklabels([]); a.set_xticks(np.radians([-120,-60,0,60,120])); a.set_yticks(np.radians([-60,-30,0,30,60])); a.set_yticklabels(["60°S","30°S","0°","30°N","60°N"]); a.tick_params(labelsize=6.5); a.grid(color="#dadada",lw=.35); a.spines["geo"].set_edgecolor("#777"); a.spines["geo"].set_linewidth(.6); a.set_axisbelow(True); return a
def gmap():
    F=np.load("data/figdata.npz"); f=plt.figure(figsize=(5.5,2.05))
    for (k,l,t),X in zip((("blind","a","Blind test"),("pub","b","Public test set")),(.0,.505)):
        q=F[k]; q=q[q[:,5]>=50]; a=world(f,[X+.005,.17,.485,.7]); a.set_yticklabels([]); P=[]
        for r in q: x0,x1,y0,y1=np.radians([r[1],r[2],r[0],r[0]+5]); xs=np.linspace(x0,x1,6); P.append(np.r_[np.c_[xs,np.full(6,y0)],np.c_[xs[::-1],np.full(6,y1)]])
        ch=q[:,4]-q[:,3]; pc=PolyCollection(P,array=ch,cmap=DIV,norm=TwoSlopeNorm(0,-80,80),edgecolors="#555",linewidths=.14,zorder=3); a.add_collection(pc); h=np.radians(np.linspace(-180,180,200)); a.plot(h,np.full(200,np.radians(20)),color="#222",lw=.8,ls=(0,(4,2)),zorder=4); tag(f,X,.885,l,t); print(k,len(q),(ch<0).mean())
    b=bar(f,pc,.3,.15,.4,.026,[-80,-40,0,40,80],"Change of the RMSE of the mean of five models (m)"); f.text(.285,.163,"better",ha="right",va="center",fontsize=7.5,color="#0b3c7d"); f.text(.715,.163,"worse",ha="left",va="center",fontsize=7.5,color="#8f3409"); save(f,"fig_map")
def examples():
    M=np.load("data/figmaps.npz"); W,H=5.5,4.08; f=plt.figure(figsize=(W,H)); s=.208; h=s*W/H; T=("Visible soundings","Interpolation","Our network","All soundings")
    for n in range(3):
        la,lo_,dd,e,_=M["rows"][n]; z,v,b,p=(M[f"{k}{n}"] for k in("z","v","b","p")); land=(z>0)&(z<8e4); al=np.where(z<0,z,np.nan); lo,hi=np.nanpercentile(al[30:130,30:130],[2,98]); y=.955-(n+1)*h-n*.02
        for c,(t,q) in enumerate(zip(T,(np.where(v,al,np.nan),b,p,al))):
            a=f.add_axes([.035+c*(s+.009),y,s,h]); I=im(a,q,land,DEEP,lo,hi,50,50)
            if n==0: a.set_title(t,fontsize=8,pad=3)
            if c==0: a.set_ylabel(f"Nearest sounding: {dd:.0f} km",fontsize=7.5,labelpad=3)
            if c in(1,2): a.text(.03,.03,f"error {(e if c==2 else M['ierr'][n]):.0f} m",transform=a.transAxes,fontsize=7,color=INK,bbox=dict(fc="white",ec="none",alpha=.85,pad=1.2))
        r=np.round(np.linspace(lo,hi,4)[1:3],-2); bar(f,I,.91,y+.02,.013,h-.04,list(r),"Depth (m)",o="vertical")
    a=f.axes[0]; a.plot([34,54],[34,34],color=INK,lw=1.4,solid_capstyle="butt"); a.text(44,36,"200 km",ha="center",va="bottom",fontsize=6.5,bbox=dict(fc="white",ec="none",alpha=.8,pad=.6)); save(f,"fig_examples")
def targets():
    R=[np.load(f"data/real_dev_{p}.npz") for p in range(10)]; D=np.concatenate([r["D"] for r in R]); rn=lambda v:[np.load(x) for x in sorted(glob.glob(f"data/dev4_{v}*.npz")) if re.fullmatch(v+r"_?\d?",x.replace("\\","/").split("dev4_")[1][:-4])]; geo=lambda z:np.exp(np.mean([.5*np.log(z["e"][(D[z["i"]]>=a)&(D[z["i"]]<b)].mean()) for a,b in((0,15),(15,25),(25,50),(50,1e5))])); al=[geo(z) for z in rn("a_noregional")]
    f=plt.figure(figsize=(5.5,2.75)); sh=np.load("data/g5.npz")["ship"]; ok=np.nan_to_num(sh,nan=9e4)<0; g=np.random.default_rng(5); c1=ok&(g.random(ok.shape)<.015); g=np.random.default_rng(5); la=np.arange(1920)//36; w=np.maximum(1,np.round(36/np.cos(np.radians(la*3-78.5)))).astype(int); lab=la[:,None]*10000+np.arange(4320)[None]//w[:,None]; u,iv=np.unique(lab,return_inverse=True); iv=iv.reshape(lab.shape); n=np.bincount(iv[ok],minlength=len(u)); o=g.permutation(len(u)); c=np.cumsum(n[o])/n.sum(); us=np.zeros(len(u),bool); us[o[:np.searchsorted(c,.015)+1]]=True; c2=ok&us[iv]; print("shares",c1.sum()/ok.sum(),c2.sum()/ok.sum())
    for m,y,l,t,co in((c1,.53,"a","Spread over the ocean",B_),(c2,.03,"b","In a few blocks",O_)): a=world(f,[.0,y,.47,.39]); a.set_yticklabels([]); i,j=np.where(m); a.scatter(np.radians(-180+(j+.5)/12),np.radians(-80+(i+.5)/12),s=.06 if co==B_ else .25,c=co,lw=0,rasterized=True,zorder=3); tag(f,.0,y+.395,l,t)
    a=f.add_axes([.575,.145,.415,.745]); tag(f,.5,.925,"c","Error of the regional depth")
    for V,co,mk,nm in((((("n_c001",.1),("n_c005",.5),("n_c015",1.5),("n_c05",5),("n_c25",25))),B_,"o","Spread"),(((("n_b015",1.5),("n_b05",5),("n_b10",10),("n_b25",25),("n_b50",50),("n_b75",75))),O_,"s","In blocks")):
        Q=[(x,[geo(z) for z in rn(v)]) for v,x in V]+[(100,al)]; a.plot([q[0] for q in Q],[np.mean(q[1]) for q in Q],color=co,lw=1.7,marker=mk,ms=4.6,mec="white",mew=.6,label=nm); [a.plot([x]*len(v),v,"_",color=co,ms=5,mew=.9,alpha=.8) for x,v in Q if len(v)>1]; [a.plot(x,v[0],mk,color="white",ms=4.6,mec=co,mew=1.1,zorder=5) for x,v in Q if len(v)==1]; print(nm,[(x,np.round(v,1).tolist()) for x,v in Q])
    ce=np.mean([geo(z) for z in rn("n_center")]); a.plot(7.8,ce,"D",color="#666",ms=4.6,mec="white",mew=.6); a.annotate("only near the\nwindow centre",(7.8,ce),(11,ce+1),fontsize=7,color="#444",va="center"); a.set_xscale("log"); t=[.1,.5,1.5,5,25,100]; a.set_xticks(t,[f"{x:g}" for x in t]); a.minorticks_off(); a.set_xlim(.08,125); a.set_ylim(60,230); a.set_yticks([60,100,140,180,220]); a.grid(axis="y",color="#e4e4e4",lw=.5); a.set_axisbelow(True); a.set_xlabel("Training soundings used as targets (%)"); a.set_ylabel("RMSE (m)"); a.text(.42,96,"Spread",color=B_,fontsize=8,ha="right",va="top",fontweight="bold"); a.text(2.3,170,"In blocks",color=O_,fontsize=8,fontweight="bold"); save(f,"fig_targets")
A=dict(method=method,split=split,map=gmap,examples=examples,targets=targets)
for q in(sys.argv[1:] or A): A[q]()
