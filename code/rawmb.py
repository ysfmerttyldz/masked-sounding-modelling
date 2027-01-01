# readers of raw multibeam files (Kongsberg .all, XYZ 88 and position datagrams). returns lat, lon, depth (negative, m)
import struct, numpy as np
B=np.dtype([("z","<f4"),("y","<f4"),("x","<f4"),("w","<u2"),("q","u1"),("a","i1"),("d","u1"),("c","i1"),("r","<i2")])
def dest(la,lo,fw,sd,h):  # metres forward and to starboard
    n=fw*np.cos(h)-sd*np.sin(h); e=fw*np.sin(h)+sd*np.cos(h); return la+n/111195,lo+e/(111195*np.cos(np.radians(la)))
def all_(f):
    b=open(f,"rb").read(); i=0; P=[]; X=[]; N=len(b); types={}
    while i+20<N:
        L=struct.unpack_from("<I",b,i)[0]
        if L<16 or L>200000 or i+4+L>N or b[i+4]!=2: i+=1; continue
        t=b[i+5]; types[chr(t)]=types.get(chr(t),0)+1; dt,ms=struct.unpack_from("<II",b,i+8); s=(np.datetime64(f"{dt//10000:04d}-{dt//100%100:02d}-{dt%100:02d}")-np.datetime64("2020-01-01")).astype(int)*86400+ms/1000 if t in(80,88) else 0
        if t==80:
            la,lo=struct.unpack_from("<ii",b,i+20)
            if la!=0x7fffffff and lo!=0x7fffffff: P.append((s,la/2e7,lo/1e7))
        elif t==88:
            h,c,td,n,nv,fs=struct.unpack_from("<HHfHHf",b,i+20); a=np.frombuffer(b,B,n,i+40); k=((a["d"]&0x80)==0)&(a["c"]>=0)&np.isfinite(a["z"])&(a["z"]>0)&(abs(a["y"])<=np.tan(np.radians(60))*a["z"]); a=a[k]; X.append((s,np.radians(h/100),a["x"].astype("f8"),a["y"].astype("f8"),a["z"].astype("f8")+td))
        i+=4+L
    if not P or not X: return np.zeros((0,3)),types
    P=np.array(sorted(P)); lo=np.degrees(np.unwrap(np.radians(P[:,2]))); o=[]
    for s,h,x,y,z in X:
        if s<P[0,0]-5 or s>P[-1,0]+5: continue
        a,c=dest(np.interp(s,P[:,0],P[:,1]),np.interp(s,P[:,0],lo),x,y,h); o.append(np.c_[a,(c+180)%360-180,-z])
    return (np.concatenate(o) if o else np.zeros((0,3))),types
def s7k(f,lim=None):
    b=np.memmap(f,"u1","r"); N=len(b); i=0; R=[]
    v=bytes(b[:min(N,400)]).find(struct.pack("<I",0xFFFF)); i=v-4
    while 0<=i and i+64<N:
        h=bytes(b[i:i+64]); ver,off,sync,size=struct.unpack_from("<HHII",h,0)
        if sync!=0xFFFF or size<64: break
        yr,dy,sec,hr,mi=struct.unpack_from("<HHfBB",h,20); rec=struct.unpack_from("<I",h,32)[0]; dev=struct.unpack_from("<I",h,36)[0]; R.append((rec,dev,i,size,off,yr,dy,hr*3600+mi*60+sec)); i+=size
        if lim and len(R)>=lim: break
    return b,R
def s7k_xyz(f):  # record 7047 with its processed part (position, heading, depth, along, across); beams that pass both quality tests
    b,R=s7k(f); o=[]
    for r in R:
        if r[0]!=7047: continue
        x=bytes(b[r[2]:r[2]+r[3]]); od=struct.unpack_from("<I",x,12)[0]; h,ns,ss,nr,rs=struct.unpack_from("<HIHIH",x,64)
        if not(h==36 and rs==32 and od==64+h+ns*ss+nr*rs and r[3]-4-od==45+20*nr): continue
        q=np.frombuffer(x,"u1",nr*32,64+h+ns*ss).reshape(nr,32)[:,16]; _,la,lo,hd=struct.unpack_from("<fddf",x,od); z=np.frombuffer(x,"<f4",5*nr,od+45).reshape(nr,5).astype("f8"); k=(q&3==3)&np.isfinite(z).all(1)&(z[:,0]>0)&(abs(z[:,2])<=np.tan(np.radians(60))*z[:,0]); a,c=dest(np.degrees(la),np.degrees(lo),z[k,1],z[k,2],hd); o.append(np.c_[a,(c+180)%360-180,-z[k,0]])
    del b
    return np.concatenate(o) if o else np.zeros((0,3))
