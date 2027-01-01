# keeps only the datagrams needed for depth, position, installation and sound speed; the file stays valid for the reader
import struct,os
def strip_all(p,keep=b"PXIiRUCG0"):
    b=open(p,"rb").read(); i=0; N=len(b); o=[]
    while i+20<N:
        L=struct.unpack_from("<I",b,i)[0]
        if L<16 or L>200000 or i+4+L>N or b[i+4]!=2: i+=1; continue
        if b[i+5] in keep: o.append(b[i:i+4+L])
        i+=4+L
    with open(p+".tmp","wb") as w: w.write(b"".join(o))
    os.replace(p+".tmp",p)
def strip_s7k(p,keep=(7200,1010,7001,7030,7047)):
    import rawmb
    b,R=rawmb.s7k(p)
    with open(p+".tmp","wb") as w:
        for r in R:
            if r[0] in keep: w.write(bytes(b[r[2]:r[2]+r[3]]))
    b._mmap.close(); del b; os.replace(p+".tmp",p)
