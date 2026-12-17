import sys, os, struct
def info(p):
    with open(p,"rb") as f: d = f.read(1<<20)
    ori=None; dims=None; i=2
    while i < len(d)-4 and d[i]==0xFF:
        m=d[i+1]; n=struct.unpack(">H",d[i+2:i+4])[0]; seg=d[i+4:i+2+n]
        if m==0xE1 and seg[:6]==b"Exif\0\0" and ori is None:
            t=seg[6:]; e="<" if t[:2]==b"II" else ">"; o=struct.unpack(e+"I",t[4:8])[0]; k=struct.unpack(e+"H",t[o:o+2])[0]
            for j in range(k):
                ent=t[o+2+12*j:o+14+12*j]; tag=struct.unpack(e+"H",ent[:2])[0]
                if tag==0x112: ori=struct.unpack(e+"H",ent[8:10])[0]
        if m in (0xC0,0xC1,0xC2): dims=struct.unpack(">HH",seg[1:5])[::-1]; break
        i+=2+n
    return dims, ori
for d in (sys.argv[1:] if __name__=="__main__" else []):
    print("==", d)
    for n in sorted(os.listdir(d)):
        if n.lower().endswith((".jpg",".jpeg")): print("  ", n, *info(os.path.join(d,n)))
