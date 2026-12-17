# Camera centres and headings of a vloopmap output against a COLMAP binary model, after the best similarity.
import sys, struct, os, numpy as np
def qR(q):
    w,x,y,z=q; return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def ref(d):
    out={}
    with open(os.path.join(d,"images.bin"),"rb") as f:
        n,=struct.unpack("<Q",f.read(8))
        for _ in range(n):
            f.read(4); q=struct.unpack("<4d",f.read(32)); t=np.array(struct.unpack("<3d",f.read(24))); f.read(4)
            name=b""
            while (c:=f.read(1))!=b"\0": name+=c
            m,=struct.unpack("<Q",f.read(8)); f.read(24*m)
            R=qR(q); out[os.path.splitext(name.decode())[0]]=(R,-R.T@t)
    return out
def ours(d, face=None):
    # frames.txt names the photo behind frame i; a split view is <stem>@<face>
    names=[os.path.splitext(os.path.basename(l.strip()))[0] for l in open(os.path.join(d,"frames.txt")) if l.strip()]
    names=[n.split("_",1)[1] if n[:5].isdigit() and "_" in n else n for n in names]
    out={}
    rows=[l for l in open(os.path.join(d,"colmap","sparse","0","images.txt")) if l.strip() and not l.startswith("#")]
    for l in rows:
        p=l.split()
        if len(p)!=10 or not p[9].startswith("frame_"): continue
        R=qR(list(map(float,p[1:5]))); t=np.array(list(map(float,p[5:8]))); n=names[int(p[9][6:11])]
        if "@" in n:
            n,f=n.split("@")
            if f!=(face or "front"): continue
        out[n]=(R,-R.T@t)
    return out
if __name__=="__main__":
    a,b=ref(sys.argv[1]),ours(sys.argv[2]); k=sorted(set(a)&set(b))
    A=np.array([a[i][1] for i in k]); B=np.array([b[i][1] for i in k])
    ma,mb=A.mean(0),B.mean(0); H=(B-mb).T@(A-ma); U,Sg,Vt=np.linalg.svd(H); D=np.diag([1,1,np.sign(np.linalg.det(Vt.T@U.T))])
    R=Vt.T@D@U.T; s=np.trace(np.diag(Sg)@D)/((B-mb)**2).sum(); e=np.linalg.norm((s*(R@(B-mb).T).T+ma)-A,axis=1)
    size=np.median(np.linalg.norm(A-np.median(A,0),axis=1))
    ang=[np.degrees(np.arccos(np.clip((np.trace(a[i][0]@(b[i][0]@R.T).T)-1)/2,-1,1))) for i in k]
    print("%d cameras; centres off by %.1f%% of the rig's spread at the median, %.1f%% at the 90th, %.1f%% worst; headings off %.2f deg median, %.2f at the 90th"%(len(k),100*np.median(e)/size,100*np.percentile(e,90)/size,100*e.max()/size,np.median(ang),np.percentile(ang,90)))
