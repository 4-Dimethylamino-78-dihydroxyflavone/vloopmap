import struct, sys, os, numpy as np
B = os.environ.get("SCENES", r"C:\path\to\scenes")
scene = sys.argv[1]
L = sys.argv[3] if len(sys.argv)>3 else os.path.join(B, scene + "_out_loopmap"); S = os.path.join(B, scene + "_dataset", "sparse", "0")
NP = {0:3,1:4,2:4,3:5,4:8,5:8,6:12,7:5,8:4,9:5,10:12}
NAME = {0:"SIMPLE_PINHOLE",1:"PINHOLE",2:"SIMPLE_RADIAL",3:"RADIAL",4:"OPENCV",5:"OPENCV_FISHEYE",6:"FULL_OPENCV",7:"FOV",8:"SIMPLE_RADIAL_FISHEYE",9:"RADIAL_FISHEYE",10:"THIN_PRISM_FISHEYE"}
def q2R(q):
    w,x,y,z = q
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],[2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
# spirula
cams = {}
with open(os.path.join(S,"cameras.bin"),"rb") as f:
    n, = struct.unpack("<Q", f.read(8))
    for _ in range(n):
        cid, m, w, h = struct.unpack("<iiQQ", f.read(24))
        p = struct.unpack("<%dd"%NP[m], f.read(8*NP[m])); cams[cid] = (m,w,h,p)
print("SPIRULA cameras:", len(cams))
for c,(m,w,h,p) in cams.items(): print("  ", c, NAME[m], w, h, " ".join("%.6g"%v for v in p))
imgs = {}
with open(os.path.join(S,"images.bin"),"rb") as f:
    n, = struct.unpack("<Q", f.read(8))
    for _ in range(n):
        iid, = struct.unpack("<i", f.read(4)); q = struct.unpack("<4d", f.read(32)); t = struct.unpack("<3d", f.read(24)); cid, = struct.unpack("<i", f.read(4))
        nm = b""
        while True:
            ch = f.read(1)
            if ch == b"\0": break
            nm += ch
        k, = struct.unpack("<Q", f.read(8))
        d = np.frombuffer(f.read(24*k), dtype=[("x","<f8"),("y","<f8"),("id","<i8")])
        imgs[nm.decode()] = (np.array(q), np.array(t), cid, d)
print("SPIRULA images:", len(imgs)); 
pts = {}; errs=[]; tl=[]
with open(os.path.join(S,"points3D.bin"),"rb") as f:
    n, = struct.unpack("<Q", f.read(8))
    for _ in range(n):
        pid, = struct.unpack("<Q", f.read(8)); xyz = struct.unpack("<3d", f.read(24)); f.read(3); e, = struct.unpack("<d", f.read(8)); k, = struct.unpack("<Q", f.read(8)); f.read(8*k)
        pts[pid] = xyz; errs.append(e); tl.append(k)
P = np.array(list(pts.values()))
print("SPIRULA points:", len(pts), "mean reproj err %.3f px"%np.mean(errs), "mean track %.2f"%np.mean(tl))
# loopmap
lc = {}
for ln in open(os.path.join(L,"colmap","sparse","0","cameras.txt")):
    if ln[0]=="#" or not ln.strip(): continue
    a = ln.split(); lc[int(a[0])] = (a[1], int(a[2]), int(a[3]), [float(v) for v in a[4:]])
li = []
for ln in open(os.path.join(L,"colmap","sparse","0","images.txt")):
    a = ln.split()
    if ln[0]=="#" or len(a)<10: continue
    li.append((np.array([float(v) for v in a[1:5]]), np.array([float(v) for v in a[5:8]]), int(a[8]), a[9]))
src = [os.path.basename(x.strip()) for x in open(os.path.join(L,"frames.txt")) if x.strip()]
LP = np.loadtxt(os.path.join(L,"colmap","sparse","0","points3D.txt"), usecols=(1,2,3))
print("LOOPMAP images", len(li), "points", len(LP))
fx = np.array([lc[c][3][0] for c in lc]); fy = np.array([lc[c][3][1] for c in lc])

cen = lambda q,t: -q2R(q).T @ t
A=[];Bc=[];pairs=[]
for (q,t,cid,nm),s in zip(li,src):
    if s in imgs:
        A.append(cen(q,t)); Bc.append(cen(imgs[s][0],imgs[s][1])); pairs.append((q,t,cid,nm,s))
    
A=np.array(A); Bc=np.array(Bc)
# umeyama loopmap->spirula
ma, mb = A.mean(0), Bc.mean(0); Ac, Bcc = A-ma, Bc-mb
U,D,Vt = np.linalg.svd(Bcc.T@Ac/len(A)); Sg = np.eye(3)
if np.linalg.det(U)*np.linalg.det(Vt)<0: Sg[2,2]=-1
R = U@Sg@Vt; sc = np.trace(np.diag(D)@Sg)/Ac.var(0).sum(); tt = mb - sc*R@ma
res = np.linalg.norm((sc*(R@A.T).T+tt)-Bc,axis=1)
ext = np.linalg.norm(Bcc,axis=1).mean()
print("similarity scale loopmap->spirula %.4f ; camera-centre residual mean %.4f max %.4f (spirula units), path radius %.3f => %.1f%% / %.1f%%"%(sc,res.mean(),res.max(),ext,100*res.mean()/ext,100*res.max()/ext))
print("loopmap cam path radius %.3f ; loopmap points bbox p1..p99 %s ; spirula points bbox p1..p99 %s"%(np.linalg.norm(Ac,axis=1).mean(), np.round(np.percentile(LP,99,0)-np.percentile(LP,1,0),2), np.round(np.percentile(P,99,0)-np.percentile(P,1,0),2)))
def distort(m,p,x,y):
    m = {v:k for k,v in NAME.items()}.get(m,m)
    if m==1: return p[0]*x+p[2], p[1]*y+p[3]
    if m==0: return p[0]*x+p[1], p[0]*y+p[2]
    if m==2:
        r2=x*x+y*y; d=1+p[3]*r2; return p[0]*x*d+p[1], p[0]*y*d+p[2]
    if m==3:
        r2=x*x+y*y; d=1+p[3]*r2+p[4]*r2*r2; return p[0]*x*d+p[1], p[0]*y*d+p[2]
    if m==4:
        k1,k2,p1,p2=p[4:8]; r2=x*x+y*y; d=1+k1*r2+k2*r2*r2
        return p[0]*(x*d+2*p1*x*y+p2*(r2+2*x*x))+p[2], p[1]*(y*d+p1*(r2+2*y*y)+2*p2*x*y)+p[3]
    raise SystemExit("model %d"%m)
from exif import info

MODE = sys.argv[2] if len(sys.argv)>2 else "old"
rows=[]
for (q,t,cid,nm,s) in pairs:
    sq,st,scid,d = imgs[s]; m,w,h,p = cams[scid]
    ok = d["id"]>=0
    X = np.array([pts[i] for i in d["id"][ok]]); uv = np.stack([d["x"][ok],d["y"][ok]],1)
    Xl = ((R.T@(X-tt).T).T)/sc; Rl = q2R(q); Xc = (Rl@Xl.T).T+t; x,y = Xc[:,0]/Xc[:,2], Xc[:,1]/Xc[:,2]
    lm,lw,lh,lp = lc[cid]
    cands = [(uv[:,0],uv[:,1])]
    if MODE=="old":  # the 8 Dec build re-encoded photos upright; Spirula may have read them as stored
        if (w,h)==(lw,lh): cands.append((w-uv[:,0], h-uv[:,1]))
        else: cands += [(h-uv[:,1], uv[:,0]), (uv[:,1], w-uv[:,0])]
    pu,pv = distort(lm,lp,x,y)
    best = min(cands, key=lambda c: np.median(np.hypot(pu-c[0], pv-c[1])))
    rows.append((x,y,best[0],best[1],(lm,lp),max(lw,lh)==lw, p[0]))

from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
# everything in loopmap's frame. World points Xw (spirula points mapped by the similarity), per image: pose (Rl,t), K, observations.
data=[]
for (q,t,cid,nm,s_),row in zip(pairs,rows):
    sq,st,scid,d = imgs[s_]; ok = d["id"]>=0
    X = np.array([pts[i] for i in d["id"][ok]]); Xl = ((R.T@(X-tt).T).T)/sc
    lp=row[4]; data.append((Xl, q2R(q), t, lp, row[2], row[3]))
def med(res): return np.median([np.median(r) for r in res]), np.max([np.median(r) for r in res])
def errs(sim=None, per=None):
    out=[]
    for i,(Xl,Rl,t,lp,ou,ov) in enumerate(data):
        Xw = Xl
        if sim is not None: Xw = np.exp(sim[6])*(Rot.from_rotvec(sim[:3]).apply(Xl)) + sim[3:6]
        Rc, tc = Rl, t
        if per is not None:
            dR = Rot.from_rotvec(per[i][:3]).as_matrix(); Rc = dR@Rl; tc = dR@t + per[i][3:6]
        Xc = (Rc@Xw.T).T+tc; z=Xc[:,2]
        pu,pv = distort(lp[0],lp[1],Xc[:,0]/z,Xc[:,1]/z)
        out.append(np.hypot(pu-ou, pv-ov))
    return out
print("0  centre-fitted similarity:            median %.1f worst %.1f"%med(errs()))
hub = lambda e: np.sqrt(np.minimum(e, 50.0))  # crude robust
r = least_squares(lambda p: np.concatenate([hub(e[::4]) for e in errs(p)]), np.zeros(7), method="trf")
sim=r.x; print("1  best 7-DoF similarity (points refit):  median %.1f worst %.1f"%med(errs(sim)))
# per-camera refinement with world points fixed
def fit(i, mask):
    def f(p):
        v=np.zeros(6); v[mask]=p; per=[np.zeros(6)]*len(data); per[i]=v
        return np.minimum(errs(sim,per)[i],200.0)
    v=np.zeros(6); v[mask]=least_squares(f, np.zeros(mask.sum())).x; return v
rm=np.array([1,1,1,0,0,0],bool); am=np.ones(6,bool)
if os.environ.get("QUICK"): sys.exit()
pr=[fit(i,rm) for i in range(len(data))]; print("2  + each camera's rotation refined:      median %.1f worst %.1f   (rotation moved: median %.2f deg, max %.2f)"%(*med(errs(sim,pr)), np.degrees(np.median([np.linalg.norm(p[:3]) for p in pr])), np.degrees(np.max([np.linalg.norm(p[:3]) for p in pr]))))
pa=[fit(i,am) for i in range(len(data))]; print("3  + each camera's rotation and position: median %.1f worst %.1f"%med(errs(sim,pa)))
print("   (Spirula's own cameras without distortion score about 5 px on this scene; that is the floor for a pinhole)")
