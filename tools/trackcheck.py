# Are vloopmap's matches consistent with Spirula's cameras?  trackcheck.py "<scene>" tracks.txt <loopmap out dir>
import sys, os, struct, numpy as np
from exif import info
B = os.environ.get("SCENES", r"C:\path\to\scenes"); scene, tracks, L = sys.argv[1:4]
S = os.path.join(B, scene + "_dataset", "sparse", "0")
NP = {0:3,1:4,2:4,3:5,4:8}
def q2R(q):
    w,x,y,z = q
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],[2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
cams = {}
with open(os.path.join(S,"cameras.bin"),"rb") as f:
    n, = struct.unpack("<Q", f.read(8))
    for _ in range(n):
        cid, m, w, h = struct.unpack("<iiQQ", f.read(24)); cams[cid] = (m,w,h,struct.unpack("<%dd"%NP[m], f.read(8*NP[m])))
imgs = {}
with open(os.path.join(S,"images.bin"),"rb") as f:
    n, = struct.unpack("<Q", f.read(8))
    for _ in range(n):
        f.read(4); q = struct.unpack("<4d", f.read(32)); t = struct.unpack("<3d", f.read(24)); cid, = struct.unpack("<i", f.read(4))
        nm = b""
        while (ch := f.read(1)) != b"\0": nm += ch
        k, = struct.unpack("<Q", f.read(8)); f.read(24*k)
        imgs[nm.decode()] = (q2R(q), np.array(t), cid)
src = [x.strip() for x in open(os.path.join(L,"frames.txt")) if x.strip()]
def proj(cam, X):
    m,w,h,p = cam; x,y = X[0]/X[2], X[1]/X[2]
    if m==4:
        k1,k2,p1,p2 = p[4:8]; r2=x*x+y*y; d=1+k1*r2+k2*r2*r2
        return np.array([p[0]*(x*d+2*p1*x*y+p2*(r2+2*x*x))+p[2], p[1]*(y*d+p1*(r2+2*y*y)+2*p2*x*y)+p[3]])
    if m==1: return np.array([p[0]*x+p[2], p[1]*y+p[3]])
    raise SystemExit("model")
def unproj(cam, u, v):
    m,w,h,p = cam; fx,fy,cx,cy = (p[0],p[1],p[2],p[3]) if m in (1,4) else (p[0],p[0],p[1],p[2])
    x0,y0 = (u-cx)/fx, (v-cy)/fy; x,y = x0,y0
    for _ in range(8):
        e = proj(cam, np.array([x,y,1.0])) - (u,v); x -= e[0]/fx; y -= e[1]/fy
    return x,y
ori = {}
def stored(i, x, y):   # upright pixel -> pixel of the file as stored
    if i not in ori:
        (w,h),o = info(src[i]); ori[i] = (o or 1, w, h)
    o, w, h = ori[i]   # w, h of the stored file
    if o==3: return w-1-x, h-1-y
    if o==6: return y, h-1-x
    if o==8: return w-1-y, x
    return x, y
T = {}
for ln in open(tracks):
    a = ln.split(); T.setdefault(int(a[0]), []).append((int(a[1]), float(a[2]), float(a[3])))
res = []; n2 = 0; byn = {}
for obs in T.values():
    rows = []; keep = []
    for (i,x,y) in obs:
        nm = os.path.basename(src[i])
        if nm not in imgs: continue
        R,t,cid = imgs[nm]; u,v = stored(i,x,y); a,b = unproj(cams[cid],u,v)
        Pm = np.hstack([R,t[:,None]]); rows += [a*Pm[2]-Pm[0], b*Pm[2]-Pm[1]]; keep.append((R,t,cid,u,v))
    if len(keep) < 2: continue
    X = np.linalg.svd(np.array(rows))[2][-1]; X = X[:3]/X[3]
    e = [np.linalg.norm(proj(cams[c], R@X+t)-(u,v)) for (R,t,c,u,v) in keep]
    res.append(max(e)); byn.setdefault(len(keep), []).append(max(e))
res = np.array(res)
print("tracks %d ; worst sighting of each track under Spirula's cameras, px of the full photo: median %.2f, 75%% %.2f, 90%% %.2f"%(len(res), np.median(res), np.percentile(res,75), np.percentile(res,90)))
for k in sorted(byn): print("  seen in %d photos: %5d tracks, median %.2f"%(k, len(byn[k]), np.median(byn[k])))
