"""Prototype: tracks by guided optical flow from vloopmap's own geometry, then bundle adjustment. No features, no COLMAP."""
import sys, os, time, numpy as np, cv2
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation as Rot
src, dst = sys.argv[1], sys.argv[2]; DS = 2; HP = 10; RAD = 40; NCORN = int(sys.argv[3]) if len(sys.argv)>3 else 600
sp = os.path.join(src,"colmap","sparse","0")
cams = {}; 
for ln in open(os.path.join(sp,"cameras.txt")):
    a = ln.split()
    if a and a[0]!="#": cams[int(a[0])] = (int(a[2]),int(a[3]),float(a[4]),float(a[5]),float(a[6]),float(a[7]))
ims = []
for ln in open(os.path.join(sp,"images.txt")):
    a = ln.split()
    if len(a)>=10 and a[0]!="#": ims.append((np.array(a[1:5],float), np.array(a[5:8],float), int(a[8]), a[9]))
P3 = np.loadtxt(os.path.join(sp,"points3D.txt"), usecols=(1,2,3))
n = len(ims); t0 = time.time()
Rs = [Rot.from_quat([q[1],q[2],q[3],q[0]]).as_matrix() for q,_,_,_ in ims]; Ts = [t for _,t,_,_ in ims]
K = [cams[c] for _,_,c,_ in ims]
gray = [cv2.resize(cv2.imread(os.path.join(src,"colmap","images",nm), cv2.IMREAD_GRAYSCALE|cv2.IMREAD_IGNORE_ORIENTATION), None, fx=1/DS, fy=1/DS, interpolation=cv2.INTER_AREA) for *_,nm in ims]
t_read = time.time()-t0; t0 = time.time()
def proj(i, X, R=None, t=None, f=None):
    w,h,fx,fy,cx,cy = K[i]; Xc = X@(Rs[i] if R is None else R).T + (Ts[i] if t is None else t); z = Xc[:,2]
    f = fx if f is None else f
    return np.stack([f*Xc[:,0]/z+cx, f*Xc[:,1]/z+cy],1), z
lk = dict(winSize=(31,31), maxLevel=5, criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT, 30, 0.01))
obs = []  # (cam, point, u, v) full-size pixels
X0 = []
for i in range(n):
    w,h = K[i][0], K[i][1]
    uv, z = proj(i, P3); ok = (z>0)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
    idx = np.flatnonzero(ok); cell = 8*DS; gw, gh = w//cell+1, h//cell+1
    key = (uv[idx,1]//cell).astype(int)*gw + (uv[idx,0]//cell).astype(int)
    order = np.lexsort((z[idx], key)); k2, first = np.unique(key[order], return_index=True)
    near = dict(zip(k2, idx[order][first]))   # nearest point in each cell
    c = cv2.goodFeaturesToTrack(gray[i], NCORN, 0.01, 12*2/DS)
    if c is None: continue
    c = c.reshape(-1,2)
    pid = np.array([near.get(int(v*DS//cell)*gw+int(u*DS//cell), -1) for u,v in c]); c = c[pid>=0]; pid = pid[pid>=0]
    zi = z[pid]; X = P3[pid]; base = len(X0); X0 += list(X); seen = np.zeros(len(X), int)
    for k in range(len(X)): obs.append((i, base+k, c[k,0]*DS, c[k,1]*DS))
    # depth of each corner in camera i, and the patch around it
    w_,h_,fx,fy,cx_,cy_ = K[i]; Xc = X@Rs[i].T+Ts[i]; zc = Xc[:,2]
    def back(u,v): return (np.stack([(u-cx_)/fx*zc,(v-cy_)/fy*zc,zc],1)-Ts[i])@Rs[i]   # world points at the corner's depth
    U,V = c[:,0]*DS, c[:,1]*DS; d = 8.0*DS
    W0, W1, W2 = back(U,V), back(U+d,V), back(U,V+d)
    for j in range(n):
        if j==i: continue
        g0, zj = proj(j, W0); g1,_ = proj(j, W1); g2,_ = proj(j, W2); hj, wj = gray[j].shape
        g0/=DS; g1/=DS; g2/=DS
        m = (zj>0)&(g0[:,0]>0)&(g0[:,0]<wj)&(g0[:,1]>0)&(g0[:,1]<hj)
        for k in np.flatnonzero(m):
            x0,y0 = int(round(c[k,0])), int(round(c[k,1]))
            if x0<HP or y0<HP or x0>=gray[i].shape[1]-HP or y0>=gray[i].shape[0]-HP: continue
            A = np.stack([(g1[k]-g0[k])/(d/DS), (g2[k]-g0[k])/(d/DS)],1)       # i-pixel offsets -> j pixels
            sc_ = np.sqrt(abs(np.linalg.det(A)))
            if not (0.4<sc_<2.5): continue
            S = 2*(HP+RAD)+1; M = np.hstack([A, (g0[k]-A@np.array([HP+RAD+ (c[k,0]-x0), HP+RAD+(c[k,1]-y0)]))[:,None]])
            win = cv2.warpAffine(gray[j], M, (S,S), flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            tpl = gray[i][y0-HP:y0+HP+1, x0-HP:x0+HP+1]
            r = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED); _, best, _, loc = cv2.minMaxLoc(r)
            if best < 0.8 or not (0<loc[0]<2*RAD and 0<loc[1]<2*RAD): continue
            r2 = r.copy(); cv2.circle(r2, loc, 4, -1.0, -1)
            if r2.max() > best-0.1: continue                                     # not the only good place
            px = r[loc[1], loc[0]-1:loc[0]+2]; py = r[loc[1]-1:loc[1]+2, loc[0]]
            sx = 0.5*(px[0]-px[2])/(px[0]-2*px[1]+px[2]-1e-9); sy = 0.5*(py[0]-py[2])/(py[0]-2*py[1]+py[2]-1e-9)
            e = np.array([loc[0]+sx-RAD, loc[1]+sy-RAD]); uvj = g0[k]+A@e
            obs.append((j, base+k, uvj[0]*DS, uvj[1]*DS))
obs = np.array(obs); X0 = np.array(X0)
cnt = np.bincount(obs[:,1].astype(int), minlength=len(X0)); keep = cnt>=2
remap = -np.ones(len(X0),int); remap[keep] = np.arange(keep.sum()); obs = obs[keep[obs[:,1].astype(int)]]
ci = obs[:,0].astype(int); pi = remap[obs[:,1].astype(int)]; uvo = obs[:,2:4]; X0 = X0[keep]; m = len(X0)
t_track = time.time()-t0; t0 = time.time()
print("tracks %d, observations %d (%.1f per track), per camera min %d"%(m, len(obs), len(obs)/m, np.bincount(ci,minlength=n).min()))
f0 = K[0][2]; cx = np.array([k[4] for k in K])[ci]; cy = np.array([k[5] for k in K])[ci]
R0 = np.array(Rs); T0 = np.array(Ts)
def unpack(p):
    d = p[:6*n].reshape(n,6); X = p[6*n:6*n+3*m].reshape(m,3); f = f0*np.exp(p[-1]); return d, X, f
def res(p):
    d, X, f = unpack(p); dR = Rot.from_rotvec(d[:,:3]).as_matrix()
    R = np.einsum("nij,njk->nik", dR, R0); Xc = np.einsum("oij,oj->oi", R[ci], X[pi]) + T0[ci] + d[ci,3:]
    z = Xc[:,2]; r = np.stack([f*Xc[:,0]/z+cx-uvo[:,0], f*Xc[:,1]/z+cy-uvo[:,1]],1).ravel()
    return np.concatenate([r, 1e3*d[0]])     # camera 0 held: the gauge
A = lil_matrix((2*len(obs)+6, 6*n+3*m+1), dtype=int); o = np.arange(len(obs))
for s in range(2):
    for k in range(6): A[2*o+s, 6*ci+k] = 1
    for k in range(3): A[2*o+s, 6*n+3*pi+k] = 1
    A[2*o+s, -1] = 1
for k in range(6): A[2*len(obs)+k, k] = 1
p0 = np.concatenate([np.zeros(6*n), X0.ravel(), [0.0]])
e0 = np.hypot(*res(p0)[:2*len(obs)].reshape(-1,2).T)
sol = least_squares(res, p0, jac_sparsity=A, loss="huber", f_scale=2.0, x_scale="jac", method="trf", max_nfev=400, verbose=0); print("solver:", sol.status, sol.nfev, "evaluations")
e1 = np.hypot(*res(sol.x)[:2*len(obs)].reshape(-1,2).T); t_ba = time.time()-t0
d, X, f = unpack(sol.x)
print("track reprojection: before median %.1f px, after %.2f px ; focal %.1f -> %.1f ; rotations moved median %.2f max %.2f deg"%(np.median(e0), np.median(e1), f0, f, *np.degrees([np.median(np.linalg.norm(d[:,:3],axis=1)), np.max(np.linalg.norm(d[:,:3],axis=1))])))
print("seconds: read+downsize %.1f, tracks %.1f, adjustment %.1f"%(t_read, t_track, t_ba))
os.makedirs(os.path.join(dst,"colmap","sparse","0"), exist_ok=True)
import shutil; shutil.copy(os.path.join(src,"frames.txt"), dst)
with open(os.path.join(dst,"colmap","sparse","0","cameras.txt"),"w") as fo:
    for i,(w,h,_,_,cx_,cy_) in enumerate(K): fo.write("%d PINHOLE %d %d %.6f %.6f %.6f %.6f\n"%(i+1,w,h,f,f,cx_,cy_))
with open(os.path.join(dst,"colmap","sparse","0","images.txt"),"w") as fo:
    for i in range(n):
        R = Rot.from_rotvec(d[i,:3]).as_matrix()@R0[i]; q = Rot.from_matrix(R).as_quat(); t = T0[i]+d[i,3:]
        fo.write("%d %.9f %.9f %.9f %.9f %.9f %.9f %.9f %d %s\n\n"%(i+1,q[3],q[0],q[1],q[2],t[0],t[1],t[2],i+1,ims[i][3]))
with open(os.path.join(dst,"colmap","sparse","0","points3D.txt"),"w") as fo:
    for k,x in enumerate(X): fo.write("%d %.6f %.6f %.6f 128 128 128 0.0\n"%(k+1,*x))
