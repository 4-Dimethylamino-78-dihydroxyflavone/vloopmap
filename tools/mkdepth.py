# Experiment: from a vloopmap output, make depths/ (one 16-bit map a view) and a seed cloud kept
# only where several views agree on the surface.   mkdepth.py <vloopmap out dir> [agree_views] [tolerance]
import sys, os, json, numpy as np, cv2
out = sys.argv[1]; NEED = int(sys.argv[2]) if len(sys.argv) > 2 else 3; TOL = float(sys.argv[3]) if len(sys.argv) > 3 else 0.03
sp = os.path.join(out, "colmap", "sparse", "0")
cams = {}
for ln in open(os.path.join(sp, "cameras.txt")):
    if ln[0] == "#" or not ln.strip(): continue
    a = ln.split(); cams[int(a[0])] = (a[1], int(a[2]), int(a[3]), [float(v) for v in a[4:]])
def q2R(q):
    w,x,y,z = q
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],[2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
views = []
for ln in open(os.path.join(sp, "images.txt")):
    a = ln.split()
    if ln[0] == "#" or len(a) < 10: continue
    views.append((q2R([float(v) for v in a[1:5]]), np.array([float(v) for v in a[5:8]]), cams[int(a[8])], a[9]))
# The dense cloud is in the run's own frame; the COLMAP model is levelled. Same rigid move as the cameras'.
raw = json.load(open(os.path.join(out, "poses.json")))["frames"]; up = json.load(open(os.path.join(out, "poses_upright.json")))["frames"]
A = np.array(raw[0]["extrinsics_c2w"]).reshape(4,4); B = np.array(up[0]["extrinsics_c2w"]).reshape(4,4); M = B @ np.linalg.inv(A)
with open(os.path.join(out, "scene.ply"), "rb") as f:
    n = 0
    while True:
        ln = f.readline().decode()
        if ln.startswith("element vertex"): n = int(ln.split()[2])
        if ln.startswith("end_header"): break
    pts = np.frombuffer(f.read(n*15), dtype=[("p","<f4",3),("c","u1",3)])
X = pts["p"].astype(np.float64) @ M[:3,:3].T + M[:3,3]
s = np.cbrt(abs(np.linalg.det(M[:3,:3]))); print("points", len(X), "frame scale %.4f" % s)
def project(v, X):
    R, t, (model, w, h, p), _ = v
    Xc = X @ R.T + t; z = Xc[:,2]; x = Xc[:,0]/np.maximum(z,1e-9); y = Xc[:,1]/np.maximum(z,1e-9)
    if model == "OPENCV":
        r2 = x*x+y*y; d = 1+p[4]*r2+p[5]*r2*r2; x, y = x*d, y*d
    return p[0]*x+p[2], p[1]*y+p[3], z, w, h
SIDE = 504
maps = []
for v in views:
    u, vv, z, w, h = project(v, X); k = SIDE/max(w,h); W, H = round(w*k), round(h*k)
    ix = np.floor((u+0.5)*k).astype(np.int64); iy = np.floor((vv+0.5)*k).astype(np.int64)
    ok = (z > 1e-6) & (ix >= 0) & (iy >= 0) & (ix < W) & (iy < H)
    D = np.full(W*H, np.inf); np.minimum.at(D, iy[ok]*W+ix[ok], z[ok]); maps.append((D.reshape(H,W), k))
zmax = max(np.max(D[np.isfinite(D)]) for D,_ in maps)
os.makedirs(os.path.join(out, "depths"), exist_ok=True)
for (D,_), v in zip(maps, views):
    img = np.where(np.isfinite(D), np.clip(D/zmax*65000, 1, 65535), 0).astype(np.uint16)
    cv2.imencode(".png", img)[1].tofile(os.path.join(out, "depths", os.path.splitext(v[3])[0]+".png"))
print("depth maps", len(maps), "holes %.1f%%" % (100*np.mean([np.mean(~np.isfinite(D)) for D,_ in maps])))
agree = np.zeros(len(X), np.int32); front = np.zeros(len(X), np.int32)
for (D,k), v in zip(maps, views):
    u, vv, z, w, h = project(v, X); H, W = D.shape
    ix = np.floor((u+0.5)*k).astype(np.int64); iy = np.floor((vv+0.5)*k).astype(np.int64)
    ok = (z > 1e-6) & (ix >= 0) & (iy >= 0) & (ix < W) & (iy < H)
    d = np.full(len(X), np.nan); d[ok] = D[iy[ok], ix[ok]]
    agree += (np.abs(d/z-1) <= TOL); front += (z < d*(1-3*TOL))     # in front of what this view sees: in its free space
keep = (agree >= NEED) & (front == 0)
print("kept %d of %d (%.1f%%): seen alike by %d views or more, and in no view's free space; free-space alone drops %.1f%%" % (keep.sum(), len(X), 100*keep.mean(), NEED, 100*np.mean(front>0)))
def write(path, sel):
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n" % sel.sum()).encode())
        o = np.zeros(sel.sum(), dtype=[("p","<f4",3),("c","u1",3)]); o["p"] = X[sel]; o["c"] = pts["c"][sel]; f.write(o.tobytes())
write(os.path.join(out, "seed_agreed.ply"), keep); write(os.path.join(out, "cloud_levelled.ply"), np.ones(len(X), bool))
