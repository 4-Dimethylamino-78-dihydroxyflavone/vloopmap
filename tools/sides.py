# Add four tilted side views a photo to a flattened vloopmap output: drawn from the fisheye photos
# with the lens the solve found, posed from the flat view's camera.
import sys, os, shutil, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import fishscore as F
run, out, tilt, fov = sys.argv[1], sys.argv[2], 42.0, 84.0
src = [os.path.join(sys.argv[3], os.path.splitext(os.path.basename(l.strip()))[0] + ".JPG") for l in open(os.path.join(run, "frames.txt")) if l.strip()]
most = None
for p in src[::max(1, len(src)//24)]:
    g = cv2.cvtColor(cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_REDUCED_COLOR_8), cv2.COLOR_BGR2GRAY); most = g if most is None else np.maximum(most, g)
lit = most > 24; xs = np.where(lit.mean(0) > 0.05)[0]; ys = np.where(lit.mean(1) > 0.05)[0]
cx, cy, r = (xs[0]+xs[-1]+1)*4-0.5, (ys[0]+ys[-1]+1)*4-0.5, (xs[-1]-xs[0]+1+ys[-1]-ys[0]+1)*2
if len(sys.argv) > 5: cx, cy = map(float, sys.argv[5].split(","))
cams = [l.split() for l in open(os.path.join(run, "colmap", "sparse", "0", "cameras.txt")) if not l.startswith("#")]
W, fx = int(cams[0][2]), float(cams[0][4]); drawn = W / 2 / np.tan(np.radians(55)); fl = r / (np.pi/2) * fx / drawn
print("disc r %.0f; flat view drawn at f %.1f, solved %.1f: the lens spreads %.1f px a radian (%.1f degrees across)" % (r, drawn, fx, fl, np.degrees(2*r/fl)))
side = int(2*fl*np.tan(np.radians(fov/2))) // 2 * 2; f = side/2/np.tan(np.radians(fov/2))
u = (np.arange(side) - (side-1)/2) / f; X, Y = np.meshgrid(u, u); ray = np.stack([X, Y, np.ones_like(X)], -1)
t = np.radians(tilt); c, s = np.cos(t), np.sin(t)
faces = {"right": np.array([[c,0,s],[0,1,0],[-s,0,c]]), "left": np.array([[c,0,-s],[0,1,0],[s,0,c]]), "down": np.array([[1,0,0],[0,c,s],[0,-s,c]]), "up": np.array([[1,0,0],[0,c,-s],[0,s,c]])}
maps = {}
for k, R in faces.items():
    d = ray @ R.T
    if len(sys.argv) > 4:   # a calibrated lens: fx fy cx cy k1..k4 (OPENCV_FISHEYE); the flat view looks down the ray of the disc's middle
        L = list(map(float, sys.argv[4].split(","))); a = np.array([(cx-L[2])/L[0], (cy-L[3])/L[1]]); t0 = np.hypot(*a)
        ax = np.array([-a[1], a[0], 0.0]) / max(t0, 1e-12); K = np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]])
        Ra = np.eye(3) + np.sin(t0)*K + (1-np.cos(t0))*K@K; d = d @ Ra.T
        th = np.arctan2(np.hypot(d[...,0], d[...,1]), d[...,2]); ph = np.arctan2(d[...,1], d[...,0]); td = th*(1 + L[4]*th**2 + L[5]*th**4 + L[6]*th**6 + L[7]*th**8)
        maps[k] = ((L[2] + L[0]*td*np.cos(ph)).astype(np.float32), (L[3] + L[1]*td*np.sin(ph)).astype(np.float32))
        continue
    th = np.arctan2(np.hypot(d[...,0], d[...,1]), d[...,2]); ph = np.arctan2(d[...,1], d[...,0])
    maps[k] = ((cx + fl*th*np.cos(ph)).astype(np.float32), (cy + fl*th*np.sin(ph)).astype(np.float32))
shutil.copytree(os.path.join(run, "colmap"), os.path.join(out, "colmap"), dirs_exist_ok=True)
sp = os.path.join(out, "colmap", "sparse", "0"); rows = [l.split() for l in open(os.path.join(sp, "images.txt")) if l.strip() and not l.startswith("#")]; rows = [p for p in rows if len(p) == 10]
n = len(rows)
with open(os.path.join(sp, "cameras.txt"), "a") as cf, open(os.path.join(sp, "images.txt"), "a") as imf:
    for i, p in enumerate(rows):
        R = F.qR(list(map(float, p[1:5]))); tv = np.array(list(map(float, p[5:8])))
        im = cv2.imdecode(np.fromfile(src[i], dtype=np.uint8), cv2.IMREAD_COLOR)
        for j, (k, T) in enumerate(faces.items()):
            idn = n + 1 + i*4 + j; Rs = T.T @ R; ts = T.T @ tv; name = "frame_%05d_%s.jpg" % (i, k)
            M = Rs; w = np.sqrt(max(0, 1 + M[0,0] + M[1,1] + M[2,2])) / 2; q = (w, (M[2,1]-M[1,2])/(4*w), (M[0,2]-M[2,0])/(4*w), (M[1,0]-M[0,1])/(4*w))
            cf.write("%d OPENCV %d %d %.6f %.6f %.3f %.3f 0 0 0 0\n" % (idn, side, side, f, f, side/2, side/2))
            imf.write("%d %.9f %.9f %.9f %.9f %.9f %.9f %.9f %d %s\n\n" % (idn, *q, *ts, idn, name))
            cv2.imencode(".jpg", cv2.remap(im, *maps[k], cv2.INTER_LINEAR), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(os.path.join(out, "colmap", "images", name))
print(n, "flat views and", 4*n, "side views of", side, "px in", out)
