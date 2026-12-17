# The same three viewpoints (front, side, top) for splats trained in different worlds:
# the viewpoints are set once among Spirula's cameras and carried into each run's world
# by the similarity that fits the run's camera centres to Spirula's.
import sys, os, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import fishscore as F
ref, run, out = sys.argv[1], sys.argv[2], sys.argv[3]
dist, elev, W, H, fov = float(sys.argv[4]), float(sys.argv[5]), 1000, 750, 45.0
a = F.ref(ref)
# what the cameras look at: the point nearest all their axes; up: against the photos' down
A = np.zeros((3,3)); bb = np.zeros(3); up = np.zeros(3)
for R, C in a.values():
    d = R[2]; P = np.eye(3) - np.outer(d, d); A += P; bb += P @ C; up -= R[1]
mid = np.linalg.solve(A, bb); up /= np.linalg.norm(up)
cen = np.array([C for _, C in a.values()]); far = np.median(np.linalg.norm(cen - mid, axis=1))
h0 = cen[0] - mid; h0 -= up * (h0 @ up); h0 /= np.linalg.norm(h0); h1 = np.cross(up, h0)
def look(eye, hint):
    z = mid - eye; z /= np.linalg.norm(z); x = np.cross(z, hint); x /= np.linalg.norm(x); y = np.cross(z, x)
    return np.stack([x, y, z]), eye                      # world-to-camera rows, centre
e = np.radians(elev)
views = {"1front": look(mid + dist*far*(np.cos(e)*h0 + np.sin(e)*up), up), "2side": look(mid + dist*far*(np.cos(e)*h1 + np.sin(e)*up), up), "3top": look(mid + dist*far*up, h0), "4room": look(mid + 5.5*far*(np.cos(np.radians(35))*h0 + np.sin(np.radians(35))*up), up)}
# the run's world
b = a if run == "ref" else F.ours(run); k = sorted(set(a) & set(b)); X = np.array([a[i][1] for i in k]); Y = np.array([b[i][1] for i in k])
mx, my = X.mean(0), Y.mean(0); U, Sg, Vt = np.linalg.svd((Y-my).T @ (X-mx)); D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
R = Vt.T @ D @ U.T; s = np.trace(np.diag(Sg) @ D) / ((Y-my)**2).sum(); t = mx - s * R @ my   # spirula = s R run + t
def quat(M):
    w = np.sqrt(max(0, 1 + M[0,0] + M[1,1] + M[2,2])) / 2
    if w > 1e-6: return w, (M[2,1]-M[1,2])/(4*w), (M[0,2]-M[2,0])/(4*w), (M[1,0]-M[0,1])/(4*w)
    i = int(np.argmax(np.diag(M))); j, l = (i+1) % 3, (i+2) % 3; r = np.sqrt(1 + M[i,i] - M[j,j] - M[l,l]); q = [0.0]*4
    q[0] = (M[l,j]-M[j,l])/(2*r); q[1+i] = r/2; q[1+j] = (M[j,i]+M[i,j])/(2*r); q[1+l] = (M[l,i]+M[i,l])/(2*r); return q
os.makedirs(os.path.join(out, "sparse", "0"), exist_ok=True); os.makedirs(os.path.join(out, "images"), exist_ok=True)
f = W / 2 / np.tan(np.radians(fov / 2))
with open(os.path.join(out, "sparse", "0", "cameras.txt"), "w") as c, open(os.path.join(out, "sparse", "0", "images.txt"), "w") as im:
    for n, (name, (Rw, eye)) in enumerate(sorted(views.items()), 1):
        Rr = Rw @ R; Cr = R.T @ (eye - t) / s; tr = -Rr @ Cr
        c.write("%d PINHOLE %d %d %.6f %.6f %.1f %.1f\n" % (n, W, H, f, f, W/2, H/2))
        im.write("%d %s %.9f %.9f %.9f %d %s.jpg\n0 0 -1\n" % (n, " ".join("%.9f" % v for v in quat(Rr)), tr[0], tr[1], tr[2], n, name))
        cv2.imwrite(os.path.join(out, "images", name + ".jpg"), np.zeros((H, W, 3), np.uint8))
open(os.path.join(out, "sparse", "0", "points3D.txt"), "w").write("1 0 0 0 128 128 128 0.5 1 0 2 0\n")
print("viewpoints written for", run, "; the cameras stand %.2f from what they look at" % far)
