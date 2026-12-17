# COLMAP's features, matches and bundle adjustment on a vloopmap output.
#   colmap_race.py <vloopmap out dir> <work dir> [scratch]
# Default: vloopmap's cameras are the start (triangulate COLMAP's matches with them, then adjust).
# "scratch": COLMAP's own mapper, nothing taken from vloopmap but the photos.
# Writes <work>/out in vloopmap's layout so tools/pose_score.py reads it.
import sys, os, subprocess, time, sqlite3, shutil
src, work = sys.argv[1], sys.argv[2]; scratch = len(sys.argv) > 3
C = r"C:\COLMAP\bin\colmap.exe"; sp = os.path.join(src, "colmap", "sparse", "0"); imgs = os.path.join(src, "colmap", "images")
shutil.rmtree(work, ignore_errors=True)
for d in ("in", "tri", "ba", "map", os.path.join("out", "colmap", "sparse", "0")): os.makedirs(os.path.join(work, d))
db = os.path.join(work, "db.db"); log = open(os.path.join(work, "log.txt"), "w"); times = {}
def run(name, *a):
    t = time.time(); r = subprocess.run([C, *a], stdout=log, stderr=subprocess.STDOUT); times[name] = time.time() - t
    if r.returncode: raise SystemExit("colmap %s failed: see %s" % (a[0], log.name))
cam = [l.split() for l in open(os.path.join(sp, "cameras.txt")) if l[0] != "#" and l.strip()][0]
p = [float(v) for v in cam[4:]] + [0.0] * 8; params = p[:4] + p[4:6] + [0.0, 0.0]      # one lens: OPENCV fx fy cx cy k1 k2 p1 p2
run("features", "feature_extractor", "--database_path", db, "--image_path", imgs, "--ImageReader.single_camera", "1",
    "--ImageReader.camera_model", "OPENCV", "--ImageReader.camera_params", ",".join("%.8f" % v for v in params))
run("matching", "exhaustive_matcher", "--database_path", db)
if scratch:
    run("mapper", "mapper", "--database_path", db, "--image_path", imgs, "--output_path", os.path.join(work, "map"))
    model = os.path.join(work, "map", "0")
else:
    ids = dict(sqlite3.connect(db).execute("select name, image_id from images").fetchall())
    with open(os.path.join(work, "in", "cameras.txt"), "w") as f: f.write("1 OPENCV %s %s %s\n" % (cam[2], cam[3], " ".join("%.8f" % v for v in params)))
    with open(os.path.join(work, "in", "images.txt"), "w") as f:
        for l in open(os.path.join(sp, "images.txt")):
            a = l.split()
            if l[0] != "#" and len(a) >= 10: f.write("%d %s 1 %s\n\n" % (ids[a[9]], " ".join(a[1:8]), a[9]))
    open(os.path.join(work, "in", "points3D.txt"), "w").close()
    run("triangulation", "point_triangulator", "--database_path", db, "--image_path", imgs, "--input_path", os.path.join(work, "in"), "--output_path", os.path.join(work, "tri"))
    run("adjustment", "bundle_adjuster", "--input_path", os.path.join(work, "tri"), "--output_path", os.path.join(work, "ba"), "--BundleAdjustment.refine_principal_point", "1")
    model = os.path.join(work, "ba")
o = os.path.join(work, "out", "colmap", "sparse", "0")
run("convert", "model_converter", "--input_path", model, "--output_path", o, "--output_type", "TXT")
# pose_score.py pairs images.txt with frames.txt by position: put the images in name order.
rows = [l for l in open(os.path.join(o, "images.txt")) if l[0] != "#"][0::2]      # a line for the image, then one for its keypoints
rows.sort(key=lambda l: l.split()[9])
names = [l.split()[9] for l in rows]; frames = [x.strip() for x in open(os.path.join(src, "frames.txt")) if x.strip()]
all_names = sorted(l.split()[9] for l in open(os.path.join(sp, "images.txt")) if l[0] != "#" and len(l.split()) >= 10)
with open(os.path.join(o, "images.txt"), "w") as f: f.writelines(l.rstrip("\n") + "\n\n" for l in rows)
with open(os.path.join(work, "out", "frames.txt"), "w") as f: f.writelines(frames[all_names.index(n)] + "\n" for n in names)
npts = sum(1 for l in open(os.path.join(o, "points3D.txt")) if l[0] != "#")
print("colmap: %d of %d photos placed, %d points; seconds: %s; total %.1f" % (len(names), len(all_names), npts, ", ".join("%s %.1f" % kv for kv in times.items() if kv[0] != "convert"), sum(times.values())))
print(open(os.path.join(o, "cameras.txt")).read().strip().splitlines()[-1])
