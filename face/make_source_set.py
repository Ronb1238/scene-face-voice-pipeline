"""Build a FaceFusion source folder: the target's existing photos + the best no-glasses video faces,
spread over head angles (sharpest first in each 20-degree bin).
Usage: make_source_set.py train_faces_dir photos_dir out_dir [per_bin]"""
import os, sys, csv, shutil, glob
root, photos, out = sys.argv[1:4]; PER = int(sys.argv[4]) if len(sys.argv) > 4 else 6
os.makedirs(out, exist_ok=True)
for p in glob.glob(os.path.join(photos, "*.jpg")): shutil.copy2(p, out)
have = set(os.listdir(os.path.join(root, "faces")))
rows = [r for r in csv.DictReader(open(os.path.join(root, "picked.csv"))) if r["file"] in have]
bins = {}
for r in rows: bins.setdefault(int(float(r["yaw"])) // 20, []).append(r)
n = 0
for b, rs in sorted(bins.items()):
    rs.sort(key=lambda r: -float(r["sharp"]))
    for r in rs[:PER]:
        shutil.copy2(os.path.join(root, "faces", r["file"]), os.path.join(out, "video_" + r["file"])); n += 1
    print(f"yaw {b*20:+d}..{b*20+20:+d}: {min(len(rs), PER)} of {len(rs)}")
print(f"added {n} video faces + {len(glob.glob(os.path.join(photos, '*.jpg')))} photos -> {out}")
