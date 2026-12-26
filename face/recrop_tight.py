"""Re-crop saved training faces tightly around the target only, and drop unusable ones.
Reads root/faces/*.jpg (+ root/picked.csv), writes root/tight/faces/*.jpg and root/tight/picked.csv.
Drops: no clear face near the centre, not the target, too small, too dark, too blurry.
Usage (face-env): recrop_tight.py root photos_dir"""
import os, sys, csv, glob, cv2, numpy as np
from insightface.app import FaceAnalysis
sys.stdout.reconfigure(encoding="utf-8")
root, photos = sys.argv[1:3]
out = os.path.join(root, "tight", "faces"); os.makedirs(out, exist_ok=True)
app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"], allowed_modules=["detection", "recognition"])
app.prepare(ctx_id=-1, det_size=(640, 640), det_thresh=0.3)
def unit(v): return v / np.linalg.norm(v)
refs = []
for p in glob.glob(os.path.join(photos, "*.jpg")):
    fs = app.get(cv2.imread(p))
    if fs: refs.append(max(fs, key=lambda f: f.bbox[2] - f.bbox[0]).normed_embedding)
ref = unit(np.mean(refs, 0))
meta = {r["file"]: r for r in csv.DictReader(open(os.path.join(root, "picked.csv")))}
kept, why = [], {"noface": 0, "wrong_person": 0, "small": 0, "dark": 0, "blurry": 0}
for p in sorted(glob.glob(os.path.join(root, "faces", "*.jpg"))):
    im = cv2.imread(p); H, W = im.shape[:2]; c = np.array([W / 2, H / 2])
    fs = [f for f in app.get(im) if np.linalg.norm((f.bbox[:2] + f.bbox[2:]) / 2 - c) < 0.3 * W]
    if not fs: why["noface"] += 1; continue
    f = max(fs, key=lambda f: f.bbox[2] - f.bbox[0]); x1, y1, x2, y2 = f.bbox
    side = max(x2 - x1, y2 - y1)
    if side < 110: why["small"] += 1; continue
    if float(f.normed_embedding @ ref) < 0.30: why["wrong_person"] += 1; continue
    face = cv2.cvtColor(im[int(max(y1, 0)):int(y2), int(max(x1, 0)):int(x2)], cv2.COLOR_BGR2GRAY)
    if face.mean() < 40: why["dark"] += 1; continue
    sharp = cv2.Laplacian(cv2.resize(face, (160, 160)), cv2.CV_64F).var()
    if sharp < 25: why["blurry"] += 1; continue
    half = side * 0.7; cx, cy = (x1 + x2) / 2, (y1 + y2) / 2       # tight square: face + 40%
    crop = im[int(max(cy - half, 0)):int(min(cy + half, H)), int(max(cx - half, 0)):int(min(cx + half, W))]
    name = os.path.basename(p); cv2.imwrite(os.path.join(out, name), crop, [cv2.IMWRITE_JPEG_QUALITY, 97])
    r = dict(meta.get(name, {"file": name, "yaw": 0})); r["sharp"] = round(float(sharp), 1); kept.append(r)
with open(os.path.join(root, "tight", "picked.csv"), "w", newline="") as fh:
    keys = list(kept[0].keys()) if kept else ["file"]
    w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(kept)
print("kept", len(kept), "dropped", why)
