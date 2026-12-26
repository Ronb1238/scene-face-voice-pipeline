"""Step 1: find every face in every photo and measure it.

For each face: position, detector confidence, head angle (yaw/pitch/roll), size,
sharpness, brightness, estimated age/sex, and an identity fingerprint (ArcFace).
Saves face crops for step 2 and a faces.json with all measurements.
Originals are only read, never changed.
"""
import json, os, sys
import cv2, numpy as np
from PIL import Image, ImageOps
from insightface.app import FaceAnalysis

sys.stdout.reconfigure(encoding="utf-8")
PROJECT = os.environ.get("PROJECT_DIR", os.getcwd())
SRC = os.path.join(PROJECT, "Photo Files")
OUT = os.path.join(PROJECT, "Photo Sorting", "_work")
os.makedirs(OUT + r"\crops", exist_ok=True)

app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(640, 640), det_thresh=0.35)

files = sorted(os.path.join(d, f) for d, _, fs in os.walk(SRC) for f in fs
               if f.lower().endswith((".jpg", ".jpeg", ".png", ".heic", ".webp")))
faces = []
for n, path in enumerate(files):
    try:
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    except Exception as e:
        print("cannot open", path, e); continue
    W, H = im.size
    s = min(1.0, 2400 / max(W, H))                 # detect on a <=2400 px copy
    small = im.resize((round(W * s), round(H * s))) if s < 1 else im
    bgr = cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2BGR)
    found = app.get(bgr)
    full_gray = None
    for k, f in enumerate(found):
        x1, y1, x2, y2 = (f.bbox / s).tolist()
        w, h = x2 - x1, y2 - y1
        # crop of the face box in full resolution, for sharpness/brightness
        if full_gray is None:
            full_gray = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY)
        fx1, fy1 = max(0, int(x1)), max(0, int(y1))
        fx2, fy2 = min(W, int(x2)), min(H, int(y2))
        g = full_gray[fy1:fy2, fx1:fx2]
        if g.size == 0:
            continue
        g256 = cv2.resize(g, (256, 256), interpolation=cv2.INTER_AREA)
        sharp = float(cv2.Laplacian(g256, cv2.CV_64F).var())
        bright = float(g256.mean()); contrast = float(g256.std())
        # padded crop (1.8x the box) for viewing and for step 2
        cx, cy, r = (x1 + x2) / 2, (y1 + y2) / 2, max(w, h) * 0.9
        crop = im.crop((int(cx - r), int(cy - r), int(cx + r), int(cy + r))).resize((384, 384))
        cid = f"{n:04d}_{k}"
        crop.save(OUT + rf"\crops\{cid}.jpg", quality=92)
        pitch, yaw, roll = (f.pose.tolist() if getattr(f, "pose", None) is not None else [0, 0, 0])
        faces.append(dict(id=cid, file=path, W=W, H=H, bbox=[x1, y1, x2, y2], size=float(min(w, h)),
                          det=float(f.det_score), yaw=float(yaw), pitch=float(pitch), roll=float(roll),
                          sharp=sharp, bright=bright, contrast=contrast,
                          age=int(getattr(f, "age", -1) or -1), sex=str(getattr(f, "sex", "?")),
                          emb=(f.normed_embedding.astype(float)).tolist()))
    print(f"{n + 1}/{len(files)}  {len(found)} face(s)  {os.path.basename(path)}", flush=True)

json.dump(dict(files=files, faces=faces), open(OUT + r"\faces.json", "w", encoding="utf-8"), ensure_ascii=False)
print(f"done: {len(files)} photos, {len(faces)} faces")
