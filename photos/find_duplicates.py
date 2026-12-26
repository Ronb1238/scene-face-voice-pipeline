"""List duplicate photos in Photo Files: exact copies (same bytes) and near-copies (same picture
re-saved/resized/rescanned, judged by a tiny-image fingerprint). Read-only: changes nothing."""
import hashlib, json, os, sys
import numpy as np
from PIL import Image, ImageOps

sys.stdout.reconfigure(encoding="utf-8")
PROJECT = os.environ.get("PROJECT_DIR", os.getcwd())
files = json.load(open(os.path.join(PROJECT, "Photo Sorting", "_work", "faces.json"), encoding="utf-8"))["files"]
num = {f: f"{i + 1:03d}" for i, f in enumerate(files)}
md5, fp = {}, []
ROOT = os.path.join(PROJECT, "Photo Files")
rel = lambda f: os.path.relpath(f, ROOT)
for f in files:
    md5.setdefault(hashlib.md5(open(f, "rb").read()).hexdigest(), []).append(f)
    g = np.asarray(ImageOps.exif_transpose(Image.open(f)).convert("L").resize((32, 32)), np.float32).ravel()
    g = (g - g.mean()) / (g.std() + 1e-6); fp.append(g / np.linalg.norm(g))
exact = [v for v in md5.values() if len(v) > 1]
print("EXACT COPIES (same file twice):")
for v in exact:
    print("  " + "  =  ".join(f"{num[f]} {rel(f)}" for f in v))
F = np.array(fp); S = F @ F.T
print("\nNEAR COPIES (same picture, different file), similarity >= 0.97:")
seen = set()
for i in range(len(files)):
    grp = [j for j in range(len(files)) if S[i, j] >= 0.97]
    if len(grp) > 1 and i not in seen:
        seen.update(grp)
        if md5 and all(hashlib.md5(open(files[j], 'rb').read()).hexdigest() == hashlib.md5(open(files[i], 'rb').read()).hexdigest() for j in grp):
            continue
        print("  " + "  ~  ".join(f"{num[files[j]]} {rel(files[j])}" for j in grp))
