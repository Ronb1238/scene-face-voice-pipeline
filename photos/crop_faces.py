"""Cut a tight, full-resolution crop of the target's face (only his) from chosen sorted photos.
Usage: crop_faces.py out_dir 212 228 138 ...   (photo numbers from the sorter)"""
import csv, json, os, sys
from PIL import Image, ImageOps
ROOT = os.path.join(os.environ.get("PROJECT_DIR", os.getcwd()), "Photo Sorting")
faces = {f["id"]: f for f in json.load(open(ROOT + r"\_work\faces.json", encoding="utf-8"))["faces"]}
rows = {r["photo"][:3]: r for r in csv.DictReader(open(ROOT + r"\report.csv", encoding="utf-8-sig"))}
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
for n in sys.argv[2:]:
    r = rows[n.zfill(3)]; f = faces[r["face_id"]]
    im = ImageOps.exif_transpose(Image.open(r["original"])).convert("RGB")
    from PIL import ImageDraw
    dr = ImageDraw.Draw(im)
    for g in faces.values():                 # grey out everyone else's face in this photo
        if g["file"] == r["original"] and g["id"] != f["id"]:
            dr.rectangle([int(v) for v in g["bbox"]], fill=(128, 128, 128))
    x1, y1, x2, y2 = f["bbox"]; cx, cy = (x1 + x2) / 2, (y1 + y2) / 2; s = max(x2 - x1, y2 - y1) * 1.0
    im.crop((int(cx - s), int(cy - s * 1.05), int(cx + s), int(cy + s * 0.95))).save(os.path.join(out, f"target_{n.zfill(3)}.jpg"), quality=95)
    print("cropped", n)
