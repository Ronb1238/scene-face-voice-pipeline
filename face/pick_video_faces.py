"""Pick good training faces of the target from videos.
Keeps only: the target (matched to his photos, then to his own best video faces), face >= MIN_SIZE px,
sharp, not blurry/motion, pitch not extreme, not a near-duplicate; then balances head angles.
Saves a square crop (face + margin) per kept face, plus picked.csv, all.csv and a preview sheet.
Usage: pick_video_faces.py videos_dir photos_dir out_dir [every_n_frames]"""
import os, sys, glob, csv, cv2, numpy as np
from insightface.app import FaceAnalysis
sys.stdout.reconfigure(encoding="utf-8")
vids_dir, photos_dir, out = sys.argv[1:4]
STEP = int(sys.argv[4]) if len(sys.argv) > 4 else 4
MIN_SIZE, MAX_PITCH, PER_BIN = 110, 35, 500       # per 10-degree yaw bin
os.makedirs(os.path.join(out, "faces"), exist_ok=True)
app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"],
                   allowed_modules=["detection", "recognition", "landmark_3d_68"])
app.prepare(ctx_id=-1, det_size=(640, 640))

def unit(v): return v / np.linalg.norm(v)
# reference: the target's photos
refs = []
for p in glob.glob(os.path.join(photos_dir, "*.jpg")):
    im = cv2.imread(p); fs = app.get(im) if im is not None else []
    if fs: refs.append(unit(max(fs, key=lambda f: (f.bbox[2] - f.bbox[0])).normed_embedding))
ref = unit(np.mean(refs, 0)); print("reference photos:", len(refs), flush=True)

from insightface.app.common import Face
def get_big_faces(img):
    """Like app.get, but only runs recognition/landmarks on faces big enough to keep."""
    bboxes, kpss = app.det_model.detect(img, max_num=0, metric="default")
    faces = []
    for k in range(bboxes.shape[0]):
        b = bboxes[k, :4]
        if min(b[2] - b[0], b[3] - b[1]) < MIN_SIZE: continue
        f = Face(bbox=b, kps=kpss[k] if kpss is not None else None, det_score=bboxes[k, 4])
        for name, model in app.models.items():
            if name != "detection": model.get(img, f)
        faces.append(f)
    return faces

def sharpness(img, f):
    x1, y1, x2, y2 = [int(v) for v in f.bbox]
    c = img[max(y1, 0):y2, max(x1, 0):x2]
    if c.size == 0: return 0.0
    c = cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), (160, 160))
    return float(cv2.Laplacian(c, cv2.CV_64F).var())

# pass 1: every face in every STEP-th frame (keep embeddings in memory, crops on disk later)
rows = []; embs = []
vids = sorted(p for p in glob.glob(os.path.join(vids_dir, "**", "*"), recursive=True)
              if p.lower().endswith((".mp4", ".mov", ".avi", ".mkv", ".m4v", ".3gp")))
cache_dir = os.path.join(out, "_cache"); os.makedirs(cache_dir, exist_ok=True)
import pickle
for vi, vp in enumerate(vids):
    cpath = os.path.join(cache_dir, f"v{vi}_step{STEP}.pkl")
    if os.path.exists(cpath):
        r0, e0 = pickle.load(open(cpath, "rb")); rows += r0; embs += e0
        print(f"[{vi+1}/{len(vids)}] cached", flush=True); continue
    start_rows = len(rows)
    cap = cv2.VideoCapture(vp); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); i = 0
    vstep = STEP * 2 if n > 10000 else STEP          # long videos: sample less densely
    print(f"[{vi+1}/{len(vids)}] {os.path.basename(vp)} ({n} frames)", flush=True)
    while True:
        ok = cap.grab()
        if not ok: break
        if i % vstep == 0:
            ok, img = cap.retrieve()
            if ok:
                for f in get_big_faces(img):
                    size = min(f.bbox[2] - f.bbox[0], f.bbox[3] - f.bbox[1])
                    pitch, yaw, roll = (f.pose if f.pose is not None else (0, 0, 0))
                    rows.append(dict(video=vi, frame=i, x1=f.bbox[0], y1=f.bbox[1], x2=f.bbox[2], y2=f.bbox[3],
                                     size=size, det=float(f.det_score), pitch=float(pitch), yaw=float(yaw),
                                     roll=float(roll), sharp=sharpness(img, f), sim=float(f.normed_embedding @ ref)))
                    embs.append(f.normed_embedding)
        if i % 3000 == 0: print(f"  frame {i}/{n}  faces so far {len(rows)}", flush=True)
        i += 1
    pickle.dump((rows[start_rows:], embs[start_rows:]), open(cpath, "wb"))
embs = np.array(embs)

# identity, stage 2: re-score against the target's own clearest video faces (fixes the age and lighting gap to photos)
sim0 = np.array([r["sim"] for r in rows])
core = (sim0 > 0.45) & np.array([r["size"] >= 150 and abs(r["yaw"]) < 25 for r in rows])
ref2 = unit(embs[core].mean(0)) if core.sum() >= 20 else ref
for r, e in zip(rows, embs): r["sim2"] = float(e @ ref2)
print("faces seen:", len(rows), " confident the target core:", int(core.sum()), flush=True)

# quality filters; side views get a lower identity bar (embeddings are weaker on profiles)
sharp_floor = {}
for vi in range(len(vids)):
    s = [r["sharp"] for r in rows if r["video"] == vi and r["sim2"] > 0.4]
    sharp_floor[vi] = np.percentile(s, 25) if len(s) > 10 else 0
def is_target(r): return r["sim2"] > (0.40 if abs(r["yaw"]) < 40 else 0.30)
cand = [r for r in rows if is_target(r) and r["size"] >= MIN_SIZE and r["det"] > 0.6
        and abs(r["pitch"]) < MAX_PITCH and r["sharp"] >= sharp_floor[r["video"]]]
print("pass identity+quality:", len(cand), flush=True)

# drop near-duplicates: same video, within 1.5 s and pose within 6 degrees of a kept face
cand.sort(key=lambda r: (r["video"], r["frame"])); kept = []
for r in cand:
    dup = any(k["video"] == r["video"] and r["frame"] - k["frame"] < 45 and
              abs(k["yaw"] - r["yaw"]) < 6 and abs(k["pitch"] - r["pitch"]) < 6 for k in kept[-30:])
    if not dup: kept.append(r)
# balance yaw: cap each 10-degree bin, keeping the sharpest
bins = {}
for r in kept: bins.setdefault(int(np.clip(r["yaw"], -89, 89) // 10), []).append(r)
picked = []
for b, rs in sorted(bins.items()):
    rs.sort(key=lambda r: -r["sharp"]); picked += rs[:PER_BIN]
print("after de-dup:", len(kept), " picked:", len(picked), flush=True)
print("yaw bins (deg: count):", {b * 10: min(len(rs), PER_BIN) for b, rs in sorted(bins.items())}, flush=True)

# save crops (face box x2.2, square, no upscaling)
picked.sort(key=lambda r: (r["video"], r["frame"]))
by_vid = {}
for r in picked: by_vid.setdefault(r["video"], []).append(r)
for vi, rs in by_vid.items():
    cap = cv2.VideoCapture(vids[vi]); want = {r["frame"]: [] for r in rs}
    for r in rs: want[r["frame"]].append(r)
    i = 0; last = max(want)
    while i <= last:
        ok = cap.grab()
        if not ok: break
        if i in want:
            img = cap.retrieve()[1]; H, W = img.shape[:2]
            for r in want[i]:
                cx, cy = (r["x1"] + r["x2"]) / 2, (r["y1"] + r["y2"]) / 2
                half = max(r["x2"] - r["x1"], r["y2"] - r["y1"]) * 1.1
                x0, y0 = int(max(cx - half, 0)), int(max(cy - half, 0))
                crop = img[y0:int(min(cy + half, H)), x0:int(min(cx + half, W))]
                r["file"] = f"v{vi}_f{i:06d}_yaw{int(r['yaw']):+03d}.jpg"
                cv2.imwrite(os.path.join(out, "faces", r["file"]), crop, [cv2.IMWRITE_JPEG_QUALITY, 97])
        i += 1

keys = ["video", "frame", "size", "det", "pitch", "yaw", "roll", "sharp", "sim", "sim2"]
with open(os.path.join(out, "all.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(keys)
    for r in rows: w.writerow([round(r[k], 3) if isinstance(r[k], float) else r[k] for k in keys])
with open(os.path.join(out, "picked.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["file"] + keys)
    for r in picked: w.writerow([r.get("file", "")] + [round(r[k], 3) if isinstance(r[k], float) else r[k] for k in keys])
with open(os.path.join(out, "videos.txt"), "w", encoding="utf-8") as fh:
    for vi, vp in enumerate(vids): fh.write(f"v{vi}  {vp}\n")

# preview: 8 faces from each yaw bin, sorted left-to-right by angle
tiles = []
for b, rs in sorted(bins.items()):
    rs = [r for r in rs[:PER_BIN] if "file" in r]
    for r in rs[:: max(1, len(rs) // 8)][:8]:
        t = cv2.imread(os.path.join(out, "faces", r["file"]))
        t = cv2.resize(t, (128, 128)); cv2.putText(t, f"{int(r['yaw'])}", (4, 16), 0, 0.5, (0, 255, 255), 1)
        tiles.append(t)
if tiles:
    cols = 12; tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    sheet = np.vstack([np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)])
    cv2.imwrite(os.path.join(out, "preview.jpg"), sheet)
print("DONE", len(picked), "faces saved to", os.path.join(out, "faces"))
