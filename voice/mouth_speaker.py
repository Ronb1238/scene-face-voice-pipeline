"""Who is talking? Check whether the chosen character's lips move during each piece of speech.
He is found as the face where the swapped video differs from the original (no face recognition = fast).
Only frames inside speech are looked at, every 2nd frame.
Usage (face-env): mouth_speaker.py original.mp4 swapped.mp4 chunks.csv out.csv"""
import sys, csv, cv2, numpy as np
from insightface.app import FaceAnalysis
sys.stdout.reconfigure(encoding="utf-8")
orig_p, swap_p, chunks_p, out_p = sys.argv[1:5]
app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"], allowed_modules=["detection", "landmark_3d_68"])
app.prepare(ctx_id=-1, det_size=(640, 640))
chunks = [(float(r["start"]), float(r["end"]), float(r["voice_score"])) for r in csv.DictReader(open(chunks_p, encoding="utf-8"))]
co, cs = cv2.VideoCapture(orig_p), cv2.VideoCapture(swap_p)
fps = co.get(cv2.CAP_PROP_FPS)
def openness(f):
    l = f.landmark_3d_68[:, :2]
    return float(np.linalg.norm(l[66] - l[62]) / (np.linalg.norm(l[8] - l[27]) + 1e-6))
def him_point(fo, fs):
    d = cv2.absdiff(cv2.GaussianBlur(fo, (5, 5), 0), cv2.GaussianBlur(fs, (5, 5), 0)).max(2) > 12
    d = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(d)
    return None if len(xs) < 20 else (np.median(xs), np.median(ys))
want = {}   # frame -> chunk index
for k, (a, b, _) in enumerate(chunks):
    for i in range(int(a * fps), int(b * fps) + 1, 2): want[i] = k
last = max(want); data = {k: [] for k in range(len(chunks))}
i = 0
while i <= last:
    ok, fo = co.read(); ok2, fs = cs.read()
    if not ok: break
    if i in want:
        faces = app.get(fo); p = him_point(fo, fs) if ok2 else None
        hi = None
        if p is not None:
            for j, f in enumerate(faces):
                x1, y1, x2, y2 = f.bbox
                if x1 <= p[0] <= x2 and y1 <= p[1] <= y2: hi = j
        data[want[i]].append([(f.bbox.tolist(), openness(f), j == hi) for j, f in enumerate(faces)])
    if i % 500 == 0: print(f"frame {i}", flush=True)
    i += 1

def track_motion(frames):
    """Group the non-him faces into tracks by position; return each track's lip-movement (std of openness)."""
    tracks = []
    for fr in frames:
        for box, o, is_him in fr:
            if is_him: continue
            c = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2); w = box[2] - box[0]
            t = next((t for t in tracks if abs(t["c"][0] - c[0]) < w and abs(t["c"][1] - c[1]) < w), None)
            if t is None: t = {"c": c, "o": []}; tracks.append(t)
            t["c"] = c; t["o"].append(o)
    return [float(np.std(t["o"])) for t in tracks if len(t["o"]) >= 3]

with open(out_p, "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh); w.writerow(["start", "end", "voice_score", "frames", "him_seen", "him_lips", "others_lips_max", "faces"])
    for k, (a, b, vs) in enumerate(chunks):
        fr = data[k]
        ho = [o for f in fr for _, o, h in f if h]
        oth = track_motion(fr)
        w.writerow([a, b, vs, len(fr), round(len(ho) / max(1, len(fr)), 2),
                    round(float(np.std(ho)), 4) if len(ho) >= 3 else "", round(max(oth), 4) if oth else "",
                    round(float(np.mean([len(f) for f in fr])), 1) if fr else 0])
print("done", out_p)
