"""Blend a swapped face back into the original film so it does not shake or look pasted on.
Shots and face places come from actor.pkl (track_link.py), so nothing is averaged across a cut.
 1. Less jitter: the swap's difference from the original is averaged with the 2 frames before and after, each moved along
    with the real head motion (optical flow), so wobble cancels but motion stays. Turning the swap off and on as the head
    turns away fades over 6 frames, with a gap between the off and on angles so it does not flicker.
 2. Far faces blend in: the swapped face gets the shot's colour, softness and grain, and softer edges.
Usage: assemble.py original.mp4 actor.pkl out_video_only.mp4 raw_dir [fallback_raw_dir ...]"""
import os, sys, glob, subprocess, collections, cv2, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
import pickle
orig, actf, out = sys.argv[1:4]; raws = sys.argv[4:]; ACT = pickle.load(open(actf, "rb")); yawf = "none"
YAW_OFF, YAW_ON = 86, 78          # turn swap off above 86 deg (near full profile), back on only below 78 deg
FADE = 6                          # frames to fade in/out
R = 2; BASE = {-2: 1, -1: 2, 0: 4, 1: 2, 2: 1}   # temporal smoothing weights
FF = "ffmpeg"
GATE = []
_k = sorted(ACT["frames"])   # frame -> face box (gaps up to 13 frames filled, like ff_actor.py)
BOX = {i: ACT["frames"][i][1]["bbox"] for i in _k}
for _a, _b in zip(_k, _k[1:]):
    if 1 < _b - _a <= 13 and not any(_a < e <= _b for e in ACT["edges"]):
        for _i in range(_a + 1, _b): BOX[_i] = BOX[_a] + (BOX[_b] - BOX[_a]) * (_i - _a) / (_b - _a)
if os.environ.get("BOXES"): BOX = pickle.load(open(os.environ["BOXES"], "rb"))   # optional: a pickle with the face box of every swapped frame
# how much of the face is turned to us: eye distance / face height (about 0.9 = front, 0.1 = turned away)
def _vis(f): p = f["lm5"]; return float(np.linalg.norm(p[1] - p[0]) / (np.linalg.norm((p[0] + p[1]) / 2 - (p[3] + p[4]) / 2) + 1e-6))
_v = {i: _vis(ACT["frames"][i][1]) for i in _k}
VIS = {i: float(np.median([_v[j] for j in range(i - 3, i + 4) if j in _v and ACT["frames"][j][0] == ACT["frames"][i][0]])) for i in _k}
SIDE = tuple(map(int, os.environ["SIDE_FRAMES"].split("-"))) if os.environ.get("SIDE_FRAMES") else None   # frames where side views are swapped anyway
def turned(i):   # degrees for the on/off rule below: 90 = turned away (off), 80 = in between (keep as is), 30 = fine
    if os.environ.get("BOXES") or (SIDE and SIDE[0] <= i < SIDE[1]): return 30
    v = VIS.get(i); return None if v is None else 90 if v < 0.14 else 80 if v < 0.21 else 30
def shot_id(i): return int(np.searchsorted(ACT["edges"], i, "right"))
why = collections.Counter()
yaw = np.load(yawf) if yawf != "none" else np.zeros((0, 6), np.float32)
segs = []
for p in sorted(glob.glob(os.path.join(raws[0], "seg_*.mp4"))):
    a, b = map(int, os.path.basename(p)[4:-4].split("_")); segs.append((a, b, os.path.basename(p)))
if os.environ.get("ONLY_FRAMES"):   # quick test: "a-b" -> only that part, output starts at a
    A, B = map(int, os.environ["ONLY_FRAMES"].split("-")); segs = [s for s in segs if s[0] < B and s[1] > A]
cap = cv2.VideoCapture(orig); fps = cap.get(cv2.CAP_PROP_FPS); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
if os.environ.get("ONLY_FRAMES"): n = B
W, H = int(cap.get(3)), int(cap.get(4))

def seg_of(i): return next((s for s in segs if s[0] <= i < s[1]), None)
def readers(seg): return [cv2.VideoCapture(os.path.join(r, seg[2])) if os.path.exists(os.path.join(r, seg[2])) else None for r in raws]
def thr(c, full):     # "changed" threshold, from the brightness of the middle of the crop (the face itself)
    h, w = c.shape[:2]; m = float(c[int(h * .35):int(h * .65) + 1, int(w * .35):int(w * .65) + 1].mean())
    return float(np.clip(m / 100 * full, full * 0.28, full))
def change_box(f, g, i):
    if i not in BOX: return None
    x1, y1, x2, y2 = BOX[i]; w, h = x2 - x1, y2 - y1
    X1, Y1, X2, Y2 = int(max(0, x1 - 0.5 * w)), int(max(0, y1 - 0.5 * h)), int(min(W, x2 + 0.5 * w)), int(min(H, y2 + 0.5 * h))
    if X2 - X1 < 8 or Y2 - Y1 < 8: return None
    f, g = f[Y1:Y2, X1:X2], g[Y1:Y2, X1:X2]
    th = thr(f, 12)      # dark faces change by smaller amounts
    d = cv2.absdiff(cv2.GaussianBlur(f, (5, 5), 0), cv2.GaussianBlur(g, (5, 5), 0)).max(axis=2) > th
    d = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0   # ignore single-pixel encode noise
    ys, xs = np.nonzero(d)
    if len(xs) < 20: return None
    x1, x2 = np.percentile(xs, [3, 97]); y1, y2 = np.percentile(ys, [3, 97])
    return (float(np.median(xs)) + X1, float(np.median(ys)) + Y1, x1 + X1, y1 + Y1, x2 + X1, y2 + Y1)
def face_yaw(i, cx, cy):
    r = yaw[yaw[:, 0] == i]
    if len(r) == 0: return None
    inside = r[(r[:, 2] <= cx) & (cx <= r[:, 4]) & (r[:, 3] <= cy) & (cy <= r[:, 5])]
    if len(inside) == 0:
        c = np.stack([(r[:, 2] + r[:, 4]) / 2, (r[:, 3] + r[:, 5]) / 2], 1)
        inside = r[[np.argmin(((c - [cx, cy]) ** 2).sum(1))]]
    return abs(float(inside[0, 1]))

# ---- pass 1: which source, where, how turned ----
info = {}   # i -> (src index or -1, box, yaw)
cur = None
for i in range(n):
    ok, f = cap.read()
    if not ok: break
    seg = seg_of(i)
    if not seg: continue
    if cur is None or cur[0] != seg: cur = (seg, readers(seg))
    got = [rd.read() if rd is not None else (False, None) for rd in cur[1]]
    src, box = -1, None
    for k, (ok2, g) in enumerate(got):
        if ok2:
            box = change_box(f, g, i)
            if box: src = k; break
    if src < 0 and os.environ.get("KEEPON") and got[0][0] and i in BOX:      # soft faces: small changes still count, use the known face place
        bx = [float(v) for v in BOX[i]]; src, box = 0, ((bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2, *bx); why["kept"] += 1
    if src < 0: info[i] = (-1, None, None); why["nochange"] += 1; continue
    gate = next((x for a, b, x in GATE if a <= i < b), None)
    if gate is not None and box[0] < gate: info[i] = (-1, None, None); why["otherface"] += 1; continue
    why[f"src{src}"] += 1
    info[i] = (src, box, turned(i))
    if i % 500 == 0: print(f"check {i}/{n}", flush=True)

# from here on a "segment" is one shot, so fades and runs never cross a cut
chunks = segs; segs = [(a, b, "") for a, b in zip(ACT["edges"], ACT["edges"][1:])]
# turn gate with hysteresis, per segment
on = {}
for a, b, _ in segs:
    state = True
    for i in range(a, b):
        src, box, y = info.get(i, (-1, None, None))
        if src < 0: on[i] = False; continue
        if y is not None:
            if state and y > YAW_OFF: state = False
            elif not state and y < YAW_ON: state = True
        on[i] = state
        if not state: why["turned"] += 1
# drop short swapped runs, then fade
for a, b, _ in segs:
    i = a
    while i < b:
        if on.get(i):
            j = i
            while j < b and on.get(j): j += 1
            if j - i < 4:
                for k in range(i, j): on[k] = False
            i = j
        else: i += 1
alpha = {}
for a, b, _ in segs:
    offs = [i for i in range(a, b) if not on.get(i)]
    for i in range(a, b):
        if not on.get(i): continue
        d = min([abs(i - o) for o in offs], default=999)
        alpha[i] = min(1.0, d / FADE)

segs = chunks
# ---- pass 2: smooth, blend, write ----
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
def lapvar(x, m): return float(cv2.Laplacian(x, cv2.CV_32F)[m].var())
def adjust(fc, sc, core, h):
    """Make the swapped crop sc look like it was filmed with the original fc: colour, softness, grain."""
    if core.sum() < 30: return sc
    small = h < 140
    c = 0.7 if small else 0.35
    fl = cv2.cvtColor(fc.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    sl = cv2.cvtColor(np.clip(sc, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    for ch in range(3):
        mf, ms = fl[..., ch][core].mean(), sl[..., ch][core].mean()
        sf_, ss = fl[..., ch][core].std() + 1e-3, sl[..., ch][core].std() + 1e-3
        sl[..., ch] = (sl[..., ch] - ms) * (1 + c * (sf_ / ss - 1)) + ms + c * (mf - ms)
    sc = cv2.cvtColor(np.clip(sl, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
    gf = cv2.cvtColor(fc.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    vf = lapvar(gf, core)
    for sig in (0, 0.6, 0.9, 1.3, 1.8, 2.5):
        t = cv2.GaussianBlur(sc, (0, 0), sig) if sig else sc
        if lapvar(cv2.cvtColor(np.clip(t, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32), core) <= vf * 1.15: break
    sc = t
    nf = float((gf - cv2.medianBlur(fc.astype(np.uint8), 3).mean(2))[core].std())
    gs = cv2.cvtColor(np.clip(sc, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    ns = float((gs - cv2.medianBlur(np.clip(sc, 0, 255).astype(np.uint8), 3).mean(2))[core].std())
    if nf > ns: sc = sc + np.random.normal(0, np.sqrt(nf ** 2 - ns ** 2) * 0.8, sc.shape[:2])[..., None]
    return sc

def process(buf, mid):
    i, f, g, seg = buf[mid]
    a = alpha.get(i, 0.0)
    if g is None or a <= 0: return f
    box = info[i][1]
    bw, bh = max(box[4] - box[2], 48), max(box[5] - box[3], 48)
    cx, cy = (box[2] + box[4]) / 2, (box[3] + box[5]) / 2
    box = (box[0], box[1], cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
    x1 = int(max(0, box[2] - 0.35 * bw)); x2 = int(min(W, box[4] + 0.35 * bw))
    y1 = int(max(0, box[3] - 0.35 * bh)); y2 = int(min(H, box[5] + 0.35 * bh))
    fc = f[y1:y2, x1:x2].astype(np.float32); D = g[y1:y2, x1:x2].astype(np.float32) - fc
    gi = cv2.cvtColor(f[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    acc = D * BASE[0]; wsum = np.full(D.shape[:2], BASE[0], np.float32)
    hh, ww = D.shape[:2]; gx, gy = np.meshgrid(np.arange(ww, dtype=np.float32), np.arange(hh, dtype=np.float32))
    for k, rec in enumerate(buf):
        off = k - mid
        if off == 0 or abs(off) > R: continue
        j, fj, gj, segj = rec
        if gj is None or segj != seg or alpha.get(j, 0) <= 0: continue
        gjg = cv2.cvtColor(fj[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        try: fl = dis.calc(gi, gjg, None)
        except cv2.error: continue
        Dj = gj[y1:y2, x1:x2].astype(np.float32) - fj[y1:y2, x1:x2].astype(np.float32)
        wD = cv2.remap(Dj, gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        diff = np.abs(wD - D).mean(2)
        wt = BASE[off] * np.exp(-diff / 45.0)       # ignore a neighbour where it disagrees a lot (e.g. hand passing)
        acc += wD * wt[..., None]; wsum += wt
    Ds = acc / wsum[..., None]
    mag = cv2.GaussianBlur(np.abs(Ds).max(2), (0, 0), 2)
    region = (mag > thr(fc, float(os.environ.get("REG", "6")))).astype(np.uint8)
    core = cv2.erode(region, np.ones((5, 5), np.uint8)).astype(bool)
    sc = adjust(fc, fc + Ds, core, bh)
    feather = max(2.0, 0.05 * bh)
    m = cv2.GaussianBlur(cv2.erode(region, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), feather)
    m = np.minimum(m * 1.6, 1.0)
    outc = fc + (a * m)[..., None] * (sc - fc)
    o = f.copy(); o[y1:y2, x1:x2] = np.clip(outc, 0, 255).astype(np.uint8)
    return o

cap = cv2.VideoCapture(orig); cur = None
enc = subprocess.Popen([FF, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", f"{fps}",
                        "-i", "-", "-c:v", "libx264", "-crf", "14", "-preset", "slow", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
buf = collections.deque(); written = 0
for i in range(n):
    ok, f = cap.read()
    if not ok: break
    if os.environ.get("ONLY_FRAMES") and i < A: continue
    seg = seg_of(i); g = None
    if seg:
        if cur is None or cur[0] != seg: cur = (seg, readers(seg))
        got = [rd.read() if rd is not None else (False, None) for rd in cur[1]]
        src = info.get(i, (-1,))[0]
        if src >= 0 and got[src][0]: g = got[src][1]
    buf.append((i, f, g, (seg, shot_id(i))))
    if len(buf) == 2 * R + 1:
        if written == 0:
            for k in range(R): enc.stdin.write(process(list(buf), k).tobytes())
        enc.stdin.write(process(list(buf), R).tobytes()); written += 1; buf.popleft()
    if i % 500 == 0: print(f"write {i}/{n}", flush=True)
rest = list(buf)
for k in range(R, len(rest)):
    enc.stdin.write(process(rest, k).tobytes())
enc.stdin.close(); enc.wait()
print(dict(why))
print(f"done: swapped {sum(1 for v in alpha.values() if v > 0)} frames ({sum(1 for v in alpha.values() if 0 < v < 1)} of them fading)")
