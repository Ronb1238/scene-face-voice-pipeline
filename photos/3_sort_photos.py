"""Step 3: decide which face is the target in each photo, grade it for deepfake use, and COPY the photos
into graded folders (originals are never moved or changed).

Folders made in PROJECT_DIR\\Photo Sorting:
  1_best                 frontal, big, sharp, nothing covering the face, no glasses
  2_usable               usable, with small problems (listed in report.csv / contact sheet)
  3_not_usable           a serious problem (side view, tiny, blurry, mask, sunglasses, covered...)
  4_check_is_this_target    the program is not sure the face it picked is the target
  5_target_not_found        no face that looks like the target
Each folder also has contact_sheet_XX.jpg: the target's face from each photo with the reasons written under it.
"""
import csv, json, os, shutil, sys
import cv2, numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.join(os.environ.get("PROJECT_DIR", os.getcwd()), "Photo Sorting")
W = ROOT + r"\_work"
data = json.load(open(W + r"\faces.json", encoding="utf-8"))
tags = json.load(open(W + r"\tags.json"))
files, faces = data["files"], [f for f in data["faces"] if f["size"] >= 20]
E = np.array([f["emb"] for f in faces]); S = E @ E.T
photo = np.array([f["file"] for f in faces])

# --- who is the target: the face that recurs across the most photos, refined around its centre ---
other = photo[:, None] != photo[None, :]
recurs = ((S > 0.40) & other).sum(1)
c = E[int(np.argmax(recurs))]
for _ in range(5):
    sim = E @ c
    best = {}
    for i, s in enumerate(sim):                      # one face per photo
        if s > 0.38 and (photo[i] not in best or s > sim[best[photo[i]]]):
            best[photo[i]] = i
    c = E[list(best.values())].mean(0); c /= np.linalg.norm(c)
sim = E @ c

SURE, MAYBE = 0.40, 0.25
def grade(f, t):
    bad, minor = [], []
    if f["size"] < 64: bad.append("face too small")
    elif f["size"] < 128: minor.append("small face")
    ay, ap = abs(f["yaw"]), abs(f["pitch"])
    if ay > 60: bad.append("side view")
    elif ay > 25: minor.append("head turned")
    if ap > 35: bad.append("looking up/down")
    elif ap > 20: minor.append("head tilted up/down")
    if f["sharp"] < 12: bad.append("blurry")
    elif f["sharp"] < 35: minor.append("a bit soft")
    if f["bright"] < 35: bad.append("too dark")
    elif f["bright"] < 60: minor.append("dark")
    if f["bright"] > 225: bad.append("overexposed")
    if f["contrast"] < 18: minor.append("flat/washed out")
    if t.get("mask", 0) > 0.6: bad.append("face mask")
    if t.get("sunglasses", 0) > 0.6: bad.append("sunglasses")
    if t.get("covered", 0) > 0.95: bad.append("face covered")
    elif t.get("covered", 0) > 0.75: minor.append("maybe partly covered")
    if t.get("glasses", 0) > 0.6 and t.get("sunglasses", 0) <= 0.6: minor.append("glasses")
    if f["det"] < 0.55: minor.append("face hard to see")
    return ("3_not_usable" if bad else "2_usable" if minor else "1_best"), bad + minor

FOLDERS = ["1_best", "2_usable", "3_not_usable", "4_check_is_this_target", "5_target_not_found"]
for d in FOLDERS:   # these folders hold only copies made by this script, so a re-run starts them fresh
    shutil.rmtree(os.path.join(ROOT, d), ignore_errors=True)
    os.makedirs(os.path.join(ROOT, d))

import hashlib
rows, sheets, seen = [], {d: [] for d in FOLDERS}, {}
skipped = []
for n, path in enumerate(files):
    idx = [i for i in range(len(faces)) if faces[i]["file"] == path]
    name = f"{n + 1:03d}_{os.path.basename(path)}"
    h = hashlib.md5(open(path, "rb").read()).hexdigest()
    if h in seen:                                   # exact same file already sorted: skip this copy
        skipped.append((name, seen[h])); continue
    seen[h] = name
    if not idx or sim[max(idx, key=lambda i: sim[i])] < MAYBE:
        folder, reasons, f, s = "5_target_not_found", ["no face" if not idx else "no face like the target"], None, None
    else:
        i = max(idx, key=lambda i: sim[i]); f, s = faces[i], float(sim[i])
        folder, reasons = grade(f, tags.get(f["id"], {}))
        if s < SURE:
            reasons = [f"is this the target? ({s:.2f})", f"would be {folder[2:]}"] + reasons
            folder = "4_check_is_this_target"
    shutil.copy2(path, os.path.join(ROOT, folder, name))
    t = tags.get(f["id"], {}) if f else {}
    rows.append(dict(photo=name, folder=folder, reasons="; ".join(reasons), original=path, face_id=f["id"] if f else "",
                     target_match=round(s, 2) if f else "", others_in_photo=len(idx) - 1 if idx else 0,
                     face_px=round(f["size"]) if f else "", yaw=round(f["yaw"]) if f else "", pitch=round(f["pitch"]) if f else "",
                     sharp=round(f["sharp"]) if f else "", bright=round(f["bright"]) if f else "",
                     glasses=t.get("glasses", ""), sunglasses=t.get("sunglasses", ""), mask=t.get("mask", ""),
                     covered=t.get("covered", ""), est_age=f["age"] if f else ""))
    sheets[folder].append((name, f, reasons))

with open(ROOT + r"\report.csv", "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# --- contact sheets: the target's face crop + number + reasons, 6 x 5 per page ---
T, COLS, ROWS = 240, 6, 5
for folder, items in sheets.items():
    items = [it for it in items if it[1] is not None]
    for p in range(0, len(items), COLS * ROWS):
        page = np.full((ROWS * (T + 60), COLS * T, 3), 255, np.uint8)
        for k, (name, f, reasons) in enumerate(items[p:p + COLS * ROWS]):
            im = cv2.imread(os.path.join(W, "crops", f["id"] + ".jpg"))
            im = cv2.resize(im, (T - 6, T - 6))
            y, x = (k // COLS) * (T + 60), (k % COLS) * T
            page[y + 3:y + T - 3, x + 3:x + T - 3] = im
            cv2.putText(page, name.split("_")[0] + f"  age~{f['age']}", (x + 4, y + T + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
            line, ly = "", y + T + 30
            for r in reasons:
                if len(line) + len(r) > 34:
                    cv2.putText(page, line, (x + 4, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 180), 1, cv2.LINE_AA); line, ly = "", ly + 13
                line += (", " if line else "") + r
            cv2.putText(page, line, (x + 4, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 180), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(ROOT, folder, f"contact_sheet_{p // (COLS * ROWS) + 1:02d}.jpg"), page, [cv2.IMWRITE_JPEG_QUALITY, 88])

with open(ROOT + r"\duplicates_skipped.txt", "w", encoding="utf-8-sig") as fh:
    fh.write("Exact duplicates (byte-for-byte the same file) - only the first copy was sorted.\n"
             "The originals are all still in Photo Files.\n\n")
    for name, kept in skipped:
        fh.write(f"{name}   is the same file as   {kept}\n")
for d in FOLDERS:
    print(f"{d:22s} {sum(r['folder'] == d for r in rows):4d}")
print(f"exact duplicates skipped: {len(skipped)}")
