"""Step 2 of the 'follow the actor' swap: join faces into tracks (one face followed through one shot), group tracks by
person, and draw picture sheets so the actor can be picked and checked by eye.
  track_link.py groups  faces.pkl out_dir [max_seconds]      -> tracks.pkl, sheet_groups.jpg
  track_link.py pick    faces.pkl out_dir "g1,g2" [+t5,-t9]  -> actor.pkl, sheet_yes.jpg, sheet_no.jpg
     (groups that are the actor; +tN forces track N in, -tN forces it out)"""
import os, sys, pickle, subprocess, re, cv2, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
mode, pk, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
FF = "ffmpeg"
D = pickle.load(open(pk, "rb")); vid, fps, fr = D["video"], D["fps"], D["frames"]
def nrm(v): return v / (np.linalg.norm(v) + 1e-9)
def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0: return 0.0
    i = w * h; return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)
def width(f): return float(f["bbox"][2] - f["bbox"][0])
REF = np.float32([[38.3, 51.7], [73.5, 51.5], [56, 71.7], [41.5, 92.4], [70.7, 92.2]])
def crops(want):     # {(frame, track): face} -> small pictures of each
    res, by = {}, {}
    for (i, t), f in want.items(): by.setdefault(i, []).append((t, f))
    cap = cv2.VideoCapture(vid)
    for i in range(max(by) + 1 if by else 0):
        ok = cap.grab()
        if not ok: break
        if i in by:
            _, im = cap.retrieve()
            for t, f in by[i]:
                x1, y1, x2, y2 = f["bbox"]; c = ((x1 + x2) / 2, (y1 + y2) / 2); s = max(x2 - x1, y2 - y1) * 0.85
                M = np.float32([[112 / (2 * s), 0, 56 - c[0] * 112 / (2 * s)], [0, 112 / (2 * s), 56 - c[1] * 112 / (2 * s)]])
                res[(i, t)] = cv2.warpAffine(im, M, (112, 112), flags=cv2.INTER_AREA)
    return res
def sheet(rows, path, per=3, cols=5):
    """rows: list of (track id, label). Each cell: `per` pictures of the track + label."""
    want = {}
    for t, _ in rows:
        ks = sorted(TR[t]["f"]); pick = [ks[int(len(ks) * q)] for q in ((np.arange(per) + 0.5) / per)]
        for k in pick: want[(k, t)] = TR[t]["f"][k]
    C = crops(want); H = 130; W = 112 * per + 6
    im = np.full((H * ((len(rows) + cols - 1) // cols), W * cols, 3), 30, np.uint8)
    for n, (t, lab) in enumerate(rows):
        y, x = n // cols * H, n % cols * W
        for k, key in enumerate(sorted(k for k in want if k[1] == t)):
            if key in C: im[y:y + 112, x + 112 * k:x + 112 * k + 112] = C[key]
        cv2.putText(im, lab, (x + 2, y + 125), 0, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(path, im, [cv2.IMWRITE_JPEG_QUALITY, 85]); print("sheet", path, im.shape)

if mode == "groups":
    tmax = float(sys.argv[4]) if len(sys.argv) > 4 else 1e9
    p = subprocess.run([FF, "-hide_banner", "-i", vid, "-vf", "scale=320:-2,scdet=threshold=8", "-an", "-f", "null", "-"], capture_output=True, text=True, encoding="utf-8", errors="ignore")
    cuts = [int(round(float(x) * fps)) for x in re.findall(r"lavfi\.scd\.time:\s*([\d.]+)", p.stderr)]
    end = min(D["n"], int(tmax * fps)); cuts = [c for c in cuts if 0 < c < end]
    edges = [0] + cuts + [end]; TR = []
    for a, b in zip(edges, edges[1:]):
        live = []
        for i in range(a, b):
            fs = [f for f in fr.get(i, []) if width(f) >= 14]; used = set()
            live = [t for t in live if i - t["last"] <= 12]
            cand = sorted(((iou(t["f"][t["last"]]["bbox"], f["bbox"]) + 0.5 * float(nrm(t["e"]) @ f["emb_norm"]), ti, k) for ti, t in enumerate(live) for k, f in enumerate(fs)
                           if iou(t["f"][t["last"]]["bbox"], f["bbox"]) > 0.2), reverse=True)
            ut = set()
            for s, ti, k in cand:
                if ti in ut or k in used: continue
                t = live[ti]; t["f"][i] = fs[k]; t["last"] = i; t["e"] = t["e"] * 0.9 + fs[k]["emb_norm"] * 0.1; ut.add(ti); used.add(k)
            for k, f in enumerate(fs):
                if k not in used: t = dict(shot=(a, b), f={i: f}, last=i, e=f["emb_norm"].copy()); live.append(t); TR.append(t)
    TR = [t for t in TR if len(t["f"]) >= 5 and np.median([f["score"] for f in t["f"].values()]) > 0.4]
    for t in TR:
        fs = list(t["f"].values()); w = np.array([max(f["lscore"], 0.05) * min(width(f), 112) for f in fs])
        t["emb"] = nrm((np.stack([f["emb_norm"] for f in fs]) * w[:, None]).sum(0)); t["w"] = float(np.median([width(f) for f in fs]))
    order = sorted(range(len(TR)), key=lambda k: -len(TR[k]["f"]) * min(TR[k]["w"], 150)); G = []
    for k in order:          # big clear tracks first, join the most similar group
        s = [float(nrm(g["c"]) @ TR[k]["emb"]) for g in G]; j = int(np.argmax(s)) if s else -1
        if j >= 0 and s[j] > 0.42: G[j]["m"].append(k); G[j]["c"] = G[j]["c"] + TR[k]["emb"] * np.sqrt(len(TR[k]["f"]) * TR[k]["w"])
        else: G.append(dict(c=TR[k]["emb"] * np.sqrt(len(TR[k]["f"]) * TR[k]["w"]), m=[k]))
    G.sort(key=lambda g: -sum(len(TR[k]["f"]) * min(TR[k]["w"], 150) for k in g["m"]))
    for gi, g in enumerate(G):
        for k in g["m"]: TR[k]["g"] = gi
    pickle.dump(dict(tracks=TR, edges=edges, cent=[nrm(g["c"]) for g in G]), open(out + r"\tracks.pkl", "wb"))
    print(f"{len(edges) - 1} shots, {len(TR)} tracks, {len(G)} people")
    rows = [(g["m"][0], f"GROUP {gi}: {len(g['m'])} tracks, {sum(len(TR[k]['f']) for k in g['m']) / fps:.0f}s, {TR[g['m'][0]]['w']:.0f}px") for gi, g in enumerate(G[:20])]
    sheet(rows, out + r"\sheet_groups.jpg")
else:
    P = pickle.load(open(out + r"\tracks.pkl", "rb")); TR, edges, cent = P["tracks"], P["edges"], P["cent"]
    mine = [int(x) for x in sys.argv[4].split(",")]; force = sys.argv[5].split(",") if len(sys.argv) > 5 else []
    others = [k for k in range(len(cent)) if k not in mine and sum(len(t["f"]) for t in TR if t["g"] == k) > 60]
    for t in TR:
        t["s"] = max(float(cent[g] @ t["emb"]) for g in mine); t["o"] = max([float(cent[g] @ t["emb"]) for g in others if g != t["g"]] + [-1])
        t["yes"] = t["g"] in mine or (t["s"] > 0.22 and t["s"] > t["o"] + 0.03)
        if os.environ.get("MINSIM"): t["yes"] = t["s"] > float(os.environ["MINSIM"]) and t["s"] > t["o"]
    if force and force[0].startswith("only:"):      # exact list: "only:3,7,9"
        keep = {int(x) for x in [force[0][5:]] + [f for f in force[1:] if f[:1] != "~"]}
        for k, t in enumerate(TR): t["yes"] = k in keep
        force = [f for f in force if f[:1] == "~"]
    for x in [f for f in force if f[:1] == "~"]:     # ~tN: the track jumped between two people, keep only his part
        t = TR[int(x[2:])]; ks = sorted(t["f"]); m = np.stack([t["f"][i]["emb_norm"] for i in ks]); ker = np.ones(9) / 9
        a = np.convolve(np.pad(np.max([m @ cent[g] for g in mine], 0), 4, "edge"), ker, "valid"); good = [i for i, v in zip(ks, a) if v > 0.35]
        print(x, "kept", len(good), "of", len(ks)); t["f"] = {i: t["f"][i] for i in good} or t["f"]
    for x in [f for f in force if f[:1] != "~"]:
        if x: TR[int(x[2:])]["yes"] = x[0] == "+"
    act = {}
    for k, t in enumerate(TR):
        if t["yes"]:
            for i, f in t["f"].items():
                q = (t["s"], width(f))
                if i not in act or q > act[i][0]: act[i] = (q, k, f)
    pickle.dump(dict(video=vid, fps=fps, n=D["n"], edges=edges, frames={i: (k, f) for i, (q, k, f) in act.items()}), open(out + r"\actor.pkl", "wb"))
    lab = lambda k: f"t{k} {min(TR[k]['f']) / fps:.1f}s n{len(TR[k]['f'])} {TR[k]['w']:.0f}px {TR[k]['s']:.2f}/{TR[k]['o']:.2f}"
    yes = [k for k in range(len(TR)) if TR[k]["yes"]]; no = [k for k in range(len(TR)) if not TR[k]["yes"]]
    print(f"actor: {len(yes)} tracks, {len(act)} frames ({len(act) / fps:.0f}s of {edges[-1] / fps:.0f}s)")
    sheet([(k, lab(k)) for k in yes], out + r"\sheet_yes.jpg")
    no.sort(key=lambda k: -TR[k]["s"]); sheet([(k, lab(k)) for k in no[:70]], out + r"\sheet_no.jpg")
