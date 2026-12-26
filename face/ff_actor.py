"""Step 3 of the 'follow the actor' swap: run the normal FaceFusion (headless-run), but instead of letting it pick a face
in every frame, hand it the actor's face from actor.pkl (track_link.py), with steadied points and gaps filled.
Env ACTOR = actor.pkl. All other arguments are FaceFusion's own."""
import os, sys, pickle, threading
sys.path.insert(0, os.getcwd())      # run from the FaceFusion folder
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy.signal import savgol_filter, medfilt
from facefusion import face_selector
from facefusion.face_helper import estimate_face_angle
from facefusion.types import Face
MINW = float(os.environ.get("MINW", "24"))

def steady(P, w):
    """P: frames x points x 2. Drop single-frame jumps, then smooth lightly (keeps real motion)."""
    n = len(P); Q = P.reshape(n, -1).astype(np.float64)
    if n >= 5:
        M = np.stack([medfilt(Q[:, k], 5) for k in range(Q.shape[1])], 1); M[:2], M[-2:] = Q[:2], Q[-2:]
        bad = np.abs(Q - M).reshape(n, -1, 2).max((1, 2)) > 0.10 * w; Q[bad] = M[bad]
    if n >= 7: Q = savgol_filter(Q, 7, 2, axis=0, mode="interp")
    return Q.reshape(P.shape).astype(np.float32)

def build():
    A = pickle.load(open(os.environ["ACTOR"], "rb")); shot = lambda i: int(np.searchsorted(A["edges"], i, "right"))
    by, out = {}, {}
    for i, (k, f) in A["frames"].items(): by.setdefault((shot(i), k), {})[i] = f
    for (_, k), fs in by.items():
        ks = sorted(fs); parts = [[ks[0]]]
        for a, b in zip(ks, ks[1:]):
            if b - a > 13: parts.append([])
            parts[-1].append(b)
        for p in parts:
            full = np.arange(p[0], p[-1] + 1); w = np.array([fs[i]["bbox"][2] - fs[i]["bbox"][0] for i in p])
            if np.median(w) < MINW: continue
            def track(key):
                X = np.stack([fs[i][key] for i in p]).reshape(len(p), -1)
                Y = np.stack([np.interp(full, p, X[:, c]) for c in range(X.shape[1])], 1)
                return steady(Y.reshape(len(full), -1, 2), np.median(w))
            L = {key: track(key) for key in ("lm5", "lm568", "lm68", "bbox")}
            q = np.array([max(fs[i]["lscore"], 0.05) for i in p])[:, None]
            emb = (np.stack([fs[i]["emb"] for i in p]) * q).sum(0) / q.sum(); emb = emb.astype(np.float32); en = emb / np.linalg.norm(emb)
            f0 = fs[p[len(p) // 2]]
            for j, i in enumerate(full):
                if int(i) in A["frames"] and A["frames"][int(i)][0] != k: continue
                out[int(i)] = Face(origin="detect", bounding_box=L["bbox"][j].reshape(4), score_set={"detector": f0["score"], "landmarker": f0["lscore"]},
                                   landmark_set={"5": L["lm5"][j], "5/68": L["lm568"][j], "68": L["lm68"][j], "68/5": L["lm68"][j]},
                                   angle=estimate_face_angle(L["lm68"][j]), embedding=emb, embedding_norm=en, gender=f0["gender"], age=f0["age"], race=f0["race"])
    return out
FACES = build(); now = threading.local(); print(f"actor faces ready: {len(FACES)} frames", flush=True)
face_selector.select_faces = lambda ref, src, tgt: [FACES[now.i]] if now.i in FACES else []

from facefusion import conda, core
from facefusion.workflows import to_video
_real = to_video.process_temp_frame
def process_temp_frame(target_vision_frames, temp_vision_frame, frame_number):
    now.i = frame_number
    return _real(target_vision_frames, temp_vision_frame, frame_number)
to_video.process_temp_frame = process_temp_frame
if __name__ == "__main__":
    conda.setup(); core.cli()
