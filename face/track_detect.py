"""Step 1 of the 'follow the actor' swap: find every face in every frame, with FaceFusion's own detectors.
Saves one pickle: {video, fps, n, start, end, frames: {i: [ {bbox, lm5, lm568, lm68, emb, score, lscore}, ... ]}}
Usage (facefusion env, cwd = the FaceFusion folder): track_detect.py video out.pkl     env RANGE=a-b: only those frames"""
import os, sys, pickle, time, collections
sys.path.insert(0, os.getcwd())
os.environ["OMP_NUM_THREADS"] = "1"
vid, out = sys.argv[1:3]
import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
from facefusion import state_manager, logger
from facefusion.program import create_program
from facefusion.args import apply_args
sys.stdout.reconfigure(encoding="utf-8")
sys.argv = ["facefusion.py", "headless-run", "-t", vid, "-o", out + ".mp4", "--execution-providers", "cuda", "--execution-thread-count", "4",
            "--face-detector-model", "many", "--face-detector-score", "0.3", "--face-landmarker-model", "many"]
args0 = vars(create_program().parse_args())
import facefusion.args
apply_args(args0, state_manager.init_item); logger.init("info")
from facefusion.face_creator import get_many_faces
a0, b0 = [int(x) for x in os.environ.get("RANGE", "0-999999").split("-")]
sk = [int(x) for x in os.environ.get("SKIP", "0-0").split("-")]; cap = cv2.VideoCapture(vid); fps = cap.get(5); n = int(cap.get(7)); b0 = min(b0, n)
def work(f):
    return [dict(bbox=np.float32(x.bounding_box), lm5=np.float32(x.landmark_set["5"]), lm568=np.float32(x.landmark_set["5/68"]),
                 lm68=np.float32(x.landmark_set["68"]), emb=np.float32(x.embedding), emb_norm=np.float32(x.embedding_norm), score=float(x.score_set["detector"]),
                 lscore=float(x.score_set["landmarker"]), age=x.age, gender=x.gender, race=x.race) for x in get_many_faces([f])]
res, q, t0 = {}, collections.deque(), time.time()
with ThreadPoolExecutor(4) as ex:
    for i in range(n):
        ok, f = cap.read()
        if not ok or i >= b0: break
        if i < a0: continue
        if sk[0] <= i < sk[1]: continue      # env SKIP=a-b: a part the movie doesn't use
        q.append((i, ex.submit(work, f)))
        if len(q) > 12: j, r = q.popleft(); res[j] = r.result()
        if i % 250 == 0: print(f"{i}/{b0} {time.time() - t0:.0f}s", flush=True)
    while q: j, r = q.popleft(); res[j] = r.result()
pickle.dump(dict(video=vid, fps=fps, n=n, start=a0, end=b0, frames=res), open(out, "wb"))
print(f"DONE {len(res)} frames, {sum(map(len, res.values()))} faces, {time.time() - t0:.0f}s -> {out}", flush=True)
