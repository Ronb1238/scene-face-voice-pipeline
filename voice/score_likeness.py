"""Likeness to the target (voice-env). Usage: score_likeness.py original.wav out.csv files...
held = clips of the target that the model never trained on; actor = how much of the actor is left.
Needs Voice Output\\clip_scores.csv with the columns file, seconds, noise_db, like_target, like_others."""
import sys, os, csv, glob, warnings, random, numpy as np, torch, soundfile as sf
warnings.filterwarnings("ignore"); os.environ["HF_HUB_OFFLINE"] = "1"; sys.stdout.reconfigure(encoding="utf-8")
from pyannote.audio import Inference, Model
import torchaudio
inf = Inference(Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM"), window="whole", device=torch.device("cuda"))
def emb(p):
    w, sr = sf.read(p, dtype="float32", always_2d=True)
    w = torchaudio.functional.resample(torch.from_numpy(w.mean(1))[None], sr, 16000)
    v = np.asarray(inf({"waveform": w, "sample_rate": 16000})).ravel(); return v / np.linalg.norm(v)
def mean(ps):
    m = np.mean([emb(p) for p in ps], 0); return m / np.linalg.norm(m)
V = os.path.join(os.environ.get("PROJECT_DIR", os.getcwd()), "Voice Output"); train = set(os.listdir(V + r"\train_clips"))
rows = list(csv.DictReader(open(V + r"\clip_scores.csv", encoding="utf-8-sig")))
ok = [r for r in rows if float(r["seconds"]) >= 2.5 and float(r["like_target"]) - float(r["like_others"]) >= 0.2]
held = [V + r"\all_clips\\" + r["file"] for r in ok if r["file"] not in train and float(r["noise_db"]) >= 12]
trn = [V + r"\train_clips\\" + r["file"] for r in ok if r["file"] in train]
random.seed(1); random.shuffle(held); random.shuffle(trn); held, trn = held[:120], trn[:120]
print("clips: held-out", len(held), "training", len(trn))
H, T, A = mean(held), mean(trn), emb(sys.argv[1])
with open(sys.argv[2], "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["file", "held", "train", "actor"])
    for p in [sys.argv[1]] + sys.argv[3:]:
        e = emb(p); w.writerow([os.path.basename(p)] + [round(float(e @ x), 4) for x in (H, T, A)])
