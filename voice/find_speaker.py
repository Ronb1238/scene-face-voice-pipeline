"""Find every moment one character speaks, using the CAM++ speaker-recognition model that ships with Seed-VC.
1. Finds speech in the separated vocals (splits at pauses).
2. Learns his voice (and the other voices) from a few known lines.
3. Scores every 1 s window of speech (step 0.25 s) and keeps the stretches that sound like him.
Usage (seed-vc env): find_speaker.py vocals_16k.wav him_spans other_spans out_ranges.txt [threshold]
  spans: "1.2-4.6,7.8-11,..." seconds"""
import os, sys, numpy as np, torch, torchaudio
from scipy.io import wavfile
SEEDVC = os.environ.get("SEEDVC_DIR", os.path.join(os.getcwd(), "seed-vc"))
sys.path.insert(0, SEEDVC)
from modules.campplus.DTDNN import CAMPPlus
sys.stdout.reconfigure(encoding="utf-8")
wav_p, him_s, oth_s, out_p = sys.argv[1:5]
TH = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
sr, w = wavfile.read(wav_p); assert sr == 16000
w = w.astype("float32"); w = w.mean(1) if w.ndim == 2 else w; w /= (np.abs(w).max() + 1e-9)
m = CAMPPlus(feat_dim=80, embedding_size=192)
m.load_state_dict(torch.load(os.path.join(SEEDVC, "campplus_cn_common.bin"), map_location="cpu")); m.eval()
def emb(a, b):
    x = torch.from_numpy(w[int(a * sr):int(b * sr)]).unsqueeze(0)
    f = torchaudio.compliance.kaldi.fbank(x, num_mel_bins=80, dither=0, sample_frequency=sr)
    f = f - f.mean(0, keepdim=True)
    with torch.no_grad(): e = m(f.unsqueeze(0))[0].numpy()
    return e / np.linalg.norm(e)
def spans(s): return [tuple(map(float, x.split("-"))) for x in s.split(",") if x]
def windows(a, b, L=1.0, H=0.25):
    if b - a <= L: return [(a, b)]
    return [(t, t + L) for t in np.arange(a, b - L + 1e-6, H)]
def cen(es): c = np.mean(es, 0); return c / np.linalg.norm(c)

# 1. speech chunks from loudness (20 ms frames)
hop = 320; rms = np.sqrt(np.convolve(w ** 2, np.ones(hop) / hop, "same")[::hop] + 1e-12)
db = 20 * np.log10(rms); on = db > np.percentile(db, 95) - 32
def runs(mask):
    r, i = [], 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j < len(mask) and mask[j]: j += 1
            r.append([i, j]); i = j
        else: i += 1
    return r
rr = runs(on); merged = []
for a, b in rr:                                   # fill pauses shorter than 0.12 s (inside words)
    if merged and a - merged[-1][1] < 6: merged[-1][1] = b
    else: merged.append([a, b])
chunks = [(a * 0.02, b * 0.02) for a, b in merged if (b - a) * 0.02 >= 0.25]
print(f"speech chunks: {len(chunks)}, {sum(b - a for a, b in chunks):.0f} s")

# 2. voice prints, with a leave-one-out check of how well they separate
H = [(s, [emb(*x) for x in windows(*s)]) for s in spans(him_s)]
O = [(s, [emb(*x) for x in windows(*s)]) for s in spans(oth_s)]
print("check on known lines (score > 0 = him):")
for name, grp, other in ((("him", H, O), ("other", O, H)) if O and len(H) > 1 else ()):
    for k, (s, es) in enumerate(grp):
        rest = cen([e for j, (_, ee) in enumerate(grp) if j != k for e in ee]); oc = cen([e for _, ee in other for e in ee])
        hc, xc = (rest, oc) if name == "him" else (oc, rest)
        sc = np.mean([e @ hc - e @ xc for e in es])
        print(f"  {name:5s} {s[0]:6.2f}-{s[1]:6.2f}  {sc:+.3f}")
hc = cen([e for _, ee in H for e in ee])
oc = cen([e for _, ee in O for e in ee]) if O else np.zeros_like(hc)   # no 'other' voices known: score = likeness to him only

# 3. score every window of speech, average onto 50 ms steps, keep his stretches
keep, log, rows = [], [], []
for a, b in chunks:
    ws = windows(a, b)
    t = np.arange(a, b, 0.05); s = np.zeros(len(t)); c = np.zeros(len(t))
    for x0, x1 in ws:
        e = emb(x0, x1) if x1 - x0 >= 0.4 else emb(max(0, (x0 + x1) / 2 - 0.2), (x0 + x1) / 2 + 0.2)
        v = float(e @ hc - e @ oc); sel = (t >= x0) & (t < x1); s[sel] += v; c[sel] += 1
    s = s / np.maximum(c, 1)
    mine = s > TH
    rs = [[t[i], min(b, t[j - 1] + 0.05)] for i, j in runs(mine)]
    rs = [r for r in rs if r[1] - r[0] >= 0.3]
    rows.append((a, b, float(s.mean())))
    log.append(f"{a:7.2f}-{b:7.2f} score {s.mean():+.3f} -> " + (", ".join(f"{x:.2f}-{y:.2f}" for x, y in rs) or "-"))
    keep += rs
out = []
for r in keep:                                    # join his bits separated by < 0.3 s
    if out and r[0] - out[-1][1] < 0.3: out[-1][1] = r[1]
    else: out.append(list(r))
print("\n".join(log))
with open(out_p.rsplit(".", 1)[0] + "_chunks.csv", "w", encoding="utf-8") as fh:
    fh.write("start,end,voice_score\n" + "".join(f"{a:.2f},{b:.2f},{s:.3f}\n" for a, b, s in rows))
open(out_p, "w").write(",".join(f"{x:.2f}-{y:.2f}" for x, y in out))
print(f"him: {len(out)} stretches, {sum(y - x for x, y in out):.1f} s ->", out_p)
