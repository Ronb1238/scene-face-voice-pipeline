"""Clarity (seed-vc env). Usage: score_clarity.py original.wav out.csv files...
char_err = letters the Hebrew speech model hears differently from the original scene; hi_db = 3-6 kHz level against 0.3-3 kHz; pitch in Hz."""
import sys, os, csv, re, numpy as np, torch, librosa
os.environ["HF_HUB_OFFLINE"] = "1"; sys.stdout.reconfigure(encoding="utf-8")
from transformers import WhisperForConditionalGeneration, WhisperProcessor
M = os.environ["ASR_MODEL_DIR"]      # local copy of ivrit-ai/whisper-large-v3-turbo
pr = WhisperProcessor.from_pretrained(M); md = WhisperForConditionalGeneration.from_pretrained(M, torch_dtype=torch.float16).to("cuda").eval()
def text(y):
    out = []
    for part in np.array_split(y, 2):
        x = pr(part, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", torch.float16)
        with torch.no_grad(): out.append(pr.batch_decode(md.generate(x, language="he", task="transcribe", num_beams=5), skip_special_tokens=True)[0])
    return " ".join(re.sub(r"[^\w ]", "", " ".join(out)).split())
def dist(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1): p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]
with open(sys.argv[2], "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(["file", "char_err", "hi_db", "pitch", "text"]); ref = None
    for p in [sys.argv[1]] + sys.argv[3:]:
        y, _ = librosa.load(p, sr=16000); t = text(y); ref = ref or t
        S = np.abs(librosa.stft(y, n_fft=1024)) ** 2; q = librosa.fft_frequencies(sr=16000, n_fft=1024)
        hi = 10 * np.log10(S[(q >= 3000) & (q < 6000)].sum() / S[(q >= 300) & (q < 3000)].sum())
        f0 = librosa.yin(y, fmin=70, fmax=400, sr=16000, frame_length=1024); e = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
        n = min(len(f0), len(e)); f0 = f0[:n][e[:n] > np.percentile(e, 60)]
        w.writerow([os.path.basename(p), round(dist(ref, t) / len(ref), 4), round(float(hi), 2), round(float(np.median(f0)), 1), t]); f.flush()
