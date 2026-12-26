"""Turn one character's lines into the target's voice and remix the scene audio.
Usage: convert_lines.py vocals.wav instrumental.wav work_dir out.wav ranges
ranges: "1.22-4.64,7.81-14.37,..." (seconds). Env VOICE_CKPT and VOICE_REF choose the model and the reference clip,
then a +6 dB treble shelf (the default from the voice tests)."""
import os, sys, glob, shutil, subprocess, numpy as np, soundfile as sf
sys.stdout.reconfigure(encoding="utf-8")
voc_p, ins_p, work, out_p, ranges = sys.argv[1:6]
SV = os.environ.get("SEEDVC_DIR", os.path.join(os.getcwd(), "seed-vc")); FF = "ffmpeg"
CK = os.environ["VOICE_CKPT"]      # fine-tuned Seed-VC v2 checkpoint (.pth)
REF = os.environ["VOICE_REF"]      # about 25 s of clean speech from the target speaker
os.makedirs(work, exist_ok=True)
voc, sr = sf.read(voc_p, dtype="float32"); ins, _ = sf.read(ins_p, dtype="float32")
PAD = float(os.environ.get("PAD", "0.15")); FADE = int(0.03 * sr)
new_voc = voc.copy()
for k, rg in enumerate(ranges.split(",")):
    a, b = map(float, rg.split("-")); a = max(0.0, a - PAD); b = min(len(voc) / sr, b + PAD)
    i0, i1 = int(a * sr), int(b * sr)
    # file names carry the exact times + padding, so a clip made for other times is never reused by mistake
    tag = f"{a:08.3f}-{b:08.3f}"
    src = os.path.join(work, f"line_{tag}_src.wav"); conv = os.path.join(work, f"line_{tag}_target.wav")
    if not os.path.exists(conv):
        sf.write(src, voc[i0:i1].mean(axis=1) if voc.ndim == 2 else voc[i0:i1], sr)
        tmp = os.path.join(work, "_tmp"); os.makedirs(tmp, exist_ok=True)
        subprocess.run([os.path.join(SV, r"env\Scripts\python.exe"), "inference_v2.py", "--source", src, "--target", REF,
                        "--output", tmp, "--diffusion-steps", "30", "--convert-style", "false", "--cfm-checkpoint-path", CK],
                       cwd=SV, capture_output=True, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        made = glob.glob(os.path.join(tmp, "*.wav"))
        if not made: print(f"FAILED line {k} {rg}"); continue
        boosted = os.path.join(tmp, "boost.wav")
        subprocess.run([FF, "-y", "-v", "error", "-i", made[0], "-af", "highshelf=f=2500:g=6:t=q:w=0.7", "-ar", str(sr), "-ac", "1", boosted], check=True)
        shutil.move(boosted, conv); shutil.rmtree(tmp)
    d, _ = sf.read(conv, dtype="float32")
    n = i1 - i0
    d = np.pad(d, (0, max(0, n - len(d))))[:n]
    orig = voc[i0:i1].mean(axis=1) if voc.ndim == 2 else voc[i0:i1]
    d *= (np.sqrt((orig ** 2).mean()) + 1e-9) / (np.sqrt((d ** 2).mean()) + 1e-9)  # same loudness as the actor
    w = np.ones(n, dtype="float32"); w[:FADE] = np.linspace(0, 1, FADE); w[-FADE:] = np.linspace(1, 0, FADE)
    seg = new_voc[i0:i1]
    if seg.ndim == 2: new_voc[i0:i1] = seg * (1 - w)[:, None] + (d * w)[:, None]
    else: new_voc[i0:i1] = seg * (1 - w) + d * w
    print(f"line {k:02d} {rg} done", flush=True)
mix = new_voc + ins[:len(new_voc)]
peak = np.abs(mix).max()
if peak > 0.99: mix *= 0.99 / peak
sf.write(out_p, mix, sr)
sf.write(os.path.join(work, "voices_with_target.wav"), new_voc, sr)
print("wrote", out_p)
