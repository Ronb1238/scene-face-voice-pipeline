"""Make several takes of one audio file with each saved training step (same random seeds for every step).
Run with the seed-vc env, cwd = the Seed-VC folder.  Usage: voice_takes.py source.wav out_dir "8000,15000" n_takes
Writes out_dir\\s<step>_t<take>.wav (raw output, no treble boost). Existing takes are skipped."""
import os, sys, types, time, torch, random, numpy as np, soundfile as sf
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.getcwd())
import inference_v2 as iv
src, out, steps, n = sys.argv[1], sys.argv[2], sys.argv[3].split(","), int(sys.argv[4])
REF = os.environ["VOICE_REF"]
SNAP = os.environ["VOICE_SNAPSHOTS"]      # pattern such as runs/my_run/step_%05d.pth
os.makedirs(out, exist_ok=True)
for s in steps:
    todo = [k for k in range(n) if not os.path.exists(os.path.join(out, f"s{int(s):05d}_t{k}.wav"))]
    if not todo: continue
    a = types.SimpleNamespace(ar_checkpoint_path=None, cfm_checkpoint_path=SNAP % int(s), compile=False, diffusion_steps=30,
        length_adjust=1.0, intelligibility_cfg_rate=0.7, similarity_cfg_rate=0.7, top_p=0.9, temperature=1.0,
        repetition_penalty=1.0, convert_style=False, anonymization_only=False)
    iv.vc_wrapper_v2 = None; torch.cuda.empty_cache()
    for k in todo:
        t = time.time(); random.seed(k); np.random.seed(k); torch.manual_seed(k); torch.cuda.manual_seed_all(k)
        sr, w = iv.convert_voice_v2(src, REF, a)
        sf.write(os.path.join(out, f"s{int(s):05d}_t{k}.wav"), w, sr)
        print(f"DONE step {s} take {k} {len(w)/sr:.1f}s audio in {time.time()-t:.0f}s", flush=True)
