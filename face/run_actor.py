"""Face swap a scene with the 'follow the actor' method (track_detect -> track_link -> this).
Renders in chunks cut at shot changes (a stopped run continues where it was), blends with assemble.py, adds sound.
Usage (FaceFusion env python): run_actor.py <tag> <video> [target_audio.wav]
Env: CHUNK (frames per chunk, 1500), ONLY ("a-b" frames: quick test), NAME (output name suffix), WEIGHT (0.5), ENH (50)"""
import os, sys, glob, subprocess, time, pickle
sys.stdout.reconfigure(encoding="utf-8")
tag, vid = sys.argv[1:3]; wav = sys.argv[3] if len(sys.argv) > 3 else ""
HERE = os.path.dirname(os.path.abspath(__file__)); vid = os.path.abspath(vid); wav = os.path.abspath(wav) if wav else ""
E = os.environ.get("PROJECT_DIR", os.getcwd()); FFD = os.environ.get("FACEFUSION_DIR", os.path.join(os.getcwd(), "facefusion")); PY = FFD + r"\env\Scripts\python.exe"; FF = "ffmpeg"
trk = E + rf"\tracks\{tag}"; only = os.environ.get("ONLY"); name = os.environ.get("NAME", "")
out = E + rf"\scenes\{tag}" + (rf"\test{name}" if only else ""); raw = out + r"\_raw"; os.makedirs(raw, exist_ok=True)
env = dict(os.environ, PYTHONIOENCODING="utf-8", ACTOR=trk + r"\actor.pkl")
env["PATH"] = ";".join(glob.glob(FFD + r"\env\Lib\site-packages\nvidia\*\bin") + [env["PATH"]]); env.pop("ONLY_FRAMES", None)
logf = open(out + r"\log.txt", "a", encoding="utf-8")
def say(m): print(f"[{tag} {time.strftime('%H:%M')}] {m}", flush=True); logf.write(m + "\n"); logf.flush()
def run(a, nm):
    p = subprocess.run(a, cwd=FFD, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    logf.write(f"--- {nm}\n" + "\n".join(l for l in (p.stdout + p.stderr).splitlines() if "%|" not in l)[-4000:] + "\n"); logf.flush()
    if p.returncode: say(f"{nm} FAILED (exit {p.returncode}) - see log.txt")
    return p
A = pickle.load(open(env["ACTOR"], "rb")); edges, fps = A["edges"], A["fps"]; end = edges[-1]; SIZE = int(os.environ.get("CHUNK", "1500"))
START = int(os.environ.get("START", "0"))     # first frame to keep (skips a channel intro)
chunks, a = [], START
for b in [e for e in edges[1:] if e > START]:
    if b - a >= SIZE or b == end: chunks.append((a, b)); a = b
if only: chunks = [tuple(map(int, only.split("-")))]; env["ONLY_FRAMES"] = only; end = chunks[0][1]
has = [sum(a <= i < b for i in A["frames"]) for a, b in chunks]
src = sorted(glob.glob(E + r"\source_faces\*.jpg")); ok = True
for (a, b), h in zip(chunks, has):
    seg = raw + rf"\seg_{a:06d}_{b:06d}.mp4"
    if os.path.exists(seg) or not h: continue
    say(f"face: frames {a}-{b} of {end} ({h} with him)"); tmp = raw + rf"\part_{a}.mp4"
    p = run([PY, os.path.join(HERE, "ff_actor.py"), "headless-run", "-s", *src, "-t", vid, "--trim-frame-start", str(a), "--trim-frame-end", str(b),
         "--execution-providers", "cuda", "--execution-thread-count", "4",
         "--face-detector-model", "many", "--face-detector-score", "0.3", "--face-landmarker-model", "many",
         "--face-swapper-model", "hyperswap_1a_256", "--face-swapper-pixel-boost", "512x512", "--face-swapper-weight", os.environ.get("WEIGHT", "0.5"),
         "--face-mask-types", "box", "occlusion", "region", "--face-mask-blur", "0.3",
         "--processors", "face_swapper", "face_enhancer", "--face-enhancer-model", "gfpgan_1.4", "--face-enhancer-blend", os.environ.get("ENH", "50"),
         "--output-video-encoder", "libx264", "--output-video-quality", "95", "--output-video-preset", "medium", "-o", tmp], f"frames {a}-{b}")
    if p.returncode == 0 and os.path.exists(tmp): os.replace(tmp, seg)
    else: ok = False
vo = raw + r"\video_only.mp4"
if not os.path.exists(vo):
    say("face: smoothing + blending"); env["ONLY_FRAMES"] = only or f"{START}-{end}"
    r = run([PY, os.path.join(HERE, "assemble.py"), vid, env["ACTOR"], vo, raw], "assemble"); say("face: " + (r.stdout.strip().splitlines() or ["?"])[-1])
dst = out + rf"\{tag}_face{'_voice' if wav else ''}{name}.mp4"
off = chunks[0][0] / fps
run([FF, "-y", "-v", "error", "-i", vo, *(["-ss", f"{off:.3f}"] if off else []), "-i", wav or vid, "-map", "0:v", "-map", "1:a?", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
     "-t", f"{(end - chunks[0][0]) / fps:.3f}", dst], "mux")
say(("DONE -> " if ok else "DONE WITH MISSING PARTS -> ") + dst)
