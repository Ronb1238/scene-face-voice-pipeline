"""Move training faces where the target wears glasses into faces_glasses/ (kept, not deleted).
Uses FaceFusion's face-parts model (bisenet, class 6 = glasses).
Usage (facefusion env): split_glasses.py train_faces_dir [min_fraction]"""
import os, sys, glob, shutil, cv2, numpy as np, onnxruntime as ort
sys.stdout.reconfigure(encoding="utf-8")
root = sys.argv[1]; MIN = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0003
src, dst = os.path.join(root, "faces"), os.path.join(root, "faces_glasses")
os.makedirs(dst, exist_ok=True)
sess = ort.InferenceSession(os.path.join(os.environ.get("FACEFUSION_DIR", os.path.join(os.getcwd(), "facefusion")), ".assets", "models", "bisenet_resnet_34.onnx"),
                            providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
name = sess.get_inputs()[0].name
mean, std = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
moved, kept, samples = 0, 0, {"glasses": [], "clear": []}
for p in sorted(glob.glob(os.path.join(src, "*.jpg"))):
    im = cv2.imread(p); h, w = im.shape[:2]
    c = im[int(h * .2):int(h * .8), int(w * .2):int(w * .8)]          # the face itself (crop had x2.2 margin)
    x = (cv2.resize(c, (512, 512))[:, :, ::-1].astype(np.float32) / 255 - mean) / std
    lab = sess.run(None, {name: x.transpose(2, 0, 1)[None]})[0][0].argmax(0)
    frac = (lab == 6).mean()
    if frac > MIN:
        shutil.move(p, os.path.join(dst, os.path.basename(p))); moved += 1; samples["glasses"].append(c)
    else:
        kept += 1; samples["clear"].append(c)
print(f"glasses: {moved} moved to faces_glasses, clear: {kept} kept")
rows = []
for k in ("glasses", "clear"):
    s = samples[k]; s = s[:: max(1, len(s) // 12)][:12]
    t = [cv2.resize(a, (112, 112)) for a in s] + [np.zeros((112, 112, 3), np.uint8)] * (12 - len(s))
    rows.append(np.hstack(t))
cv2.imwrite(os.path.join(root, "glasses_check.jpg"), np.vstack(rows))
