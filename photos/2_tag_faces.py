"""Step 2: look at each face crop with CLIP and estimate glasses / sunglasses / mask / covered face.
Each tag is a yes-vs-no comparison of two descriptions; the result is the probability of "yes"."""
import glob, json, os, sys
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

sys.stdout.reconfigure(encoding="utf-8")
W = os.path.join(os.environ.get("PROJECT_DIR", os.getcwd()), "Photo Sorting", "_work")
M = "openai/clip-vit-large-patch14"
model = CLIPModel.from_pretrained(M).to("cuda").eval().half()
proc = CLIPProcessor.from_pretrained(M)

TAGS = {
    "glasses":    ("a close-up photo of a man wearing eyeglasses", "a close-up photo of a man with no glasses on his face"),
    "sunglasses": ("a close-up photo of a person wearing dark sunglasses", "a close-up photo of a person whose eyes are clearly visible"),
    "mask":       ("a close-up photo of a person wearing a face mask over the mouth and nose", "a close-up photo of a person with the mouth and nose uncovered"),
    "covered":    ("a close-up photo of a man holding his hand or an object in front of his own face", "a close-up photo of a man's face with nothing in front of it"),
}
texts = [t for pair in TAGS.values() for t in pair]
with torch.no_grad():
    ti = proc(text=texts, return_tensors="pt", padding=True).to("cuda")
    tf = model.get_text_features(**ti); tf = tf / tf.norm(dim=-1, keepdim=True)

crops = sorted(glob.glob(W + r"\crops\*.jpg"))
out = {}
for i in range(0, len(crops), 32):
    batch = crops[i:i + 32]
    ims = [Image.open(p).convert("RGB") for p in batch]
    with torch.no_grad():
        px = proc(images=ims, return_tensors="pt")["pixel_values"].to("cuda").half()
        f = model.get_image_features(pixel_values=px); f = f / f.norm(dim=-1, keepdim=True)
        logits = 100 * f @ tf.T
    for p, row in zip(batch, logits.float().cpu()):
        tags = {}
        for j, name in enumerate(TAGS):
            tags[name] = round(float(torch.softmax(row[2 * j:2 * j + 2], 0)[0]), 3)
        out[os.path.splitext(os.path.basename(p))[0]] = tags
    print(f"{min(i + 32, len(crops))}/{len(crops)}", flush=True)
json.dump(out, open(W + r"\tags.json", "w"), indent=0)
print("done")
