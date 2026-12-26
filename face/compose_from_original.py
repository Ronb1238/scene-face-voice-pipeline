"""Build the final picture from the ORIGINAL film frames, with only the finished face laid on top, and save it once.

Why: every time a video is saved it loses a little brightness and colour. A clip that went through several
processing steps therefore looks paler than the film, even in places nobody touched. Here each frame starts as the
film's own frame, and only the area that really changed (the face) is copied over from the processed clip.

Both videos must have the same size and the same frames. Sound is copied from the processed clip.
Usage: compose_from_original.py original.mp4 processed.mp4 out.mp4 [max_frames]"""
import subprocess
import sys

import cv2
import numpy as np

STRONG = 7      # a changed area must contain differences above this (0-255)...
WEAK = 2.5      # ...and then grows out to everything above this
MIN_PIXELS = 10  # strong pixels needed, at half size; smaller spots are compression noise


def colour_loss(film, processed, frames):
    """Median brightness lost per colour channel by saving, measured where the picture was not changed."""
    losses, same = [], []
    for i in frames:
        film.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        processed.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok1, f = film.read()
        ok2, p = processed.read()
        if not (ok1 and ok2):
            continue
        d = p.astype(int) - f
        usable = (f.min(2) > 12) & (f.max(2) < 243)
        untouched = usable & (np.abs(d).max(2) < 9)
        if usable.sum() < 1000 or not untouched.any():
            continue
        same.append(untouched.sum() / usable.sum())
        losses.append(d[untouched].mean(0))
    if not same or np.median(same) < 0.6:
        sys.exit("The two videos do not seem to show the same frames.")
    return -np.median(losses, 0).astype(np.float32)


def compose(film, processed, gain):
    """Return the film frame with only the changed area taken from the processed frame, and the share changed."""
    h, w = film.shape[:2]
    diff = processed.astype(np.float32) - film.astype(np.float32) + gain
    small = cv2.GaussianBlur(cv2.resize(diff, (w // 2, h // 2), interpolation=cv2.INTER_AREA), (0, 0), 1.6)
    size = np.abs(small).max(2)
    strong = size > STRONG
    if not strong.any():
        return film, 0.0
    count, label = cv2.connectedComponents((size > WEAK).astype(np.uint8))
    hits = np.bincount(label[strong], minlength=count)
    hits[0] = 0
    keep = (hits >= MIN_PIXELS)[label].astype(np.uint8)
    if not keep.any():
        return film, 0.0
    mask = cv2.GaussianBlur(cv2.dilate(keep, np.ones((9, 9), np.uint8)).astype(np.float32), (0, 0), 2.5)
    mask = cv2.resize(mask, (w, h))
    out = film.astype(np.float32) + mask[..., None] * diff
    return np.clip(out + 0.5, 0, 255).astype(np.uint8), float(mask.mean())


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    film_path, processed_path, out_path = sys.argv[1:4]
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
    film, processed = cv2.VideoCapture(film_path), cv2.VideoCapture(processed_path)
    w, h = int(film.get(cv2.CAP_PROP_FRAME_WIDTH)), int(film.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if (w, h) != (int(processed.get(cv2.CAP_PROP_FRAME_WIDTH)), int(processed.get(cv2.CAP_PROP_FRAME_HEIGHT))):
        sys.exit("The two videos have different sizes.")
    fps = film.get(cv2.CAP_PROP_FPS)
    total = int(min(film.get(cv2.CAP_PROP_FRAME_COUNT), processed.get(cv2.CAP_PROP_FRAME_COUNT), limit or 1e9))
    gain = colour_loss(film, processed, np.linspace(0, total - 1, 10))
    print("brightness lost by earlier saves (B, G, R):", gain.round(2))
    film.set(cv2.CAP_PROP_POS_FRAMES, 0)
    processed.set(cv2.CAP_PROP_POS_FRAMES, 0)
    encoder = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "-",
         "-i", processed_path, "-map", "0:v", "-map", "1:a?",
         "-vf", "scale=out_color_matrix=bt709:flags=lanczos+accurate_rnd+full_chroma_int,format=yuv420p",
         "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-colorspace", "bt709", "-color_primaries", "bt709",
         "-color_trc", "bt709", "-c:a", "copy", "-t", f"{total / fps:.3f}", out_path], stdin=subprocess.PIPE)
    shares = []
    for _ in range(total):
        ok1, f = film.read()
        ok2, p = processed.read()
        if not (ok1 and ok2):
            break
        frame, share = compose(f, p, gain)
        shares.append(share)
        encoder.stdin.write(frame.tobytes())
    encoder.stdin.close()
    if encoder.wait():
        sys.exit("ffmpeg failed")
    print(f"{len(shares)} frames written, median {100 * np.median(shares):.1f}% of the picture taken from the processed clip")


if __name__ == "__main__":
    main()
