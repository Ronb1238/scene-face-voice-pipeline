"""
Isolate the target's voice from recordings of conversations.

How it works
  1. Every audio/video file in the input folder is converted with FFmpeg.
  2. pyannote Community-1 works out who speaks when ("diarization").
  3. Each speaker is compared with a short reference clip of the target, so the
     script knows which speaker is him.
  4. Only the parts where the target talks alone (no one talking over him) are kept,
     cut from the original-quality audio.

Output (in --out, default PROJECT_DIR\\Voice Output)
  target_clips\\<recording>_001.wav ...  one file per stretch of speech: training material
  target_joined\\<recording>_target.wav      all of the target's speech from one recording, for listening
  speakers\\<recording>\\SPEAKER_xx_score_0.72.wav   everything each person says alone, one file each
  report.csv                           every speaker in every recording with its score

Run without a reference first to get one file per speaker, find the target's, trim a clean
10-60 s clip of him into the reference folder, and run again.

Usage
  python isolate_voice.py                       (uses the default folders)
  python isolate_voice.py --input X --reference Y --out Z --threshold 0.45"""

import argparse
import csv
import os
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", module="pyannote")

import numpy as np
import soundfile as sf
import torch

PROJECT = Path(os.environ.get("PROJECT_DIR", "."))
MEDIA_EXT = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma", ".amr",
             ".mp4", ".mov", ".mkv", ".avi", ".wmv", ".3gp", ".webm", ".mts", ".m2ts", ".mpg", ".mpeg", ".vob"}
ANALYSIS_SR = 16000


def ffmpeg_to_wav(src: Path, dst: Path, sample_rate=None):
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "1"]
    if sample_rate:
        cmd += ["-ar", str(sample_rate)]
    cmd += ["-c:a", "pcm_s16le" if sample_rate else "pcm_s24le", str(dst)]
    subprocess.run(cmd, check=True)


def load(path: Path):
    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    return data, sr


def find_media(folder: Path, skip: Path = None):
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in MEDIA_EXT:
            if skip and skip in p.parents:
                continue
            yield p


def get_token(cli_token):
    return cli_token or os.environ.get("HF_TOKEN") or None  # None = use `hf auth login` cache


def load_models(token, device):
    from pyannote.audio import Inference, Model, Pipeline

    print("Loading diarization model (pyannote Community-1)...")
    try:
        pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1", token=token)
    except Exception as e:
        sys.exit(
            "\nCould not load pyannote/speaker-diarization-community-1.\n"
            "  1. Make a Hugging Face account and accept the terms at\n"
            "     https://huggingface.co/pyannote/speaker-diarization-community-1\n"
            "  2. Create a read token at https://huggingface.co/settings/tokens\n"
            "  3. Run:  hf auth login   (or set the HF_TOKEN environment variable)\n"
            f"\nOriginal error: {e}")
    pipeline.to(device)

    print("Loading speaker-matching model (WeSpeaker ResNet34)...")
    emb_model = Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM", token=token)
    embedder = Inference(emb_model, window="whole")
    embedder.to(device)
    return pipeline, embedder


def embed(embedder, wave16, start=None, end=None):
    from pyannote.core import Segment

    file = {"waveform": torch.from_numpy(wave16).unsqueeze(0), "sample_rate": ANALYSIS_SR}
    if start is None:
        v = embedder(file)
    else:
        end = min(end, len(wave16) / ANALYSIS_SR)
        if end - start < 0.3:
            return None
        v = embedder.crop(file, Segment(start, end))
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    return v / (np.linalg.norm(v) + 1e-9)


def speaker_embedding(embedder, wave16, timeline, max_pieces=20, min_len=1.5):
    pieces = sorted([s for s in timeline if s.duration >= min_len], key=lambda s: -s.duration)[:max_pieces]
    if not pieces:
        pieces = sorted(timeline, key=lambda s: -s.duration)[:max_pieces]
        pieces = [s for s in pieces if s.duration >= 0.5]
    if not pieces:
        return None
    vecs = [(embed(embedder, wave16, s.start, s.end), s.duration) for s in pieces]
    vecs = [e * d for e, d in vecs if e is not None]
    if not vecs:
        return None
    v = np.sum(vecs, axis=0)
    return v / (np.linalg.norm(v) + 1e-9)


def write_clip(path, audio, sr):
    sf.write(str(path), audio, sr, subtype="PCM_24")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=PROJECT / "Audio Files", help="folder with recordings (searched recursively)")
    ap.add_argument("--reference", type=Path, default=PROJECT / "Voice Reference", help="folder with 1+ clips of ONLY the target talking")
    ap.add_argument("--out", type=Path, default=PROJECT / "Voice Output")
    ap.add_argument("--threshold", type=float, default=0.45, help="minimum similarity to count a speaker as the target (0-1)")
    ap.add_argument("--margin", type=float, default=0.15, help="the target must beat the next speaker by this much, else the file is skipped")
    ap.add_argument("--min-clip", type=float, default=1.0, help="drop the target pieces shorter than this many seconds")
    ap.add_argument("--max-speakers", type=int, default=None, help="optional hint: most people talking in a recording")
    ap.add_argument("--token", default=None, help="Hugging Face token (else HF_TOKEN or `hf auth login`)")
    args = ap.parse_args()

    if not args.input.exists():
        sys.exit(f"Input folder not found: {args.input}")
    recordings = list(find_media(args.input, skip=args.reference))
    if not recordings:
        sys.exit(f"No audio or video files found in {args.input}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  |  {len(recordings)} recording(s)")
    pipeline, embedder = load_models(get_token(args.token), device)

    # ---- the target's reference voice ----
    ref_vec = None
    refs = list(find_media(args.reference)) if args.reference.exists() else []
    tmp = Path(tempfile.mkdtemp(prefix="isolate_voice_"))
    if refs:
        vecs = []
        for i, r in enumerate(refs):
            w = tmp / f"ref_{i}.wav"
            ffmpeg_to_wav(r, w, ANALYSIS_SR)
            wave, _ = load(w)
            vecs.append(embed(embedder, wave))
            print(f"  reference: {r.name} ({len(wave) / ANALYSIS_SR:.0f}s)")
        ref_vec = np.stack(vecs)  # one row per reference; a speaker's score is its best match
    else:
        print(f"\nNo reference clip in {args.reference}.\n"
              "Saving one file per speaker only (in 'speakers'). Find the target's, trim a 10-60 s clip of him\n"
              "into that folder, and run again.\n")

    out = args.out
    for sub in ("target_clips", "target_joined", "speakers"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    if ref_vec is not None:  # start the target's output fresh so old runs can't mix in
        for sub in ("target_clips", "target_joined"):
            for old in (out / sub).glob("*.wav"):
                old.unlink()
    report_rows = []
    total_target = 0.0
    unsure, failed = [], []

    for n, rec in enumerate(recordings, 1):
        stem = rec.stem.replace(" ", "_")
        print(f"\n[{n}/{len(recordings)}] {rec.name}")
        w16, wfull = tmp / "a16.wav", tmp / "afull.wav"
        try:
            ffmpeg_to_wav(rec, w16, ANALYSIS_SR)
            ffmpeg_to_wav(rec, wfull)
        except subprocess.CalledProcessError:
            print("  ! FFmpeg could not read this file, skipping")
            continue
        wave16, _ = load(w16)
        full, full_sr = load(wfull)

        if len(wave16) < 2 * ANALYSIS_SR:
            print("  Shorter than 2 s, skipping")
            continue
        try:
            kw = {"max_speakers": args.max_speakers} if args.max_speakers else {}
            result = pipeline({"waveform": torch.from_numpy(wave16).unsqueeze(0), "sample_rate": ANALYSIS_SR}, **kw)
            diar = getattr(result, "speaker_diarization", result)
            speakers = diar.labels()
        except Exception as e:
            print(f"  ! Failed on this file ({e}), skipping")
            failed.append(rec.name)
            continue
        print(f"  {len(speakers)} speaker(s) found")

        scores = {}
        for spk in speakers:
            tl = diar.label_timeline(spk)
            v = speaker_embedding(embedder, wave16, tl)
            scores[spk] = float(np.max(ref_vec @ v)) if (v is not None and ref_vec is not None) else float("nan")
            talk = tl.duration()

            # everything this person says alone (overlaps removed), one file per speaker
            from pyannote.core import Timeline
            rest = Timeline([s for o in speakers if o != spk for s in diar.label_timeline(o)]).support()
            solo = tl.support().extrude(rest) if len(rest) else tl.support()
            gap = np.zeros(int(0.3 * full_sr), dtype=np.float32)
            parts = []
            for s in solo:
                if s.duration >= 0.3:
                    parts += [full[int(s.start * full_sr):int(s.end * full_sr)], gap]
            sc = "" if np.isnan(scores[spk]) else f"_score_{scores[spk]:.2f}"
            pdir = out / "speakers" / stem
            pdir.mkdir(parents=True, exist_ok=True)
            if parts:
                write_clip(pdir / f"{spk}{sc}.wav", np.concatenate(parts), full_sr)
            report_rows.append([rec.name, spk, f"{talk:.1f}", "" if np.isnan(scores[spk]) else f"{scores[spk]:.3f}"])
            print(f"    {spk}: talks {talk:6.1f}s  similarity to the target {sc[7:] or 'n/a'}")

        if ref_vec is None:
            continue

        ranked = sorted([s for s in speakers if not np.isnan(scores[s])], key=lambda s: -scores[s])
        if not ranked or scores[ranked[0]] < args.threshold:
            best = scores[ranked[0]] if ranked else float("nan")
            print(f"  No speaker reached the threshold ({args.threshold}); best was {best:.2f}. Nothing saved for this file.")
            continue
        target_spk = [ranked[0]]  # only one match per recording
        if len(ranked) > 1 and scores[ranked[0]] - scores[ranked[1]] < args.margin:
            print(f"  Unsure: {ranked[0]} ({scores[ranked[0]]:.2f}) and {ranked[1]} ({scores[ranked[1]]:.2f}) "
                  f"are too close. Nothing saved; listen to the files in 'speakers'.")
            unsure.append(rec.name)
            continue
        for row in report_rows:
            if row[0] == rec.name:
                row.append("yes" if row[1] in target_spk else "")

        from pyannote.core import Timeline
        target_tl = Timeline([s for spk in target_spk for s in diar.label_timeline(spk)]).support()
        others = Timeline([s for spk in speakers if spk not in target_spk for s in diar.label_timeline(spk)]).support()
        clean = target_tl.extrude(others) if len(others) else target_tl  # drop overlaps with other people
        pieces = [s for s in clean.support() if s.duration >= args.min_clip]

        joined, gap = [], np.zeros(int(0.3 * full_sr), dtype=np.float32)
        for i, s in enumerate(pieces, 1):
            a = full[int(s.start * full_sr):int(s.end * full_sr)]
            write_clip(out / "target_clips" / f"{stem}_{i:03d}.wav", a, full_sr)
            joined += [a, gap]
        secs = sum(s.duration for s in pieces)
        total_target += secs
        if joined:
            write_clip(out / "target_joined" / f"{stem}_target.wav", np.concatenate(joined), full_sr)
        print(f"  Saved {len(pieces)} clips, {secs / 60:.1f} min of the target")

    with open(out / "report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["recording", "speaker", "talk_seconds", "similarity_to_target", "is_target"])
        w.writerows(report_rows)

    print(f"\nDone. Output in {out}")
    if ref_vec is not None:
        print(f"Total of the target's solo speech: {total_target / 60:.1f} min (goal: 20-30 min after cleanup)")
    if unsure:
        print(f"\n{len(unsure)} file(s) skipped because two speakers sounded too alike:")
        for u in unsure:
            print("  ", u)
    if failed:
        print(f"\n{len(failed)} file(s) failed:")
        for u in failed:
            print("  ", u)


if __name__ == "__main__":
    main()
