# Scene Face and Voice Pipeline

[![Side by side demo: the original scene on the left, the result on the right](demo/preview.webp)](demo/demo.mp4)

**[Watch the demo with sound (32 seconds)](demo/demo.mp4)**. The original film is on the left and the result is on the right. The last scene is in Hebrew and plays twice: first with the new voice, then with the original voice. The faces and voice on the right are AI generated.

A set of Python tools that place one person's face, and optionally their voice, onto a chosen actor in existing film scenes. Everything runs on one home computer with an 8 GB graphics card, and no online AI service is used.

I built it to make a private birthday film for a family member. The finished film is 18 minutes 50 seconds long and has 11 scenes. This repository contains the code and the short demo above. The full film, photos, recordings and trained models are private and are not included.

## The problem

Ready-made face swap and voice conversion programs do well on a short clip of one person facing the camera. Real film scenes are harder:

- Several people are on screen, and the program swaps the wrong one or none.
- The swapped face shakes, flickers behind glasses, or looks pasted on.
- When people talk to each other, the wrong person's lines get converted.
- Each extra save makes the picture a little paler.
- The source material is messy: old family photos, home videos, and recordings with several people talking.

These tools handle the work around the AI models: choosing good data, following the right actor, blending the result, and measuring whether a change helped.

## How it works

**1. Choose the photos (`photos/`)**
The scripts find every face, work out which person appears most often, and grade each photo for size, sharpness, light, head angle and anything covering the face. They only make copies, so the originals are never changed.

**2. Collect faces from video (`face/pick_video_faces.py` and related scripts)**
These keep sharp, varied faces of the right person, remove near duplicates, and balance the head angles.

**3. Follow the actor (`face/track_detect.py`, `track_link.py`, `ff_actor.py`, `run_actor.py`)**
The scripts find every face in every frame, join the faces into tracks, and group the tracks by person. I check the groups on a picture sheet and choose the actor. The swap is then applied to exactly that face in each frame.

**4. Blend the face (`face/assemble.py`)**
Optical flow averages the swap across neighbouring frames, so shaking cancels out and real movement stays. Colour, softness and film grain are matched to the shot.

**5. Protect the picture (`face/compose_from_original.py`)**
Every final frame starts as the original film frame. Only the changed face area is laid on top, and the result is saved once.

**6. Build the voice (`voice/`)**
`isolate_voice.py` splits recordings by speaker and keeps only the parts where the right person talks alone. For each scene, other scripts work out which lines belong to the character by combining voice matching with lip movement. `convert_lines.py` then converts only those lines and mixes them back with the original music and effects.

**7. Measure (`voice/score_likeness.py`, `voice/score_clarity.py`)**
These compare model versions on likeness to the person, how many letters a speech recognition model hears differently, and how much high-frequency detail is left.

## Results

| What | Result |
|---|---|
| Finished film | 18:50, 11 scenes |
| Photos | 393 checked, 9 used |
| Faces found in 21 minutes of home video | About 11,800, 34 used |
| Voice recordings | About 12 hours processed, 66 minutes (1,766 clips) used for the final model |
| Voice models trained and compared | 9 |
| Picture outside the face, compared with the original film | Within about 1 brightness step out of 255 |

**What I learned from the numbers**

- **Clean data beat more data.** A voice model trained on 66 clean minutes was better than one trained on 104 mixed minutes.
- **One sample per shot was not enough.** An early version checked one frame per shot and skipped 175 of 235 seconds in one scene. Checking every frame fixed the cause.
- **A steadier result can be a worse one.** One fix removed the shaking, but likeness fell from 0.68 to 0.40. I redid it and reached 0.58 while keeping the face steady. After that I measured likeness for every fix.
- **Longer training stopped helping.** Going from 15,000 to 40,000 steps raised average likeness from 0.79 to 0.81 over 6 takes each, with no gain in clarity. I kept the shorter model because I could not hear a difference.

Likeness is a similarity score from a recognition model, where 1.0 is identical. Face and voice scores come from different models, so they cannot be compared with each other.

## Limits

- Side views and very distant faces are still weak. In a few shots I left the original actor.
- The converted voice is somewhat muffled. The speech model heard almost half the letters differently on the one difficult test clip I measured.
- Automatic speaker detection is not reliable in fast conversations. For one scene I marked the times by hand, and `snap_times.py` matched them to the exact speech.
- Choosing the right actor still needs a person to check the picture sheets.

## Tech stack

- **Language:** Python, with FFmpeg for video and audio
- **Face:** FaceFusion 3.9.2, InsightFace, OpenCV, ONNX Runtime
- **Voice:** Seed-VC v2, pyannote.audio, CAM++ and WeSpeaker voice matching, PyTorch
- **Checks:** CLIP for photo tags, a Hebrew Whisper model for clarity
- **Hardware used:** NVIDIA RTX 3070 (8 GB), 32 GB memory, Windows 10

I designed the pipeline, chose the methods, tested every result and made the decisions, and built the code with the help of an AI coding assistant. The face and voice models themselves are existing open source projects by other people.

## How to run it

The scripts were written for Windows and an NVIDIA graphics card. They have not been tested on Linux or macOS.

**1. Install the outside programs**

- [FFmpeg](https://ffmpeg.org), available on the PATH
- [FaceFusion 3.9.2](https://github.com/facefusion/facefusion), with its virtual environment in a folder named `env`
- [Seed-VC](https://github.com/Plachtaa/seed-vc), also with its virtual environment in `env`

FaceFusion, Seed-VC and pyannote need different package versions, so give each its own environment. The packages for the other scripts are listed in `requirements.txt`. The pyannote models also need a free Hugging Face account and accepted terms. Sign in with `hf auth login`, so no token is stored in the code.

**2. Set the folders (PowerShell)**

```powershell
$env:PROJECT_DIR    = "D:\my_project"
$env:FACEFUSION_DIR = "D:\tools\facefusion"
$env:SEEDVC_DIR     = "D:\tools\seed-vc"
```

`PROJECT_DIR` should contain `Photo Files`, `Audio Files`, `Voice Reference` and `source_faces`. The scripts create the other folders.

**3. Sort the photos**

```powershell
python photos\1_find_faces.py
python photos\2_tag_faces.py
python photos\3_sort_photos.py
```

**4. Swap a face in one scene**

Run these with FaceFusion's Python. Start `track_detect.py` from inside the FaceFusion folder, and use full paths there.

```powershell
python face\track_detect.py scene.mp4 faces.pkl
python face\track_link.py groups faces.pkl "$env:PROJECT_DIR\tracks\scene1"
python face\track_link.py pick faces.pkl "$env:PROJECT_DIR\tracks\scene1" "0"
python face\run_actor.py scene1 scene.mp4
python face\compose_from_original.py scene.mp4 swapped.mp4 final.mp4
```

After `groups`, open `sheet_groups.jpg` and pass the number of the actor's group to `pick`.

**5. Prepare and convert a voice**

```powershell
python voice\isolate_voice.py
$env:VOICE_CKPT = "D:\models\my_voice.pth"
$env:VOICE_REF  = "D:\models\reference.wav"
python voice\convert_lines.py vocals.wav instrumental.wav work out.wav "1.2-4.6,9.8-14.3"
```

Train the voice model with Seed-VC's own training script, using the clips from `isolate_voice.py`. Split the scene's sound into `vocals.wav` and `instrumental.wav` with any vocal separation tool first.

Each script explains its own options at the top of the file.

## Responsible use

Use these tools only with the permission of the person whose face or voice is used, and do not present the result as real. The film clips in the demo belong to their owners and are shown only to demonstrate the technique. FaceFusion, Seed-VC and the models have their own licences, which you need to follow.
