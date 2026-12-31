# FacePipeline — Interactive Imitation Learning for Speech-Driven Facial Animation

> **Translating Communicative Cues into Expressive Robotic Movement via Imitation Learning**  
> MSc Creative Robotics Thesis — Creative Computing Institute (CCI), University of the Arts London (UAL)  
> Author: **Omid Amiri** · Supervisor: **Prof. Rebecca Fiebrink** · [Read the Thesis Report (PDF)](docs/thesis_report.pdf)

An **Interactive Machine Learning (IML)** desktop tool and live exhibition system that lets animators, performers, and roboticists teach a **personal speech-to-face model** by example—using corrections rather than code or massive retraining runs.

![FacePipeline Enrollment Panel](docs/images/enrollment_panel.png)
*The Enrollment Panel reviewing a speech take: captured video, valence–arousal circumplex pad, multimodal emotion estimates, live OpenGL 3D clay head preview with blendshape sliders, live pipeline graph, editable word-aligned transcript, and multi-track timeline. Video frame shown from the [RAVDESS](https://doi.org/10.1371/journal.pone.0196391) dataset (Livingstone & Russo, 2018, CC BY-NC-SA 4.0).*

---

## Motivation

Pretrained speech-to-face systems (e.g., Audio2Face, EmoFace) learn one average mapping from voice to face. When a practitioner wants a specific performer's expressive habits, timing, or stylization—whether for a 3D avatar or a physical robot face—manual edits never teach the model anything, and the next clip starts from the same generic baseline.

**FacePipeline** applies Interactive Machine Learning and Interactive Imitation Learning to bridge that gap:

1. **Enroll** a short video recording of a performer speaking (typically 2–15 minutes).
2. **Automatically analyze** facial movements (51 ARKit blendshapes + head pose), acoustic features, and multimodal emotion estimates (voice, face, optional FACS AUs, and optional transcript).
3. **Correct** the continuous valence–arousal emotion curve and individual blendshape sliders directly on a timeline.
4. **Train** two lightweight personal models (**k-Nearest Neighbours** or **Gaussian Process** regressors) in seconds—not hours.
5. **Drive new audio or live microphone input** with the personalized models, visualize Gaussian Process uncertainty ("Unfamiliar" track) on novel speech, refine outputs, and stream live over **UDP** to Unity, Blender, Unreal Engine, or robotic actuators.

---

## Pipeline Architecture

![FacePipeline Architecture](docs/images/pipeline_architecture.png)

The system separates **enrollment** (dashed region, requires video) from **inference** (voice-only, works offline or in real time):

| Stage | Module / Tool | Role |
|---|---|---|
| **Face Tracking** *(enrollment)* | MediaPipe Face Landmarker | Extracts 51 ARKit blendshapes + 3-axis head rotation (pitch, yaw, roll) |
| **Face Emotion** *(enrollment)* | HSEmotion (AffectNet) + optional OpenFace 2.2 | Estimates valence–arousal from video frames and interpretable EMFACS AU prototypes |
| **Voice Emotion** | SpeechBrain (`wav2vec2` IEMOCAP) | Sliding-window speech emotion recognition |
| **Voice Features** | openSMILE (`eGeMAPSv02`) | 25 acoustic Low-Level Descriptors (pitch, loudness, voice quality, formants) with configurable temporal context |
| **Transcript Emotion** *(optional)* | Whisper (`stable-ts`) + VADER / NRC VAD | Word-level timestamps, reference-script alignment, and lexical valence–arousal |
| **Personal Emotion Model** | `scikit-learn` (KNN or GP) | Maps voice features + voice/text emotion guesses → practitioner-corrected `(valence, arousal)` |
| **Personal Face Model** | `scikit-learn` (KNN or GP) | Maps voice features + emotion → 51 ARKit blendshapes + head pose (plus GP predictive uncertainty) |
| **Post-Processing & Output** | Rhubarb Lip Sync (optional), ModernGL, UDP | Blends mouth visemes, applies brow/overall boost and resting-face subtraction, renders a live 3D clay head, and streams UDP packets |

---

## Key Features

- **Enrollment & Correction Panel** (`facepipeline/panel/enrollment_panel.py`): Synchronized video/audio playback with pitch-preserving time-stretching (`audiotsm`), interactive valence–arousal circumplex editor, per-blendshape sliders, undo/redo, editable word-aligned transcripts, model comparison, and `.faceanim` project manifests.
- **Built-in 3D Face Preview** (`facepipeline/panel/face_view.py`): Hardware-accelerated `moderngl` off-screen clay renderer (with software fallback) supporting any ARKit-rigged `.glb` head.
- **Real-Time Voice Mode** (`facepipeline/live/live_session.py`): Streams live microphone audio through openSMILE + SpeechBrain + your trained Emotion & Face models with optional live camera comparison.
- **Interactive Exhibition Kiosk** (`exhibition/exhibit_app.py`): Built for the **UAL CCI Winter Festival**—starts from a blank face and lets visitors teach the emotion and face models live in real time, then immediately test the learned face using voice alone. See [exhibition/README.md](exhibition/README.md).
- **Blender Conversion Tools** (`blender_tools/`): Headless Blender scripts to convert generic FBX or Reallusion Character Creator (CC3/CC4) rigs into lightweight 52-ARKit-blendshape `.glb` heads.

---

## Quickstart

### Prerequisites
- **OS**: Tested on Windows 10/11 (core Python modules are cross-platform; `.cmd` launchers and optional OpenFace/Rhubarb `.exe` defaults target Windows).
- **Python**: **3.10 or 3.11** (required for dependency compatibility).
- **FFmpeg**: `ffmpeg` and `ffprobe` on `PATH` (e.g., `winget install Gyan.FFmpeg` on Windows, `brew install ffmpeg` on macOS, `sudo apt install ffmpeg` on Linux).

### Installation

#### Option A — Automated Windows Setup
Double-click `SetupNewPC.cmd` (creates `.venv`, installs PyTorch CPU + pinned dependencies, and downloads pretrained models).

#### Option B — Manual Setup (Any Platform)
```bash
# 1. Create and activate a Python 3.10 or 3.11 virtual environment
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

# 2. Install PyTorch (CPU build shown; or use the CUDA wheel for your GPU)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# 3. Install dependencies (or use requirements-inference.txt for inference-only)
pip install -r requirements.txt

# 4. Pre-download MediaPipe Face Landmarker, SpeechBrain, Whisper, and HSEmotion models
python scripts/download_models.py
```

### Optional Setup
- **3D Head Preview**: Place any ARKit-rigged `.glb` head in `assets/` (see [assets/README.md](assets/README.md)) and select it via **Choose head (.glb)** in the panel.
- **Local Configuration**: Copy [settings.example.json](settings.example.json) to `settings.json` (gitignored) or configure paths inside the panel's **Settings** dialog.
- **Optional External Tools**:
  - **Rhubarb Lip Sync**: Download from [DanielSWolf/rhubarb-lip-sync](https://github.com/DanielSWolf/rhubarb-lip-sync/releases) and set `rhubarb_exe` in Settings (or `RHUBARB_EXE`).
  - **OpenFace 2.2** *(FACS Action Units)*: Set `openface_exe` in Settings (or `OPENFACE_EXE`).
  - **NRC VAD Lexicon** *(replaces VADER fallback)*: Request from [Saif Mohammad's NRC VAD page](http://saifmohammad.com/WebPages/nrc-vad.html) and set `nrc_vad_lexicon_path` in Settings.

---

## Usage

### 1. Enrollment, Correction & Training Panel
```bash
python scripts/run_enrollment_panel.py
# Or on Windows: double-click OpenPanel.cmd
```
- Click **Record take** (or **Load existing take** / **Open project**) to analyze a video.
- Edit the emotion curve on the circumplex pad and adjust blendshape sliders.
- Click **Save edits**, then **Train model** to fit personal Emotion and Face models (`models/*.joblib`).
- Tick **Model face (from audio)** on any unseen audio clip, or click **Go live** to drive the face from your microphone.

### 2. Interactive Exhibition Kiosk
```bash
python exhibition/exhibit_app.py
# Or on Windows: double-click exhibition\OpenExhibition.cmd
```
See [exhibition/README.md](exhibition/README.md) for kiosk controls, staff shortcuts, and offline video-based testing (`exhibition/test_with_videos.py`).

### 3. CLI Utilities
```bash
# Record an enrollment take (or re-run analysis passes with --reprocess)
python scripts/record_enrollment.py --seconds 30 --out take_01
python scripts/record_enrollment.py --reprocess recordings/take_01.mp4

# Train a personalized model from one or more corrected .faceanim projects
python scripts/train_personalized.py recordings/take_01.faceanim --out models/my_model.joblib

# Live webcam MediaPipe -> Unity UDP streaming
python scripts/run_live_capture.py --udp-ip 127.0.0.1 --udp-port 9000

# Verify UDP receiver connectivity (sends test jaw/smile/blink animation for 6s)
python scripts/test_unity_send.py --ip 127.0.0.1 --port 9000

# Prepare labeled evaluation takes from local RAVDESS or CREMA-D datasets
python scripts/make_ravdess_take.py path/to/RAVDESS/Actor_01 --reps 1 --name ravdess_a01_train
python scripts/prepare_crema.py --src path/to/CREMA-D/VideoFlash --actor 1001
```

---

## Real-Time UDP Output Protocol

When **Send** is enabled in the panel (or via `scripts/run_live_capture.py`), FacePipeline emits one UTF-8 UDP datagram per frame (default `127.0.0.1:9000`):

```text
jawOpen:0.4210|mouthSmileLeft:0.6150|mouthSmileRight:0.6020|...|HeadRotation:2.150,-4.800,0.410
```

- Blendshape keys follow **ARKit naming** with values clamped to `0.0000`–`1.0000`.
- When head streaming is enabled, `HeadRotation:pitch,yaw,roll` is appended in degrees (±30° range).
- Any receiver in Unity, Unreal Engine, Blender, or a robot motor controller can parse the pipe-delimited `key:value` pairs directly.

---

## Research Summary

In an initial qualitative evaluation with two practitioners experienced in 3D/VR animation (see [docs/thesis_report.pdf](docs/thesis_report.pdf)):

- **Core IML loop validated**: Both participants agreed that their corrections shaped the model as expected (rated **8/10** and **7/10** on responsiveness).
- **Contrasting overall experiences**: Creativity Support Index scores were **90/100** (P1) and **33/100** (P2), revealing that the main barriers were developer-oriented UI ergonomics, visual fidelity of the preview mesh, and lack of direct DAW/3D-suite plugin integration—rather than the interactive teaching concept itself.
- **Takeaway**: Small, fast personal models are a compelling complement to large pretrained speech-to-face systems, and can extend directly to expressive physical robot faces via blendshape/FACS-to-actuator mapping.

Additional design notes on voice vs. face emotion fusion are documented in [docs/voice_vs_face_emotion.md](docs/voice_vs_face_emotion.md).

---

## Repository Structure

```text
facepipeline/
├── facepipeline/                # Core Python package
│   ├── config.py                # Shared constants and local settings loader
│   ├── io.py                    # CSV/JSON/.faceanim project I/O
│   ├── audio_features/          # openSMILE eGeMAPS LLD extraction
│   ├── capture/                 # Webcam/mic recording, timing sync, live overlay, Unity UDP
│   ├── emotion/                 # SpeechBrain SER, HSEmotion, EMFACS, NRC VAD / VADER
│   ├── facial_au/               # MediaPipe 51 blendshapes + OpenFace AU extraction
│   ├── lipsync/                 # Rhubarb Lip Sync viseme-to-ARKit mixer
│   ├── live/                    # Real-time microphone/camera inference engine
│   ├── models/                  # Personalized KNN & Gaussian Process emotion/face models
│   ├── panel/                   # Tkinter review/correction UI, OpenGL 3D view, audio stretcher
│   └── speech_to_text/          # Whisper (stable-ts) transcription & script alignment
├── exhibition/                  # Live interactive kiosk app (CCI Winter Festival)
├── scripts/                     # CLI entry points, model downloader, dataset prep tools
├── blender_tools/               # Standalone Blender (bpy) FBX -> ARKit .glb utilities
├── prompts/                     # Public-domain reading scripts for enrollment & exhibition
├── assets/                      # Place ARKit-rigged .glb heads here (see assets/README.md)
└── docs/                        # Architecture diagram, UI screenshot, thesis report PDF, notes
```

---

## Citation

If you build on this work, please cite:

```bibtex
@mastersthesis{amiri2026facepipeline,
  author  = {Omid Amiri},
  title   = {Translating Communicative Cues into Expressive Robotic Movement via Imitation Learning},
  school  = {Creative Computing Institute, University of the Arts London},
  year    = {2026},
  month   = nov,
  type    = {MSc Creative Robotics Final Project Report},
  url     = {https://github.com/OmidAmiriE/facepipeline-iml}
}
```

---

## License & Third-Party Notices

The source code in this repository is released under the **MIT License** — see [LICENSE](LICENSE).

External libraries, pretrained models, and optional tools (MediaPipe, SpeechBrain/IEMOCAP, Whisper, openSMILE, HSEmotion/AffectNet, OpenFace, Rhubarb Lip Sync, NRC VAD Lexicon, VADER) are downloaded separately and remain governed by their own licenses (several carry research-only or non-commercial restrictions). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) before commercial deployment.
