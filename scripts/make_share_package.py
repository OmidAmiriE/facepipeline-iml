"""
Builds a folder (and a .zip of it) to send to testers: the app and its setup files, without your recordings,
trained models, edits, backups, notes or downloaded model caches.

    python scripts/make_share_package.py                         -> dist/FacePipeline/ and dist/FacePipeline.zip
    python scripts/make_share_package.py --model models/my.joblib  -> the same, with your trained model inside

The package has two setups:
  Setup.cmd                    everything: record, analyse, correct, train, live (about 2 GB to install)
  Setup (use given model).cmd     only what is needed to use a model you send: open audio/video, Model face,
                               the 3D face, sending, live mode without the camera (smaller and quicker)
Testers run one of them once, then start the app with "Start FacePipeline.cmd". See the README.txt.
"""

import argparse
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist" / "FacePipeline"

INCLUDE = [  # (source, destination in the package)
    ("facepipeline", "facepipeline"),
    ("scripts/run_enrollment_panel.py", "scripts/run_enrollment_panel.py"),
    ("scripts/train_personalized.py", "scripts/train_personalized.py"),
    ("scripts/extract_blendshapes.py", "scripts/extract_blendshapes.py"),
    ("scripts/download_models.py", "scripts/download_models.py"),
    ("assets", "assets"),
    ("face_landmarker_v2_with_blendshapes.task", "face_landmarker_v2_with_blendshapes.task"),
    ("prompts/script_01_classic.txt", "script_to_read.txt"),
]
ENV = ".venv"  # the Python environment the setups create, inside the package folder
RHUBARB = Path(os.environ["RHUBARB_DIR"]) if os.environ.get("RHUBARB_DIR") else None

# Only what using a trained model needs: speech emotion + voice features (from the audio), the model, the 3D face.
# Left out: Whisper (transcripts), MediaPipe (face tracking, live camera), HSEmotion (face emotion), VADER.
REQUIREMENTS_MODEL = """\
# Installed by "Setup (use given model).cmd" (PyTorch CPU build is installed first, separately).
numpy
opencv-python
sounddevice
soundfile
pillow
speechbrain
opensmile
scikit-learn==1.7.2  # must match the version the models were saved with
huggingface_hub>=0.34,<1.0  # SpeechBrain 1.1 can't read huggingface_hub 1.x/2.x "file not found" errors
transformers>=4.40,<4.58    # the speech-emotion model (wav2vec2) needs it; 4.58+ needs huggingface_hub 1.x
joblib
moderngl
audiotsm  # playback speed with the pitch kept
"""

REQUIREMENTS = """\
# Installed by Setup.cmd (PyTorch CPU build is installed first, separately).
numpy
opencv-python
sounddevice
soundfile
pillow
mediapipe
speechbrain
openai-whisper
stable-ts
opensmile
vaderSentiment
hsemotion
timm>=0.9,<0.10
scikit-learn==1.7.2  # must match the version the models were saved with
huggingface_hub>=0.34,<1.0  # SpeechBrain 1.1 can't read huggingface_hub 1.x/2.x "file not found" errors
transformers>=4.40,<4.58    # the speech-emotion model (wav2vec2) needs it; 4.58+ needs huggingface_hub 1.x
joblib
moderngl
audiotsm  # playback speed with the pitch kept
"""

SETUP_CMD = r"""@echo off
setlocal
cd /d "%~dp0"
echo.
echo  FacePipeline setup - installs everything into the .venv folder here (about 2 GB, 10-20 minutes).
echo.
set "PY="
py -3.10 -c "import sys" >nul 2>&1 && set "PY=py -3.10"
if not defined PY py -3.11 -c "import sys" >nul 2>&1 && set "PY=py -3.11"
if not defined PY (
  echo  Python 3.10 or 3.11 was not found. Install it from https://www.python.org/downloads/
  echo  ^(tick "Add python.exe to PATH" in the installer^) and run Setup.cmd again.
  pause
  exit /b 1
)
%PY% -m venv .venv || goto :fail
call .venv\Scripts\activate.bat || goto :fail
python -m pip install --upgrade pip || goto :fail
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu || goto :fail
python -m pip install -r requirements.txt || goto :fail
echo.
echo  Downloading the analysis models now, so the first analysis doesn't have to...
python scripts\download_models.py
where ffmpeg >nul 2>&1
if errorlevel 1 (
  echo.
  echo  ffmpeg was not found. Installing it with winget...
  winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
  echo  If that did not work, install ffmpeg yourself: https://www.gyan.dev/ffmpeg/builds/ and add it to PATH.
)
echo.
echo  Done. Start the app with "Start FacePipeline.cmd".
pause
exit /b 0
:fail
echo.
echo  Setup failed - check the error messages above.
pause
exit /b 1
"""

SETUP_MODEL_CMD = (SETUP_CMD
                   .replace("installs everything into the .venv folder here (about 2 GB, 10-20 minutes).",
                            "installs what is needed to use a trained model (about 1.5 GB, 5-15 minutes).")
                   .replace("scripts\\download_models.py", "scripts\\download_models.py --model-only")
                   .replace("-r requirements.txt || goto :fail",
                            "-r requirements-model.txt || goto :fail\n"
                            "python -c \"import json; p='settings.json'; s=json.load(open(p)); "
                            "s.update(skip_text_emotion=True, skip_face_emotion=True); "
                            "json.dump(s, open(p, 'w'), indent=2)\" || goto :fail"))

DELETE_ENV_CMD = r"""@echo off
cd /d "%~dp0"
if not exist .venv (
  echo There is no .venv folder here - nothing to delete.
  pause
  exit /b 0
)
echo.
echo  This deletes the .venv folder (the installed Python environment, about 2 GB).
echo  Your recordings, models and settings are kept. Run a Setup again to reinstall.
echo.
choice /m "Delete .venv now"
if errorlevel 2 exit /b 0
rmdir /s /q .venv
if exist .venv (
  echo  Could not delete everything - close FacePipeline and try again.
) else (
  echo  Deleted.
)
pause
"""

START_CMD = r"""@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Run Setup.cmd first.
  pause
  exit /b 1
)
.venv\Scripts\python.exe scripts\run_enrollment_panel.py
if errorlevel 1 pause
"""

README = """\
FacePipeline - test version
===========================

Needs: Windows 10/11, Python 3.10 or 3.11 (python.org), an internet connection the first time,
and about 3 GB of free disk space. A webcam is only needed for recording or for the live mode's camera.

1. Install Python 3.10 or 3.11 from https://www.python.org/downloads/ (tick "Add python.exe to PATH").
2. Run ONE of the two setups (each installs into the .venv folder inside this folder, and installs
   ffmpeg if it is missing):
     Setup.cmd                  - everything: record, analyse, correct, train a model, live mode.
     Setup (use given model).cmd   - only for using the model you were sent (smaller and quicker).
3. Start the app with "Start FacePipeline.cmd".

Using the model you were sent: it is in the "models" folder and already selected. Open an audio or video
file with "Load existing take", make sure "Use model" is ticked, then tick "Model face (from audio)". The face
follows the sound; you can edit the emotion and the face values. "Go live" runs it on your voice as you speak.
With "Setup (use given model).cmd", recording new takes, analysing them, the live camera and the word-based
emotion are not available - use Setup.cmd for those.

The setup also downloads the speech, transcript and face-emotion models (a few hundred MB), so the app
works offline afterwards. If that download was interrupted, the app fetches the missing model the first
time it needs it.

Recordings and trained models are saved in the "recordings" and "models" folders here.
script_to_read.txt has a short script with passages for different emotions.

To remove the installed environment (.venv, about 2 GB) but keep your recordings and models, run
"Delete environment.cmd". To uninstall completely, delete this folder.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="a trained model (.joblib) to include and select for testers")
    ap.add_argument("--rhubarb", help="Rhubarb folder (or set RHUBARB_DIR)")
    ap.add_argument("--out", help="package folder (default dist/FacePipeline); the zip goes next to it")
    args = ap.parse_args()
    global OUT
    if args.out:
        OUT = Path(args.out).resolve()
    if (OUT / ENV).exists() or (OUT / ".venv").exists():
        sys.exit(f"{OUT} has an installed environment (someone ran Setup there) - build into another folder with --out.")
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.bak*")
    for src, dst in INCLUDE:
        s, d = ROOT / src, OUT / dst
        if not s.exists():
            print(f"  (skipped, not found: {src})")
            continue
        d.parent.mkdir(parents=True, exist_ok=True)
        if s.is_dir():
            shutil.copytree(s, d, ignore=ignore)
        else:
            shutil.copy2(s, d)
    for empty in ("recordings", "models", "edits"):
        (OUT / empty).mkdir(exist_ok=True)
    first_glb = next((p for p in sorted((OUT / "assets").glob("*.glb"))), None) if (OUT / "assets").exists() else None
    settings = {
        "window_seconds": 0.5,
        "hop_seconds": 0.25,
        "face_model_path": f"assets/{first_glb.name}" if first_glb else "",
        "openface_exe": None,
    }
    if args.model:
        mp = Path(args.model)
        if not mp.exists():
            sys.exit(f"No model at {mp}")
        shutil.copy2(mp, OUT / "models" / mp.name)
        settings["model_path"] = f"models\\{mp.name}"
        print(f"  included model: {mp.name}")
    rh = Path(args.rhubarb) if args.rhubarb else RHUBARB
    if rh and rh.exists():
        # only what Rhubarb needs to run: rhubarb.exe, its res/ folder and its licence (no extras or tests)
        shutil.copytree(rh, OUT / "tools" / "rhubarb",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.bak*", "extras", "tests"))
        exe = next((p for p in (OUT / "tools" / "rhubarb").rglob("rhubarb.exe")), None)
        if exe:
            settings["rhubarb_exe"] = str(exe.relative_to(OUT)).replace("/", "\\")
    else:
        print("  (Rhubarb not found - the Rhubarb option will be unavailable for testers)")
    (OUT / "settings.json").write_text(json.dumps(settings, indent=2))
    (OUT / "requirements.txt").write_text(REQUIREMENTS)
    (OUT / "requirements-model.txt").write_text(REQUIREMENTS_MODEL)
    (OUT / "Setup.cmd").write_text(SETUP_CMD.replace("\n", "\r\n"), newline="")
    (OUT / "Setup (use given model).cmd").write_text(SETUP_MODEL_CMD.replace("\n", "\r\n"), newline="")
    (OUT / "Start FacePipeline.cmd").write_text(START_CMD.replace("\n", "\r\n"), newline="")
    (OUT / "Delete environment.cmd").write_text(DELETE_ENV_CMD.replace("\n", "\r\n"), newline="")
    (OUT / "README.txt").write_text(README)

    zip_path = OUT.parent / f"{OUT.name}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                z.write(p, Path("FacePipeline") / p.relative_to(OUT))
    size = zip_path.stat().st_size / 1e6
    print(f"Package: {OUT}\nZip: {zip_path} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
