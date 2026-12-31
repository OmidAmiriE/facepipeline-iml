# FacePipeline — Interactive Exhibition Mode

A simplified full-screen kiosk built on top of `facepipeline`, created for the **UAL Creative Computing Institute (CCI) Winter Festival**.

Visitors see two 3D clay faces side by side:
- **Left ("Your face")**: Live webcam face tracking via MediaPipe (visual reference only).
- **Right ("The face from your voice")**: Driven by the live-learned emotion and face models. A live indicator always shows whether the camera is active (teaching) or voice-only (listening).

## How It Works

The exhibition starts with a **blank model** (neutral face, neutral feeling) and learns in real time with zero retraining wait:

1. **Listening (default)**: Voice only (no camera). Audio drives the learned emotion model → face model. Visitors can drag the dot on the valence–arousal map to explore feelings without altering the model.
2. **Teaching ("Start teaching")**: Records up to `max_record_seconds` (default 45 s). The target emotion blends the visitor's facial expression (HSEmotion) and voice guess (or the dragged dot), while both the emotion model and face model store live lessons (`emotion_lessons.npz`, `face_lessons.npz`).
3. Immediately after stopping, the right-hand face returns to **voice-only mode**, reflecting what it just learned.

## Running the Exhibition

```bash
python exhibition/exhibit_app.py
# Or on Windows: double-click exhibition\OpenExhibition.cmd
```

To customize settings (camera index, 3D head `.glb`, fullscreen, microphone gate, recording consent), copy [exhibit_settings.example.json](exhibit_settings.example.json) to `exhibition/exhibit_settings.json` (gitignored).

### Finding the Right Camera (Windows)
```bash
python exhibition/find_camera.py
# Or double-click exhibition\FindCamera.cmd
```

### Offline Demo / Testing with Two Videos
Feed two local `.mp4` videos (phase 1 trains as a simulated visitor; phase 2 plays back voice-only) without modifying real exhibition lessons or recordings:
```bash
python exhibition/test_with_videos.py path/to/train.mp4 path/to/play.mp4
# Add --retrain to ignore cached lessons in exhibition/test_run/
```

## Operator Keyboard Shortcuts

| Shortcut | Action |
|---|---|
| `Space` | Start / stop teaching |
| `Esc` | Toggle fullscreen |
| `Ctrl+H` *(or triple-tap top-right gear)* | Toggle staff menu (sliders, Reset view, Clear learning) |
| `Ctrl+Shift+R` | Clear learned lessons (with confirmation) |
| `Ctrl+Q` | Quit |

## Visitor Consent & Data Handling
- Set `"record_with_consent": false` (default in `exhibit_settings.example.json`) unless collecting consented research data.
- When enabled, recordings are saved locally to gitignored `exhibition/recordings/visitor_<date>_<time>.mp4/.wav/.json` and can later be converted to `.faceanim` takes via `python exhibition/process_recordings.py`.
- Runtime diagnostics and crash traces are written to gitignored `exhibition/exhibit_log.txt`.
