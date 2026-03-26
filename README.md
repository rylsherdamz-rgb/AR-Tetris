# AR Tetris (Computer-Vision Only)

Play Tetris on top of your webcam feed. Gameplay inputs come from computer vision (no keyboard controls, except quitting).

## Quickstart

- Desktop (OpenCV): `python -m ar_tetris`
- Web (Django): `python web/manage.py runserver` then open `http://127.0.0.1:8000`

## Requirements

- Python 3.10+ recommended
- A webcam (for live play)
- For the **web** version: browser camera permissions (works on `localhost`) + internet access (loads MediaPipe Tasks JS/WASM from a CDN)

## Desktop (OpenCV)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ar_tetris
```

## Web Version (Django)

The Django server serves the page + model file. CV + gameplay runs **in your browser** (so camera access often works even when Python can’t access `/dev/video*`).

```bash
source .venv/bin/activate
python web/manage.py runserver
```

Open `http://127.0.0.1:8000` (camera access works on localhost).

## Hand model (recommended)

Place Google’s MediaPipe Tasks model at:

- `ar_tetris/assets/hand_landmarker.task`

Or set:

- `AR_TETRIS_HAND_MODEL=/path/to/hand_landmarker.task`

If the model is present, the game automatically switches to **hand-gesture** control.

Web version note:

- The browser loads the model from `http://127.0.0.1:8000/static/hand_landmarker.task` (served from `ar_tetris/assets/hand_landmarker.task`).

## Controls (Hand-gesture mode)

- Move left/right: move your **index fingertip** into the left/right control zone.
- Rotate: **pinch** (thumb tip touches index tip).
- Hard drop: **fist**.
- Soft drop: keep your **wrist low** in the frame.
- Pause/resume: show **two open hands** (prevents accidental pauses).
- Restart: hold **one open hand** (when paused or game over).

## Controls (fallback: colored marker)

- Use a bright **green object** (sticky note, cap, etc.) and move it in view of the camera.
- Move left/right: move the marker into the left/right control zone.
- Rotate: quick **upward flick**.
- Hard drop: quick **downward flick**.
- Soft drop: keep the marker **low** in the frame.
- Pause/resume: hold the marker in the **top-center**.

## Notes

- Press `q` to quit (this is the only non-vision key).

