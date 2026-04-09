# Air Sculptor

Draw in the air using hand gestures and a webcam. Built with OpenCV and MediaPipe.

## Demo

| Gesture | Action |
|---------|--------|
| Index finger up | Draw |
| Index + middle finger up | Select color (hover top bar) |
| Open hand | Clear canvas (with particle explosion) |
| Fist | Pause drawing |

## Features

- Real-time hand, face, and pose tracking via MediaPipe Holistic
- 7-color palette with eraser
- Falling particle effect on canvas clear
- Undo support (up to 15 strokes)
- Adjustable brush size (`+`/`-` keys)
- Skeleton overlay (face mesh, pose, hands)

## How It Works

1. MediaPipe Holistic detects hand landmarks in each webcam frame
2. Finger positions determine the gesture (draw, select, clear)
3. Drawing is rendered on a transparent canvas layer
4. Canvas is composited over the live webcam feed
5. On clear, drawn pixels spawn as falling particles with gravity

## Quick Start

```bash
pip install -r requirements.txt
python air_sculptor.py
```

**Controls:**
- `q` — quit
- `z` — undo last stroke
- `+`/`-` — increase/decrease brush size

## Tech Stack

- **OpenCV** — webcam capture, drawing, compositing
- **MediaPipe** — hand/face/pose landmark detection
- **NumPy** — image array manipulation
