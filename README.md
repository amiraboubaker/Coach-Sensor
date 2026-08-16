# Real-Time Face & Emotion Detector

A Flask web app that streams live webcam video with per-face emotion recognition directly in the browser — fully local, no external API calls after setup.

## Requirements

- Python 3.10+
- A webcam connected to your machine

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

# 2. Install dependencies  (~1.5 GB — TensorFlow + OpenCV)
pip install -r requirements.txt
```

> **First run model download**: On the very first `python app.py` the FER library
> downloads its pretrained FER-2013 Keras model weights (~50 MB) via Keras/TF's
> automatic cache. This happens once and is stored in `~/.keras/`. Subsequent runs
> are fully offline.

## Run

```bash
python app.py
```

Open **http://localhost:5000** in Chrome or Firefox, then click **▶ Start**.

## Usage

| Control | Description |
|---|---|
| **Start / Stop** | Opens/releases the webcam |
| **Min confidence slider** | Only show emotion labels at or above this confidence % |
| **Detection Log** | Timestamped list of emotion events (rate-limited to 1 per emotion per 2 s) |
| **Session emotion counts** | Live bar chart of how many times each emotion was logged |

## Detected emotions & box colours

| Emotion | Box colour |
|---|---|
| Happy | Green |
| Sad | Blue |
| Angry | Red |
| Surprise | Yellow |
| Fear | Purple |
| Disgust | Orange |
| Neutral | Gray |

## How it works

1. **Face detection** — OpenCV's Haar cascade (`haarcascade_frontalface_default.xml`) runs on every frame to locate face bounding boxes. Fast enough for real-time use.
2. **Emotion classification** — The `fer` library wraps a small CNN trained on the FER-2013 dataset. For each detected face ROI it returns a probability distribution over 7 emotions. We take the `argmax` as the dominant emotion.
3. **Frame skipping** — Emotion classification runs every **4th frame** (`EMOTION_EVERY_N = 4` in `detector.py`) and the last result is reused in between. This keeps the stream smooth (~25–30 fps) even on CPU-only machines.
4. **Confidence threshold** — Labels below the slider value are suppressed on the video and in the log.

## Performance expectations

| Hardware | Approx. FPS |
|---|---|
| CPU only (modern laptop) | 15–25 fps |
| GPU (CUDA/TF-GPU) | 25–30 fps |

Reduce `EMOTION_EVERY_N` for more responsive labels (at the cost of CPU), or increase it for smoother video.

## Project structure

```
Sensor/
├── app.py              # Flask routes
├── detector.py         # Capture thread, Haar cascade, FER emotion classification
├── templates/
│   └── index.html
├── static/
│   ├── style.css
│   └── script.js
├── requirements.txt
└── README.md
```

## Troubleshooting

- **Camera not found** — Ensure no other app (Zoom, Teams) is using the webcam.
- **TensorFlow install fails** — Make sure you are using Python 3.10–3.12; TF 2.19 does not support Python 3.13+.
- **Slow / laggy stream** — Increase `EMOTION_EVERY_N` in `detector.py` (e.g. 8 or 10).
- **No emotion labels** — Lower the Min confidence slider or move closer to the camera.
# Coach-Sensor
# Coach-Sensor
