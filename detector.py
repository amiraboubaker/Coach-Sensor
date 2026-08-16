"""
detector.py  –  Webcam capture with:

  PIPELINE 1 — MOTION DETECTION (every frame)
    • MOG2 background subtractor → foreground mask → morphological clean-up
    • Contour centroids are sampled as "motion points" (sent to UI for canvas animation)
    • Motion intensity score 0-100 derived from foreground pixel ratio

  PIPELINE 2 — FACE + EMOTION (face every frame, emotion every N frames)
    • Haar cascade face detection
    • FER+ ONNX model (64×64 grayscale → 8-class softmax)
    • Corner-bracket style face annotation drawn on frame (not plain rectangles)
    • Emotion tension weight used in overall tension score

  TENSION SCORE (0-100, coach-style)
    • Combines motion intensity + emotion weight
    • Smoothed with exponential moving average so it doesn't spike wildly
    • Mapped to coach verdict: Calm / Focused / Active / Intense / High Tension

  All state is thread-safe via self.lock.
"""

import cv2
import threading
import time
import os
import numpy as np
from datetime import datetime

# ── FER+ labels ─────────────────────────────────────────────────────── #
_FERPLUS_LABELS = [
    "neutral", "happy", "surprise", "sad",
    "angry",   "disgust", "fear",   "contempt",
]
_DISPLAY_LABEL = {
    "neutral": "neutral", "happy": "happy",   "surprise": "surprise",
    "sad":     "sad",     "angry": "angry",   "disgust":  "disgust",
    "fear":    "fear",    "contempt": "neutral",
}

# Tension weight per emotion (how much each emotion raises tension score)
EMOTION_TENSION = {
    "happy": 5, "neutral": 0, "surprise": 40,
    "sad": 20,  "angry": 70, "disgust": 55, "fear": 65,
}

# BGR colours per emotion for face corner brackets
EMOTION_COLORS = {
    "happy":    (0,   220,  80),
    "sad":      (220,  80,   0),
    "angry":    (0,    40, 220),
    "surprise": (0,   220, 220),
    "fear":     (180,   0, 180),
    "disgust":  (0,   140, 255),
    "neutral":  (160, 160, 160),
}

# Coach verdict thresholds
COACH_LEVELS = [
    (20,  "Calm",         (100, 200, 100)),
    (40,  "Focused",      (100, 200, 220)),
    (60,  "Active",       (50,  180, 255)),
    (80,  "Intense",      (0,   140, 255)),
    (101, "High Tension", (0,    40, 220)),
]

EMOTION_EVERY_N = 4
MODEL_PATH = os.path.join(os.path.dirname(__file__), "emotion-ferplus-8.onnx")


def _coach(score):
    for threshold, label, color in COACH_LEVELS:
        if score < threshold:
            return label, color
    return "High Tension", (0, 40, 220)


class Detector:
    def __init__(self):
        self.cap     = None
        self.lock    = threading.Lock()
        self.running = False
        self.frame   = None

        # ── Public state (read by Flask routes) ── #
        self.events          = []
        self.emotion_counts  = {e: 0 for e in EMOTION_COLORS}
        self.motion_score    = 0.0      # raw % of frame moving
        self.tension_score   = 0.0      # smoothed 0-100 coach score
        self.coach_label     = "Calm"
        # Motion points for canvas animation: list of {x,y,r} normalised 0-1
        self.motion_points   = []
        self.confidence_threshold = 0.40
        self.motion_min_area      = 1500

        # ── MOG2 background subtractor ── #
        self._bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=40, detectShadows=False
        )
        self._morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        # ── Haar cascade ── #
        self._face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        # ── FER+ ONNX ── #
        self._net = None
        if os.path.exists(MODEL_PATH):
            try:
                self._net = cv2.dnn.readNetFromONNX(MODEL_PATH)
                print("[detector] FER+ ONNX model loaded.")
            except Exception as exc:
                print(f"[detector] ONNX load failed: {exc}")
        else:
            print(f"[detector] Model not found: {MODEL_PATH} — run download_model.py")

        self._frame_idx    = 0
        self._last_faces   = []   # [(x,y,w,h,emotion,conf), ...]
        self._motion_cool  = {}
        self._warmup       = 15
        self._ema_tension  = 0.0  # exponential moving average for tension

    # ── Camera lifecycle ─────────────────────────────────────────────── #

    def start(self):
        if self.running:
            return True
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            return False
        self._warmup = 15
        self.running = True
        threading.Thread(target=self._capture_loop, daemon=True).start()
        return True

    def stop(self):
        self.running = False
        time.sleep(0.25)
        if self.cap:
            self.cap.release()
            self.cap = None

    # ── Capture loop ─────────────────────────────────────────────────── #

    def _capture_loop(self):
        while self.running:
            ok, raw = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            annotated = self._process(raw)
            with self.lock:
                self.frame = annotated

    # ── Main pipeline ────────────────────────────────────────────────── #

    def _process(self, frame):
        self._frame_idx += 1
        H, W = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ════════════════════════════════════════
        #  1. MOTION DETECTION
        # ════════════════════════════════════════
        fg_mask = self._bg_sub.apply(frame)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self._morph_kernel)

        # Motion score = % of frame pixels that are foreground
        raw_score = float(np.count_nonzero(fg_mask)) / (W * H) * 100.0

        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        pts = []   # motion point list for canvas overlay
        if self._warmup > 0:
            self._warmup -= 1
        else:
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < self.motion_min_area:
                    continue

                # ── Animated contour: draw actual contour outline (not a box) ──
                # Colour shifts green→yellow→red with area size
                intensity = min(area / 30000.0, 1.0)
                r = int(255 * intensity)
                g = int(255 * (1 - intensity * 0.6))
                b = 40
                cv2.drawContours(frame, [cnt], -1, (b, g, r), 1)

                # Corner-bracket bounding box for motion region
                x, y, w, h = cv2.boundingRect(cnt)
                self._draw_brackets(frame, x, y, w, h, (b, g, r), thickness=1, arm=12)

                # Sample centroid as a motion point (normalised coords for canvas)
                M = cv2.moments(cnt)
                if M["m00"] > 0:
                    cx = M["m10"] / M["m00"]
                    cy = M["m01"] / M["m00"]
                    pts.append({
                        "x": round(cx / W, 4),
                        "y": round(cy / H, 4),
                        "r": round(min(area / 5000.0, 3.0), 2),  # radius hint
                    })

                # Size label
                if area < 5000:
                    size_label = "Small motion"
                elif area < 20000:
                    size_label = "Medium motion"
                else:
                    size_label = "Large motion"
                self._log_motion(size_label, area)

        # ════════════════════════════════════════
        #  2. FACE + EMOTION DETECTION
        # ════════════════════════════════════════
        rects = self._face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )

        if self._frame_idx % EMOTION_EVERY_N == 0 and self._net is not None and len(rects) > 0:
            self._last_faces = self._classify_emotions(gray, rects)
        elif len(rects) == 0:
            self._last_faces = []

        # Draw corner-bracket face boxes + emotion labels
        emotion_weight = 0.0
        for (x, y, w, h, emotion, conf) in self._last_faces:
            color = EMOTION_COLORS.get(emotion, (200, 200, 200))
            self._draw_brackets(frame, x, y, w, h, color, thickness=2, arm=20)

            # Landmark dots: eye positions (approximate from face rect)
            ex1 = x + w // 4;  ey = y + h // 3
            ex2 = x + 3 * w // 4
            cv2.circle(frame, (ex1, ey), 3, color, -1)
            cv2.circle(frame, (ex2, ey), 3, color, -1)
            # Nose tip
            cv2.circle(frame, (x + w // 2, y + h // 2), 2, color, -1)
            # Mouth centre
            cv2.circle(frame, (x + w // 2, y + 2 * h // 3), 2, color, -1)

            if conf >= self.confidence_threshold:
                label = f"{emotion.capitalize()}  {int(conf * 100)}%"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 1)
                cv2.rectangle(frame, (x, y - th - 12), (x + tw + 8, y - 2), color, -1)
                cv2.putText(frame, label, (x + 4, y - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 1, cv2.LINE_AA)
                emotion_weight = max(emotion_weight, EMOTION_TENSION.get(emotion, 0))

        if self._net is None and len(rects) > 0:
            for (x, y, w, h) in rects:
                self._draw_brackets(frame, x, y, w, h, (200, 200, 200), thickness=2, arm=20)

        # ════════════════════════════════════════
        #  3. TENSION SCORE  (coach supervisor)
        # ════════════════════════════════════════
        # Raw tension = blend of motion intensity (60%) + emotion weight (40%)
        motion_contrib  = min(raw_score * 4.0, 100.0)   # scale: 25% frame → 100
        raw_tension     = motion_contrib * 0.6 + emotion_weight * 0.4
        # Exponential moving average (α=0.15) smooths jitter
        self._ema_tension = self._ema_tension * 0.85 + raw_tension * 0.15
        t_score = round(self._ema_tension, 1)
        coach, coach_color = _coach(t_score)

        with self.lock:
            self.motion_score  = round(raw_score, 1)
            self.tension_score = t_score
            self.coach_label   = coach
            self.motion_points = pts[:30]   # cap at 30 points

        # ── HUD: tension score + coach verdict ── #
        hud_txt = f"Tension {t_score:.0f}/100  |  {coach}"
        (tw, th), _ = cv2.getTextSize(hud_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(frame, (8, H - th - 16), (tw + 16, H - 4), (20, 20, 30), -1)
        cv2.putText(frame, hud_txt, (12, H - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, coach_color, 1, cv2.LINE_AA)

        return frame

    # ── Corner-bracket drawing (replaces plain rectangles) ───────────── #

    def _draw_brackets(self, frame, x, y, w, h, color, thickness=2, arm=18):
        """
        Draw four L-shaped corner brackets instead of a full rectangle.
        Much cleaner visually than a solid box.
        """
        pts = [(x, y), (x + w, y), (x, y + h), (x + w, y + h)]
        dirs = [(1, 1), (-1, 1), (1, -1), (-1, -1)]
        for (px, py), (dx, dy) in zip(pts, dirs):
            cv2.line(frame, (px, py), (px + dx * arm, py), color, thickness)
            cv2.line(frame, (px, py), (px, py + dy * arm), color, thickness)

    # ── Emotion classification ───────────────────────────────────────── #

    def _classify_emotions(self, gray, rects) -> list:
        results = []
        for (x, y, w, h) in rects:
            try:
                roi   = gray[y:y + h, x:x + w]
                blob  = cv2.resize(roi, (64, 64)).astype(np.float32).reshape(1, 1, 64, 64)
                self._net.setInput(blob)
                logits = self._net.forward()[0]
                e      = np.exp(logits - logits.max())
                probs  = e / e.sum()
                idx    = int(np.argmax(probs))
                raw    = _FERPLUS_LABELS[idx]
                emo    = _DISPLAY_LABEL[raw]
                conf   = float(probs[idx])
                if raw == "contempt":
                    probs[7] = 0.0
                    idx2 = int(np.argmax(probs))
                    emo  = _DISPLAY_LABEL[_FERPLUS_LABELS[idx2]]
                    conf = float(probs[idx2])
                results.append((x, y, w, h, emo, conf))
                self._log_emotion(emo, conf)
            except Exception as exc:
                print(f"[detector] emotion error: {exc}")
                results.append((x, y, w, h, "neutral", 0.0))
        return results

    # ── Event logging ────────────────────────────────────────────────── #

    def _log_motion(self, label, area):
        now  = time.time()
        last = self._motion_cool.get(label, 0)
        if now - last < 1.5:
            return
        self._motion_cool[label] = now
        with self.lock:
            self.events.append({
                "_ts": now, "time": datetime.now().strftime("%H:%M:%S"),
                "type": "motion", "label": label, "extra": f"{int(area)} px²",
            })
            if len(self.events) > 300:
                self.events.pop(0)

    def _log_emotion(self, emotion, conf):
        if conf < self.confidence_threshold:
            return
        now = time.time()
        with self.lock:
            last = next(
                (e["_ts"] for e in reversed(self.events)
                 if e.get("type") == "emotion" and e.get("label") == emotion), 0
            )
            if now - last < 2.0:
                return
            self.emotion_counts[emotion] = self.emotion_counts.get(emotion, 0) + 1
            self.events.append({
                "_ts": now, "time": datetime.now().strftime("%H:%M:%S"),
                "type": "emotion", "label": emotion, "extra": f"{int(conf * 100)}%",
            })
            if len(self.events) > 300:
                self.events.pop(0)

    # ── MJPEG generator ──────────────────────────────────────────────── #

    def generate_frames(self):
        while self.running:
            with self.lock:
                frame = self.frame
            if frame is None:
                time.sleep(0.03)
                continue
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                continue
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + buf.tobytes()
                + b"\r\n"
            )
            time.sleep(0.03)
