"""
app.py  –  Flask routes: stream, controls, settings, event polling.
"""

import atexit
from flask import Flask, Response, jsonify, render_template, request
from detector import Detector

app = Flask(__name__)
detector = Detector()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        detector.generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/start", methods=["POST"])
def start():
    ok = detector.start()
    if not ok:
        return jsonify({"status": "error", "message": "Camera not found or already in use"}), 503
    return jsonify({"status": "ok"})


@app.route("/stop", methods=["POST"])
def stop():
    detector.stop()
    return jsonify({"status": "ok"})


@app.route("/settings", methods=["POST"])
def settings():
    data = request.get_json(silent=True) or {}
    if "threshold" in data:
        detector.confidence_threshold = float(data["threshold"]) / 100.0
    if "motion_area" in data:
        detector.motion_min_area = max(100, int(data["motion_area"]))
    return jsonify({"status": "ok"})


@app.route("/events")
def events():
    since = float(request.args.get("since", 0))
    with detector.lock:
        new    = [e for e in detector.events if e["_ts"] > since]
        counts = dict(detector.emotion_counts)
        score  = detector.motion_score
        tension = detector.tension_score
        coach   = detector.coach_label
        pts     = list(detector.motion_points)

    payload = [
        {"time": e["time"], "type": e["type"], "label": e["label"], "extra": e["extra"]}
        for e in new
    ]
    return jsonify({
        "events":        payload,
        "counts":        counts,
        "motion_score":  score,
        "tension_score": tension,
        "coach_label":   coach,
        "motion_points": pts,
    })


atexit.register(detector.stop)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
