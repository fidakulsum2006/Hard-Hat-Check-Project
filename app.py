"""Hard Hat Check: a loopback-only, local photo inspection app."""
import base64
import csv
import io
import os
import threading
import time
from pathlib import Path

import cv2
from flask import Flask, jsonify, render_template, request
from ultralytics import YOLO

from detector import annotate, decode, predict

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "models/best.pt"
CLOSEUP_WEIGHTS = ROOT / "models/closeup.pt"
PERSON_WEIGHTS = ROOT / "models/yolov8n-person.pt"
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
samples = {p.stem: p for p in sorted((ROOT / "samples").glob("*.jpg"))}
model = None
closeup_model = None
person_model = None
model_lock = threading.Lock()

@app.after_request
def security_headers(response):
    response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' blob: data:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
    response.headers["X-Content-Type-Options"] = "nosniff"
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response

@app.get("/")
def home():
    return render_template("index.html", samples=samples)

@app.errorhandler(413)
def too_big(_):
    return jsonify(error="Choose an image under 15 MB."), 413

def image_url(image, extension):
    ok, encoded = cv2.imencode(extension, image)
    if not ok:
        raise ValueError("Could not render the photo.")
    mime = "image/png" if extension == ".png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(encoded).decode("ascii")

@app.post("/api/inspect")
def inspect_photo():
    global model, closeup_model, person_model
    uploaded = request.files.get("photo")
    sample = samples.get(request.form.get("sample"))
    mode = request.form.get("mode", "detail")
    try:
        confidence = float(request.form.get("confidence", "0.25"))
        if not .10 <= confidence <= .85 or mode not in ("detail", "quick"):
            raise ValueError("Choose a valid scan mode and confidence.")
        if uploaded is not None and uploaded.filename:
            blob = uploaded.read()
        elif sample:
            blob = sample.read_bytes()
        else:
            raise ValueError("Choose a photo or a demo image.")
        original = decode(blob)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    if not WEIGHTS.is_file() or not PERSON_WEIGHTS.is_file():
        return jsonify(error="Model file is missing. Re-extract the entire project ZIP."), 503
    try:
        started = time.perf_counter()
        with model_lock:
            if model is None:
                model = YOLO(str(WEIGHTS))
            if mode == "detail" and closeup_model is None and CLOSEUP_WEIGHTS.is_file():
                closeup_model = YOLO(str(CLOSEUP_WEIGHTS))
            if person_model is None:
                person_model = YOLO(str(PERSON_WEIGHTS))
            detections = predict(model, original, confidence, 448, detailed=mode == "detail",
                                 closeup_model=closeup_model, person_model=person_model)
        marked = annotate(original, detections)
        findings = []
        for d in sorted(detections, key=lambda part: (-part.kind, -part.confidence)):
            findings.append(dict(label="No helmet" if d.kind else "Helmet",
                                 kind=d.kind, confidence=round(d.confidence, 4), box=d.xyxy))
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer)
        writer.writerow(["Label", "Confidence", "X1", "Y1", "X2", "Y2"])
        for f in findings:
            writer.writerow([f["label"], f["confidence"], *f["box"]])
        return jsonify(original=image_url(original, ".jpg"), annotated=image_url(marked, ".png"),
                       findings=findings, csv=buffer.getvalue(),
                       seconds=round(time.perf_counter() - started, 2))
    except Exception:
        app.logger.exception("Inspection failed")
        return jsonify(error="Analysis failed. Check the console for the error."), 500

if __name__ == "__main__":
    import webbrowser
    import torch
    torch.set_num_threads(min(3, os.cpu_count() or 1))
    port = int(os.environ.get("HARD_HAT_PORT", 8501))
    from werkzeug.serving import make_server
    server = make_server("127.0.0.1", port, app, threaded=True)
    address = f"http://127.0.0.1:{port}"
    print(f"Hard Hat Check is running at {address}. Press Ctrl+C to stop.", flush=True)
    if os.environ.get("HARD_HAT_NO_BROWSER") != "1":
        threading.Timer(.5, webbrowser.open, args=(address,)).start()
    server.serve_forever()
