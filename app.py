"""
app.py
======
Flask web application for DeepGuard — deepfake video detector.

Endpoints:
    GET  /                       → serve index.html
    POST /analyze                → upload video, run detection, return JSON
    GET  /result/<job_id>        → poll result by job id
    GET  /report/<job_id>        → download forensic PDF report
    GET  /health                 → health check
"""

import os
import sys
import uuid
import time
import threading
from pathlib import Path
from flask import Flask, request, jsonify, render_template, send_file

# Make src/ importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from video_analyzer import VideoAnalyzer
from audio_analyzer import AudioAnalyzer
from fusion         import DeepfakeFusion
from report_gen     import generate_report

# ── Config ────────────────────────────────────────────────────────────────────

BASE_DIR      = Path(__file__).parent
UPLOAD_FOLDER = BASE_DIR / "uploads"
REPORTS_DIR   = BASE_DIR / "reports"
MODEL_VIDEO   = BASE_DIR / "models" / "video_model.pth"
MODEL_AUDIO   = BASE_DIR / "models" / "audio_model"
MAX_MB        = 500
ALLOWED_EXT   = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

UPLOAD_FOLDER.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024

# ── Load models once at startup ───────────────────────────────────────────────

print("\n🔄  Loading models …")
_video_analyzer = VideoAnalyzer(model_path=str(MODEL_VIDEO))
_audio_analyzer = AudioAnalyzer(model_path=str(MODEL_AUDIO) if MODEL_AUDIO.is_dir() else None)
_fusion         = DeepfakeFusion(
    video_weight=1.0,
    audio_weight=0.3 if _audio_analyzer.model is not None else 0.0,
    threshold=0.50,
)
print("✅  Models ready\n")

# ── In-memory job store ───────────────────────────────────────────────────────

_jobs: dict = {}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _allowed(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXT


def _run_analysis(job_id: str, video_path: str, original_filename: str):
    """Background worker — runs detection + generates PDF report."""
    try:
        video_score = _video_analyzer.analyze(video_path)
        audio_score = _audio_analyzer.analyze(video_path)
        result      = _fusion.fuse(video_score, audio_score)

        result["status"]      = "done"
        result["job_id"]      = job_id
        result["filename"]    = original_filename
        result["analyzed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        try:
            pdf_path = generate_report(
                result      = result,
                video_path  = video_path,
                reports_dir = str(REPORTS_DIR),
            )
            result["report_path"] = pdf_path
            result["has_report"]  = True
        except Exception as re:
            print(f"[WARN] Report generation failed: {re}")
            result["has_report"] = False

    except Exception as e:
        result = {"status": "error", "error": str(e), "job_id": job_id, "has_report": False}
    finally:
        try:
            os.remove(video_path)
        except OSError:
            pass
        _jobs[job_id] = result


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    if "video" not in request.files:
        return jsonify({"error": "No video file provided"}), 400
    file = request.files["video"]
    if not file.filename:
        return jsonify({"error": "Empty filename"}), 400
    if not _allowed(file.filename):
        return jsonify({"error": f"Unsupported format. Allowed: {chr(44).join(ALLOWED_EXT)}"}), 400
    job_id    = str(uuid.uuid4())
    ext       = Path(file.filename).suffix.lower()
    save_path = str(UPLOAD_FOLDER / f"{job_id}{ext}")
    file.save(save_path)
    _jobs[job_id] = {"status": "processing", "job_id": job_id}
    threading.Thread(target=_run_analysis, args=(job_id, save_path, file.filename), daemon=True).start()
    return jsonify({"job_id": job_id, "status": "processing"}), 202


@app.route("/result/<job_id>", methods=["GET"])
def result(job_id):
    job = _jobs.get(job_id)
    if job is None:
        return jsonify({"error": "Job not found"}), 404
    safe = {k: v for k, v in job.items() if k != "report_path"}
    return jsonify(safe)


@app.route("/report/<job_id>", methods=["GET"])
def download_report(job_id):
    job = _jobs.get(job_id)
    if job is None:
        return jsonify({"error": "Job not found"}), 404
    if job.get("status") != "done":
        return jsonify({"error": "Analysis not complete yet"}), 400
    if not job.get("has_report"):
        return jsonify({"error": "Report not available"}), 404
    pdf_path = job.get("report_path")
    if not pdf_path or not os.path.exists(pdf_path):
        return jsonify({"error": "Report file missing"}), 404
    return send_file(pdf_path, mimetype="application/pdf",
                     as_attachment=True, download_name=Path(pdf_path).name)


@app.route("/health")
def health():
    return jsonify({"status": "ok", "models_loaded": True})


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5003)