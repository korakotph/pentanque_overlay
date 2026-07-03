"""
app.py
Flask Web UI สำหรับ petanque overlay workflow:
  1. อัปโหลดวิดีโอ (ไฟล์ หรือ YouTube URL)
  2. คลิกกำหนด 4 จุดมุมสนาม (calibration)
  3. ระบุขนาดสนามจริง (กว้าง x ยาว เมตร)
  4. ดูลูกที่ตรวจจับได้ แล้วคลิกกำหนดทีม (แดง/น้ำเงิน)
  5. เลือก scoreboard style
  6. รัน pipeline แล้วดาวน์โหลดวิดีโอผลลัพธ์

วิธีรัน:
    pip install flask opencv-python numpy yt-dlp --break-system-packages
    python3 app.py
    เปิด http://localhost:5000
"""

import os
import json
import base64
import tempfile
import threading
import uuid
import re
from typing import Optional

import cv2
import numpy as np
import yt_dlp
from flask import Flask, request, jsonify, render_template, send_file, session

from calibration import Calibrator
from detection import HoughCircleDetector, build_court_mask
from tracking import CentroidTracker
from pipeline import run_pipeline, detect_initial_tracks

app = Flask(__name__)
app.secret_key = os.urandom(24)

UPLOAD_DIR = tempfile.mkdtemp(prefix="petanque_")

# state เก็บ per-session ใน memory (single-user dev tool ไม่ต้องการ production scaling)
_sessions: dict = {}
_jobs: dict = {}  # job_id -> {"status", "progress", "output_path", "error"}


def _get_state(sid: str) -> dict:
    if sid not in _sessions:
        _sessions[sid] = {}
    return _sessions[sid]


def _frame_to_b64(frame: np.ndarray, quality: int = 85) -> str:
    """แปลง BGR frame เป็น base64 JPEG string สำหรับส่งไป frontend"""
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode("utf-8")


def _is_youtube_url(url: str) -> bool:
    return bool(re.search(r'(youtube\.com/watch|youtu\.be/|youtube\.com/shorts)', url))


def _download_youtube(url: str, output_path: str) -> dict:
    """ดาวน์โหลด YouTube video ด้วย yt-dlp คืน dict ข้อมูลวิดีโอ (title, duration ฯลฯ)"""
    ydl_opts = {
        "format": "bestvideo[ext=mp4][height<=720]+bestaudio[ext=m4a]/best[ext=mp4][height<=720]/best[height<=720]",
        "outtmpl": output_path,
        "merge_output_format": "mp4",
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
    return {
        "title": info.get("title", ""),
        "duration": info.get("duration", 0),
        "uploader": info.get("uploader", ""),
    }


def _read_first_frame(video_path: str) -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None


@app.route("/")
def index():
    if "sid" not in session:
        session["sid"] = str(uuid.uuid4())
    return render_template("index.html")


@app.route("/api/upload", methods=["POST"])
def upload_video():
    """Step 1: รับไฟล์วิดีโอ คืน frame แรกเป็น base64 image"""
    sid = session.get("sid", str(uuid.uuid4()))
    session["sid"] = sid

    if "video" not in request.files:
        return jsonify({"error": "ไม่พบไฟล์วิดีโอ"}), 400

    f = request.files["video"]
    ext = os.path.splitext(f.filename)[1] or ".mp4"
    video_path = os.path.join(UPLOAD_DIR, f"{sid}_input{ext}")
    f.save(video_path)

    frame = _read_first_frame(video_path)
    if frame is None:
        return jsonify({"error": "เปิดวิดีโอไม่ได้"}), 400

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    state = _get_state(sid)
    state["video_path"] = video_path
    state["frame_w"] = w
    state["frame_h"] = h

    return jsonify({
        "frame_b64": _frame_to_b64(frame),
        "frame_w": w,
        "frame_h": h,
        "fps": fps,
        "total_frames": total,
    })


@app.route("/api/upload-youtube", methods=["POST"])
def upload_youtube():
    """รับ YouTube URL ดาวน์โหลดวิดีโอ แล้วคืน frame แรกเหมือน /api/upload"""
    sid = session.get("sid", str(uuid.uuid4()))
    session["sid"] = sid

    data = request.get_json()
    url = (data or {}).get("url", "").strip()
    if not url:
        return jsonify({"error": "กรุณาระบุ URL"}), 400
    if not _is_youtube_url(url):
        return jsonify({"error": "URL ไม่ใช่ YouTube (รองรับเฉพาะ youtube.com และ youtu.be)"}), 400

    video_path = os.path.join(UPLOAD_DIR, f"{sid}_input.mp4")

    try:
        yt_info = _download_youtube(url, video_path)
    except Exception as e:
        return jsonify({"error": f"ดาวน์โหลดไม่สำเร็จ: {e}"}), 500

    # yt-dlp อาจเติม extension ซ้ำ เช่น sid_input.mp4.mp4
    if not os.path.exists(video_path):
        alt = video_path + ".mp4"
        if os.path.exists(alt):
            os.rename(alt, video_path)
        else:
            return jsonify({"error": "ไม่พบไฟล์หลังดาวน์โหลด"}), 500

    frame = _read_first_frame(video_path)
    if frame is None:
        return jsonify({"error": "เปิดวิดีโอที่ดาวน์โหลดไม่ได้"}), 400

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    state = _get_state(sid)
    state["video_path"] = video_path
    state["frame_w"] = w
    state["frame_h"] = h

    return jsonify({
        "frame_b64": _frame_to_b64(frame),
        "frame_w": w,
        "frame_h": h,
        "fps": fps,
        "total_frames": total,
        "yt_title": yt_info["title"],
        "yt_duration": yt_info["duration"],
    })


@app.route("/api/set-calibration", methods=["POST"])
def set_calibration():
    """Step 2: รับ 4 จุดพิกัดภาพ (TL,TR,BR,BL) + ขนาดสนามจริง"""
    sid = session.get("sid")
    if not sid:
        return jsonify({"error": "session หมดอายุ"}), 400

    data = request.get_json()
    corners = data.get("corners")  # [[x,y], [x,y], [x,y], [x,y]]
    court_w = float(data.get("court_width_m", 4.0))
    court_h = float(data.get("court_height_m", 6.0))

    if not corners or len(corners) != 4:
        return jsonify({"error": "ต้องระบุ 4 จุดมุมสนาม"}), 400

    state = _get_state(sid)
    state["court_corners"] = corners
    state["court_width_m"] = court_w
    state["court_height_m"] = court_h

    # ทดสอบว่า calibration คำนวณได้จริง
    try:
        world_pts = [[0, 0], [court_w, 0], [court_w, court_h], [0, court_h]]
        Calibrator(corners, world_pts)
    except Exception as e:
        return jsonify({"error": f"Calibration ล้มเหลว: {e}"}), 400

    return jsonify({"ok": True, "court_width_m": court_w, "court_height_m": court_h})


@app.route("/api/detect-tracks", methods=["POST"])
def detect_tracks():
    """Step 3: รัน detection warmup บนวิดีโอ คืน track list + frame ที่วาด track ไว้"""
    sid = session.get("sid")
    state = _get_state(sid) if sid else {}

    if "video_path" not in state or "court_corners" not in state:
        return jsonify({"error": "กรุณาอัปโหลดวิดีโอและกำหนด calibration ก่อน"}), 400

    data = request.get_json() or {}
    warmup = int(data.get("warmup_frames", 15))
    detector_kwargs = data.get("detector_kwargs", {})
    tracker_kwargs = data.get("tracker_kwargs", {})

    try:
        tracks, _ = detect_initial_tracks(
            state["video_path"],
            state["court_corners"],
            detector_kwargs=detector_kwargs or None,
            tracker_kwargs=tracker_kwargs or None,
            warmup_frames=warmup,
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    ball_tracks = [t for t in tracks if t.label == "ball"]
    pig_tracks = [t for t in tracks if t.label == "pig"]

    # วาด track บน frame แรก
    frame = _read_first_frame(state["video_path"])
    if frame is not None:
        for t in pig_tracks:
            cv2.circle(frame, (int(t.x), int(t.y)), int(t.radius) + 4, (50, 215, 245), 2)
            cv2.putText(frame, "PIG", (int(t.x) - 15, int(t.y) - int(t.radius) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50, 215, 245), 1, cv2.LINE_AA)
        for t in ball_tracks:
            cv2.circle(frame, (int(t.x), int(t.y)), int(t.radius) + 4, (180, 180, 180), 2)
            cv2.putText(frame, f"#{t.track_id}", (int(t.x) - 12, int(t.y) - int(t.radius) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        frame_b64 = _frame_to_b64(frame)
    else:
        frame_b64 = None

    state["detected_tracks"] = [
        {"track_id": t.track_id, "x": t.x, "y": t.y, "radius": t.radius, "label": t.label}
        for t in ball_tracks
    ]

    return jsonify({
        "balls": [{"track_id": t.track_id, "x": t.x, "y": t.y, "radius": t.radius} for t in ball_tracks],
        "pig_found": len(pig_tracks) > 0,
        "frame_b64": frame_b64,
    })


@app.route("/api/run-pipeline", methods=["POST"])
def run_pipeline_endpoint():
    """Step 4: รัน pipeline เต็มรูปแบบ (background thread) คืน job_id"""
    sid = session.get("sid")
    state = _get_state(sid) if sid else {}

    if "video_path" not in state or "court_corners" not in state:
        return jsonify({"error": "ข้อมูลไม่ครบ กรุณาทำขั้นตอนก่อนหน้าให้ครบ"}), 400

    data = request.get_json() or {}
    team_assignments_raw = data.get("team_assignments", {})
    team_assignments = {int(k): v for k, v in team_assignments_raw.items()}
    scoreboard_style = data.get("scoreboard_style", "A")
    detector_kwargs = data.get("detector_kwargs") or {}
    tracker_kwargs = data.get("tracker_kwargs") or {}

    output_path = os.path.join(UPLOAD_DIR, f"{sid}_output.mp4")
    job_id = str(uuid.uuid4())
    _jobs[job_id] = {"status": "running", "progress": 0, "output_path": output_path, "error": None}

    def _run():
        try:
            def _progress_cb(frame_idx, total):
                _jobs[job_id]["progress"] = round(frame_idx / total * 100) if total else 0

            # patch progress_every ให้ callback ทำงานได้
            cap = cv2.VideoCapture(state["video_path"])
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()

            summary = run_pipeline(
                input_video=state["video_path"],
                output_video=output_path,
                court_corners_image=state["court_corners"],
                court_width_m=state["court_width_m"],
                court_height_m=state["court_height_m"],
                detector_kwargs=detector_kwargs or None,
                tracker_kwargs=tracker_kwargs or None,
                team_assignments=team_assignments,
                scoreboard_style=scoreboard_style,
                progress_every=max(1, total_frames // 100),
            )
            _jobs[job_id]["status"] = "done"
            _jobs[job_id]["progress"] = 100
            _jobs[job_id]["summary"] = summary
        except Exception as e:
            _jobs[job_id]["status"] = "error"
            _jobs[job_id]["error"] = str(e)

    threading.Thread(target=_run, daemon=True).start()
    return jsonify({"job_id": job_id})


@app.route("/api/job-status/<job_id>")
def job_status(job_id):
    job = _jobs.get(job_id)
    if not job:
        return jsonify({"error": "ไม่พบงาน"}), 404
    return jsonify(job)


@app.route("/api/download/<job_id>")
def download_output(job_id):
    job = _jobs.get(job_id)
    if not job or job["status"] != "done":
        return jsonify({"error": "งานยังไม่เสร็จหรือไม่พบ"}), 404
    return send_file(job["output_path"], as_attachment=True, download_name="petanque_overlay.mp4")


if __name__ == "__main__":
    print(f"ไฟล์อัปโหลดจะถูกเก็บที่: {UPLOAD_DIR}")
    app.run(debug=True, host="0.0.0.0", port=5000)
