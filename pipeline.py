"""
pipeline.py
จุดเริ่มต้นหลักของระบบ: รวม calibration -> detection -> tracking -> distance -> overlay
เป็น pipeline เดียว รับวิดีโออินพุต คืนวิดีโอที่มี overlay แสดงตำแหน่ง/ระยะห่าง

วิธีใช้งาน (ตัวอย่าง):

    from pipeline import run_pipeline

    run_pipeline(
        input_video="my_petanque_video.mp4",
        output_video="my_petanque_video_overlay.mp4",
        court_corners_image=[[430,140],[850,140],[1080,650],[200,650]],  # คลิกจากเฟรมแรก (TL,TR,BR,BL)
        court_width_m=4.0,
        court_height_m=6.0,
    )

หมายเหตุสำคัญสำหรับวิดีโอจริง:
- court_corners_image ต้องได้จากการคลิกจริงบนเฟรมแรกของวิดีโอ (ดู calibration.py: calibrate_by_mouse_click)
- พารามิเตอร์ของ HoughCircleDetector (min_radius, max_radius, param2 ฯลฯ) ต้องปรับตามขนาดลูก
  ที่ปรากฏจริงในวิดีโอ (พิกเซล) ซึ่งจะต่างกันมากตามความละเอียด/ระยะกล้อง
- ช่วงสี HSV สำหรับแยกลูกหมูก็ต้องปรับตามแสง/กล้องจริงเช่นกัน
"""

import cv2
import time
from typing import List, Tuple, Optional, Dict

from calibration import Calibrator
from detection import HoughCircleDetector, build_court_mask
from tracking import CentroidTracker
from distance import compute_distances_to_pig, compute_team_score
from overlay import draw_overlay


def run_pipeline(
    input_video: str,
    output_video: str,
    court_corners_image: List[List[float]],
    court_width_m: float,
    court_height_m: float,
    detector_kwargs: Optional[dict] = None,
    tracker_kwargs: Optional[dict] = None,
    team_assignments: Optional[Dict[int, str]] = None,
    progress_every: int = 30,
    scoreboard_style: str = "A",
) -> dict:
    """
    รัน pipeline เต็มรูปแบบบนวิดีโอ แล้วบันทึกผลลัพธ์เป็นไฟล์วิดีโอใหม่

    court_corners_image: 4 จุด [[x,y], ...] เรียงตามเข็มนาฬิกา TL, TR, BR, BL (พิกเซลบนเฟรมแรก)
    court_width_m, court_height_m: ขนาดสนามจริงที่จุดเหล่านั้นแทน (เมตร)
    team_assignments: dict {track_id: "red"/"blue"} กำหนดทีมของลูกแต่ละลูก
        — ต้องรู้ track_id ล่วงหน้า (เช่น รันรอบแรกเพื่อดู track_id ที่ detector กำหนดให้ลูกแต่ละลูก
        แล้วผู้ใช้คลิกเลือกทีมผ่าน UI ก่อนรันรอบจริง) ถ้าไม่ระบุ ลูกทุกลูกจะเป็นสีเทา (ไม่มีทีม)

    คืนค่า dict สรุปผล เช่น จำนวนเฟรมที่ประมวลผล, เวลาที่ใช้
    """
    world_points = [
        [0.0, 0.0],
        [court_width_m, 0.0],
        [court_width_m, court_height_m],
        [0.0, court_height_m],
    ]
    calibrator = Calibrator(court_corners_image, world_points)

    detector = HoughCircleDetector(**(detector_kwargs or {}))
    tracker = CentroidTracker(**(tracker_kwargs or {}))
    team_assignments = team_assignments or {}

    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        raise IOError(f"ไม่สามารถเปิดวิดีโอ: {input_video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    mask = build_court_mask((height, width), court_corners_image)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

    start_time = time.time()
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections = detector.detect(frame, roi_mask=mask)
        tracks = tracker.update(detections)

        # apply ทีมที่ผู้ใช้กำหนดไว้ทุกเฟรม (เผื่อ track ใหม่ที่ตรงกับ track_id ที่เคยกำหนดไว้
        # เช่น ลูกถูกบังชั่วคราวแล้วโผล่มาใหม่ — แต่ assign_team เช็คจาก track_id เดิม จึงคงทีมไว้ได้)
        for tid, team in team_assignments.items():
            tracker.assign_team(tid, team)

        distances_result = compute_distances_to_pig(tracks, calibrator)
        team_scores = compute_team_score(distances_result.distances)
        vis = draw_overlay(frame, tracks, distances_result.distances,
                            pig_detected=distances_result.pig_detected,
                            team_scores=team_scores,
                            scoreboard_style=scoreboard_style)
        writer.write(vis)

        frame_idx += 1
        if progress_every and frame_idx % progress_every == 0:
            elapsed = time.time() - start_time
            fps_processed = frame_idx / elapsed if elapsed > 0 else 0
            print(f"  ประมวลผลแล้ว {frame_idx}/{total_frames} เฟรม "
                  f"({fps_processed:.1f} fps, {elapsed:.1f}s)")

    cap.release()
    writer.release()

    elapsed_total = time.time() - start_time
    summary = {
        "input_video": input_video,
        "output_video": output_video,
        "frames_processed": frame_idx,
        "elapsed_seconds": elapsed_total,
        "avg_fps_processing": frame_idx / elapsed_total if elapsed_total > 0 else 0,
    }
    return summary


def detect_initial_tracks(
    input_video: str,
    court_corners_image: List[List[float]],
    detector_kwargs: Optional[dict] = None,
    tracker_kwargs: Optional[dict] = None,
    warmup_frames: int = 10,
):
    """
    รันแค่ detection+tracking บน N เฟรมแรกของวิดีโอ (ไม่วาด overlay ไม่เซฟไฟล์)
    เพื่อให้ track ทุกลูก "confirmed" และได้ track_id ที่แน่นอน
    ใช้ผลลัพธ์นี้แสดงให้ผู้ใช้คลิกเลือกทีมของแต่ละลูก ก่อนเรียก run_pipeline จริงพร้อม
    team_assignments ที่ได้

    คืนค่า: (tracks, tracker) — tracks คือ list ของ Track ปัจจุบัน, tracker คือ instance
    ที่ใช้ต่อได้ทันที (มี state ของ track_id ทั้งหมดอยู่แล้ว)
    """
    detector = HoughCircleDetector(**(detector_kwargs or {}))
    tracker = CentroidTracker(**(tracker_kwargs or {}))

    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        raise IOError(f"ไม่สามารถเปิดวิดีโอ: {input_video}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    mask = build_court_mask((height, width), court_corners_image)

    tracks = []
    for _ in range(warmup_frames):
        ret, frame = cap.read()
        if not ret:
            break
        detections = detector.detect(frame, roi_mask=mask)
        tracks = tracker.update(detections)

    cap.release()
    return tracks, tracker


if __name__ == "__main__":
    # ตัวอย่างการใช้งานจริงกับวิดีโอจำลองที่สร้างไว้ พร้อม flow การกำหนดทีม:
    # 1) warmup ดูว่า detector เจอลูกไหนเป็น track_id อะไรบ้าง
    # 2) (ในแอปจริง: ผู้ใช้คลิกเลือกทีมของแต่ละลูกผ่าน UI) ที่นี่จำลองด้วยการแบ่งครึ่งซ้าย-ขวา
    # 3) รัน pipeline เต็มพร้อม team_assignments ที่ได้
    import json

    with open("/home/claude/petanque_overlay/assets/ground_truth.json") as f:
        gt = json.load(f)

    video_path = "/home/claude/petanque_overlay/assets/synthetic_petanque.mp4"
    detector_kwargs = {"ball_min_radius": 5, "ball_max_radius": 25}
    tracker_kwargs = {"max_match_distance": 40, "min_hits_to_confirm": 3, "max_misses_before_drop": 8}

    print("ขั้นที่ 1: warm-up เพื่อหา track_id ของลูกแต่ละลูก...")
    initial_tracks, _ = detect_initial_tracks(
        video_path, gt["court_corners_image"],
        detector_kwargs=detector_kwargs, tracker_kwargs=tracker_kwargs, warmup_frames=10,
    )
    ball_tracks = [t for t in initial_tracks if t.label == "ball"]
    print(f"พบลูกเปตอง {len(ball_tracks)} ลูก:")
    for t in ball_tracks:
        print(f"  track_id={t.track_id}  x={t.x:.0f} y={t.y:.0f}")

    print("\nขั้นที่ 2: จำลองผู้ใช้คลิกแบ่งทีม (ในแอปจริงเป็น UI คลิกเลือก)")
    # ตัวอย่างนี้แบ่งทีมแบบง่ายๆ: ลูกที่อยู่ครึ่งซ้ายของภาพ = แดง, ครึ่งขวา = น้ำเงิน
    team_assignments = {}
    for t in ball_tracks:
        team_assignments[t.track_id] = "red" if t.x < gt["frame_w"] / 2 else "blue"
        print(f"  track_id={t.track_id} -> {team_assignments[t.track_id]}")

    print("\nขั้นที่ 3: รัน pipeline เต็มรูปแบบ...")
    summary = run_pipeline(
        input_video=video_path,
        output_video="/home/claude/petanque_overlay/assets/output_overlay.mp4",
        court_corners_image=gt["court_corners_image"],
        court_width_m=gt["court_w_m"],
        court_height_m=gt["court_h_m"],
        detector_kwargs=detector_kwargs,
        tracker_kwargs=tracker_kwargs,
        team_assignments=team_assignments,
    )

    print("\n=== สรุปผล ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
