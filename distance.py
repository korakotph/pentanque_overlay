"""
distance.py
คำนวณระยะห่างจริง (เมตร) ระหว่างลูกเปตองแต่ละลูก กับลูกหมู (cochonnet)
โดยใช้ Calibrator แปลงพิกัดภาพ -> พิกัดจริงก่อนคำนวณระยะทาง (สำคัญมาก เพราะระยะในภาพ
ไม่เท่ากับระยะจริงเมื่อกล้องมีมุมเอียง/perspective)
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Optional
from tracking import Track
from calibration import Calibrator


@dataclass
class BallDistance:
    track_id: int
    distance_m: float
    rank: int = 0          # อันดับความใกล้หมู (1 = ใกล้สุด) สำหรับการนับแต้มเปตอง
    team: Optional[str] = None  # "red" / "blue" / None (ยังไม่กำหนดทีม)


@dataclass
class TeamScore:
    team: str              # "red" หรือ "blue"
    points: int            # จำนวนแต้มที่ได้ในเทิร์นนี้ (จำนวนลูกที่ใกล้กว่าลูกแรกของฝ่ายตรงข้าม)
    closest_distance_m: float  # ระยะของลูกที่ใกล้หมูที่สุดของทีมนี้


@dataclass
class DistanceResult:
    """
    ผลลัพธ์การคำนวณระยะ พร้อมสถานะว่าพบลูกหมูในเฟรมนี้หรือไม่
    แยกออกมาจาก list เปล่าๆ เพื่อให้ overlay.py รู้ว่า "ไม่มีระยะให้แสดง" เกิดจาก
    "ไม่พบหมู" (เช่น หมูออกนอกสนาม/นอกเฟรม) ไม่ใช่แค่ไม่มีลูกเปตองเลย ซึ่งต้องสื่อสาร
    กับผู้ดูวิดีโอต่างกัน (เคสแรกควรเตือนชัดเจน เคสหลังไม่ต้องเตือน)
    """
    distances: List[BallDistance]
    pig_detected: bool


def compute_distances_to_pig(tracks: List[Track], calibrator: Calibrator) -> DistanceResult:
    """
    tracks: list ของ Track ที่ confirmed แล้ว (จาก tracking.py) ทั้งลูกเปตองและลูกหมู
    calibrator: ตัวแปลงพิกัดภาพ <-> โลกจริง

    คืนค่า DistanceResult:
    - ถ้าพบหมู: pig_detected=True, distances=list ของ BallDistance เรียงใกล้->ไกล (rank 1,2,3,...)
    - ถ้าไม่พบหมูในเฟรมนี้ (เช่น หมูออกนอก ROI/นอกเฟรม ถูกบัง หรือยังไม่โยน):
      pig_detected=False, distances=[] — ไม่สามารถคำนวณระยะได้เลย เพราะไม่มีจุดอ้างอิง
    """
    pig_tracks = [t for t in tracks if t.label == "pig"]
    ball_tracks = [t for t in tracks if t.label == "ball"]

    if not pig_tracks:
        return DistanceResult(distances=[], pig_detected=False)

    # ถ้ามีหลาย track ติด label "pig" พร้อมกัน (เช่นช่วงเปลี่ยนเทิร์น ตัวเก่ายังไม่ถูกลบ
    # แต่ตัวใหม่โผล่มาแล้ว — ดู tracking.py: CentroidTracker ตัดปัญหานี้ด้วยการดีดตัวเก่า
    # ออกทันทีที่ตัวใหม่ confirmed แล้ว) ในกรณีที่หลุดมาถึงนี่จริงๆ ใช้ตัวที่ confirmed
    # นานที่สุด/อายุน้อยที่สุด (ใหม่สุด) เป็นตัวจริง ป้องกันไปใช้ตำแหน่งหมูเก่าที่ค้างอยู่
    pig = min(pig_tracks, key=lambda t: t.age) if len(pig_tracks) > 1 else pig_tracks[0]
    pig_world = np.array(calibrator.image_to_world((pig.x, pig.y)))

    results = []
    for b in ball_tracks:
        ball_world = np.array(calibrator.image_to_world((b.x, b.y)))
        dist_m = float(np.linalg.norm(ball_world - pig_world))
        results.append(BallDistance(track_id=b.track_id, distance_m=dist_m, team=b.team))

    results.sort(key=lambda r: r.distance_m)
    for i, r in enumerate(results, start=1):
        r.rank = i

    return DistanceResult(distances=results, pig_detected=True)


def compute_team_score(distances: List[BallDistance]) -> Optional[List[TeamScore]]:
    """
    คำนวณแต้มเปตองแยกตามทีม จาก list ของ BallDistance ที่มี team กำกับไว้แล้ว
    (ต้องเรียก tracker.assign_team() กำหนดทีมให้ลูกทุกลูกก่อน ไม่งั้นจะคำนวณไม่ได้ถูกต้อง)

    กฎเปตอง: ทีมที่มีลูกใกล้หมูที่สุดเป็นฝ่าย "ได้แต้ม" จำนวนแต้ม = จำนวนลูกของทีมนั้น
    ที่อยู่ใกล้หมูกว่าลูกที่ใกล้ที่สุดของฝ่ายตรงข้าม

    คืนค่า None ถ้าข้อมูลไม่พอคำนวณ (ไม่มีลูกที่กำหนดทีมแล้ว หรือมีแค่ทีมเดียว)
    คืนค่า list ของ TeamScore (ทีมที่ได้แต้มจะมี points > 0, อีกทีมจะมี points = 0) ถ้าคำนวณได้
    """
    teamed = [d for d in distances if d.team in ("red", "blue")]
    if not teamed:
        return None

    teamed_sorted = sorted(teamed, key=lambda d: d.distance_m)

    teams_present = {d.team for d in teamed_sorted}
    if len(teams_present) < 2:
        # มีลูกแค่ทีมเดียวที่กำหนดไว้ (อีกทีมอาจยังไม่ได้คลิกกำหนด) คำนวณแต้มเทียบกันไม่ได้
        return None

    winning_team = teamed_sorted[0].team
    points = 0
    for d in teamed_sorted:
        if d.team == winning_team:
            points += 1
        else:
            break  # หยุดนับทันทีที่เจอลูกฝ่ายตรงข้ามลูกแรก

    closest_by_team = {}
    for d in teamed_sorted:
        if d.team not in closest_by_team:
            closest_by_team[d.team] = d.distance_m

    scores = []
    for team in ("red", "blue"):
        if team not in closest_by_team:
            continue
        scores.append(TeamScore(
            team=team,
            points=points if team == winning_team else 0,
            closest_distance_m=closest_by_team[team],
        ))

    return scores


if __name__ == "__main__":
    # ทดสอบ distance module: คำนวณระยะจากวิดีโอจำลอง เทียบกับ ground truth จริง
    import cv2
    import json
    from detection import HoughCircleDetector, build_court_mask
    from tracking import CentroidTracker

    with open("/home/claude/petanque_overlay/assets/ground_truth.json") as f:
        gt = json.load(f)

    image_pts = gt["court_corners_image"]
    world_pts = [
        [0.0, 0.0],
        [gt["court_w_m"], 0.0],
        [gt["court_w_m"], gt["court_h_m"]],
        [0.0, gt["court_h_m"]],
    ]
    calibrator = Calibrator(image_pts, world_pts)

    cap = cv2.VideoCapture("/home/claude/petanque_overlay/assets/synthetic_petanque.mp4")
    mask = build_court_mask((gt["frame_h"], gt["frame_w"]), gt["court_corners_image"])
    detector = HoughCircleDetector(ball_min_radius=5, ball_max_radius=25)
    tracker = CentroidTracker(max_match_distance=40, min_hits_to_confirm=3, max_misses_before_drop=8)

    # เช็คที่เฟรมสุดท้าย (เฟรม 179) ซึ่งลูกเคลื่อนที่หยุดแล้ว เทียบกับ ground truth
    target_frame = 179
    pig_world_true = np.array(gt["pig_world"])
    balls_world_true = np.array(gt["frames"][target_frame]["balls_world"])
    true_distances = sorted(np.linalg.norm(balls_world_true - pig_world_true, axis=1))

    for f in range(target_frame + 1):
        ret, frame = cap.read()
        if not ret:
            break
        detections = detector.detect(frame, roi_mask=mask)
        tracks = tracker.update(detections)

    cap.release()

    result = compute_distances_to_pig(tracks, calibrator)

    print("=== ผลลัพธ์จาก pipeline (ตรวจจับ+คำนวณ) ===")
    print(f"pig_detected: {result.pig_detected}")
    for d in result.distances:
        print(f"  track_id={d.track_id}  rank={d.rank}  distance={d.distance_m:.3f} m")

    print("\n=== Ground truth (ค่าจริงที่ใช้สร้างวิดีโอจำลอง) ===")
    for i, dist in enumerate(true_distances, start=1):
        print(f"  rank={i}  distance={dist:.3f} m")

    print("\nหมายเหตุ: ลำดับ rank ควรตรงกัน และค่าระยะทางควรใกล้เคียงกันมาก "
          "(ความต่างเล็กน้อยมาจาก error ของ Hough Circle ในการระบุจุดศูนย์กลางวงกลม)")

    # ทดสอบเคสสำคัญ: หมูออกนอกสนาม/นอกเฟรม (ไม่มี pig track เลย)
    print("\n=== ทดสอบเคสหมูออกนอกสนาม (ไม่มี pig track) ===")
    ball_only_tracks = [t for t in tracks if t.label == "ball"]
    result_no_pig = compute_distances_to_pig(ball_only_tracks, calibrator)
    print(f"pig_detected: {result_no_pig.pig_detected} (ควรเป็น False)")
    print(f"distances: {result_no_pig.distances} (ควรเป็น list ว่าง)")
