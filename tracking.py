"""
tracking.py
ติดตามวัตถุ (ลูกเปตอง/หมู) ข้ามเฟรม เพื่อ:
1. รักษา "identity" ของลูกแต่ละลูกให้สม่ำเสมอ (ไม่ใช่ตรวจจับใหม่ทุกเฟรมแบบไม่เชื่อมกัน)
2. กรอง false positive ที่ไม่ต่อเนื่อง (เช่น noise ที่ปรากฏแค่ 1-2 เฟรมแล้วหายไป)
3. กัน "กระพริบ" เวลา detection พลาดไปบางเฟรม (ใช้ตำแหน่งล่าสุดเติมแทนชั่วคราว)

ใช้วิธี nearest-neighbor matching แบบง่าย (greedy) เพราะจำนวนวัตถุในเปตองมีน้อย (~13 ลูก/เกม)
ไม่จำเป็นต้องใช้ของหนักอย่าง Deep SORT
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from detection import Detection


@dataclass
class Track:
    track_id: int
    label: str
    x: float
    y: float
    radius: float
    age: int = 0                 # จำนวนเฟรมที่ track นี้มีตัวตนมาแล้ว
    hits: int = 0                 # จำนวนเฟรมที่ "เจอจริง" (ไม่ใช่เฟรมที่เติมตำแหน่งเดา)
    misses: int = 0               # จำนวนเฟรมติดต่อกันที่ "ไม่เจอ"
    confirmed: bool = False       # ผ่านเกณฑ์ขั้นต่ำแล้วถือว่าเป็นวัตถุจริง ไม่ใช่ noise
    team: Optional[str] = None    # "red" / "blue" / None (ยังไม่กำหนด หรือเป็นลูกหมู)


class CentroidTracker:
    def __init__(
        self,
        max_match_distance=40.0,   # พิกเซล: ระยะไกลสุดที่ยอมให้จับคู่เป็นวัตถุเดียวกันข้ามเฟรม
        min_hits_to_confirm=3,      # ต้องเจอกี่เฟรมติดต่อกันก่อนถือว่าเป็นวัตถุจริง (กัน noise วาบเดียว)
        max_misses_before_drop=10,  # เจอหายไปกี่เฟรมติดต่อกันก่อนลบ track ทิ้ง (กันลูกถูกบังชั่วคราว)
        pig_max_misses_before_drop=5,  # หมูลบเร็วกว่าลูกทั่วไป — มีแค่ 1 ตัวในสนาม ถ้าหายไปนาน
                                         # (เช่นถูกตีออกนอกสนาม/นอกเฟรม) ไม่ควรค้างตำแหน่งเก่าไว้นาน
                                         # เพราะจะถูกใช้คำนวณระยะผิดพลาดทันทีที่ตรวจพบลูกเปตอง
    ):
        self.max_match_distance = max_match_distance
        self.min_hits_to_confirm = min_hits_to_confirm
        self.max_misses_before_drop = max_misses_before_drop
        self.pig_max_misses_before_drop = pig_max_misses_before_drop
        self.tracks: Dict[int, Track] = {}
        self._next_id = 1

    def update(self, detections: List[Detection]) -> List[Track]:
        unmatched_detections = list(range(len(detections)))
        unmatched_tracks = list(self.tracks.keys())

        # คำนวณคู่ที่ใกล้กันที่สุดแบบ greedy (เรียงจากใกล้สุดไปไกลสุด)
        pairs = []
        for tid in unmatched_tracks:
            t = self.tracks[tid]
            for di in unmatched_detections:
                d = detections[di]
                if t.label != d.label:
                    continue  # ไม่จับคู่ข้ามชนิด (ลูกเปตอง <-> หมู)
                dist = np.hypot(t.x - d.x, t.y - d.y)
                if dist <= self.max_match_distance:
                    pairs.append((dist, tid, di))
        pairs.sort(key=lambda p: p[0])

        matched_track_ids = set()
        matched_det_idx = set()
        for dist, tid, di in pairs:
            if tid in matched_track_ids or di in matched_det_idx:
                continue
            d = detections[di]
            t = self.tracks[tid]
            t.x, t.y, t.radius = d.x, d.y, d.radius
            t.age += 1
            t.hits += 1
            t.misses = 0
            if t.hits >= self.min_hits_to_confirm:
                t.confirmed = True
            matched_track_ids.add(tid)
            matched_det_idx.add(di)

        # track ที่ไม่ถูกจับคู่ -> เพิ่ม miss count
        for tid in unmatched_tracks:
            if tid not in matched_track_ids:
                t = self.tracks[tid]
                t.misses += 1
                t.age += 1

        # detection ที่ไม่ถูกจับคู่ -> สร้าง track ใหม่ (ยังไม่ confirmed จนกว่าจะเจอซ้ำพอ)
        for di in range(len(detections)):
            if di not in matched_det_idx:
                d = detections[di]
                new_track = Track(
                    track_id=self._next_id,
                    label=d.label,
                    x=d.x, y=d.y, radius=d.radius,
                    age=1, hits=1, misses=0,
                    confirmed=(self.min_hits_to_confirm <= 1),
                )
                self.tracks[self._next_id] = new_track
                self._next_id += 1

        # ลบ track ที่หายไปนานเกินกำหนด — หมูใช้เกณฑ์ที่เข้มกว่า (ลบเร็วกว่า) เพราะมีแค่ 1 ตัว
        # ในสนาม ถ้าหายไปนาน (เช่นถูกตีออกนอกสนาม/นอกเฟรม) ไม่ควรค้างตำแหน่งเก่าไว้ให้ใช้คำนวณผิด
        to_drop = []
        for tid, t in self.tracks.items():
            limit = self.pig_max_misses_before_drop if t.label == "pig" else self.max_misses_before_drop
            if t.misses > limit:
                to_drop.append(tid)
        for tid in to_drop:
            del self.tracks[tid]

        # ป้องกันมี "pig" มากกว่า 1 track พร้อมกัน (เช่นช่วงเปลี่ยนเทิร์น หมูถูกโยนใหม่ที่ตำแหน่ง
        # ไกลจากเดิมเกิน max_match_distance ทำให้ตัวเก่ายังไม่ถูกลบ แต่ตัวใหม่ก็ถูกสร้างขึ้นมาแล้ว)
        # ทันทีที่ pig ตัวใหม่ confirmed แล้ว ให้ลบ pig ตัวอื่นที่เก่ากว่าทิ้งทั้งหมด เพื่อไม่ให้
        # มีหมู 2 ตัวพร้อมกันมาทำให้คำนวณระยะกำกวม/ผิดตำแหน่ง
        pig_tracks = [(tid, t) for tid, t in self.tracks.items() if t.label == "pig" and t.confirmed]
        if len(pig_tracks) > 1:
            pig_tracks.sort(key=lambda item: item[1].age)  # อายุน้อย = ใหม่กว่า = ตัวจริง
            keep_tid = pig_tracks[0][0]
            for tid, _ in pig_tracks[1:]:
                del self.tracks[tid]

        # คืนเฉพาะ track ที่ confirmed แล้ว (กรอง noise ที่เจอแค่ 1-2 เฟรม)
        return [t for t in self.tracks.values() if t.confirmed]

    def assign_team(self, track_id: int, team: Optional[str]) -> bool:
        """
        กำหนดทีม (\"red\" หรือ \"blue\") ให้กับลูกที่มี track_id นี้
        ใช้ตอนเริ่มเกม (ผู้ใช้คลิกเลือกว่าลูกไหนเป็นของทีมไหนในเฟรมแรก)
        ค่า team จะติดอยู่กับ track_id นี้ตลอดไป ไม่ว่าลูกจะขยับไปไหนในคลิป
        คืนค่า True ถ้าสำเร็จ, False ถ้าไม่พบ track_id นี้
        """
        if team not in (None, "red", "blue"):
            raise ValueError('team ต้องเป็น "red", "blue", หรือ None เท่านั้น')
        t = self.tracks.get(track_id)
        if t is None:
            return False
        if t.label != "ball":
            return False  # กำหนดทีมได้แค่ลูกเปตอง ไม่ใช่ลูกหมู
        t.team = team
        return True

    def get_track(self, track_id: int) -> Optional[Track]:
        """ดึง track ปัจจุบันตาม track_id (เผื่อใช้ตรวจสอบสถานะ/ตำแหน่งก่อนกำหนดทีม)"""
        return self.tracks.get(track_id)

    def unassigned_ball_tracks(self) -> List[Track]:
        """คืนค่า list ของลูกเปตองที่ยังไม่ได้กำหนดทีม (ใช้ตรวจสอบว่าตั้งทีมครบหรือยัง)"""
        return [t for t in self.tracks.values()
                if t.label == "ball" and t.confirmed and t.team is None]


if __name__ == "__main__":
    # ทดสอบ tracking กับวิดีโอจำลองทั้งคลิป: เช็คว่า track id คงที่ตลอด + noise ถูกกรองออก
    import cv2
    import json
    from detection import HoughCircleDetector, build_court_mask

    with open("/home/claude/petanque_overlay/assets/ground_truth.json") as f:
        gt = json.load(f)

    cap = cv2.VideoCapture("/home/claude/petanque_overlay/assets/synthetic_petanque.mp4")
    mask = build_court_mask((gt["frame_h"], gt["frame_w"]), gt["court_corners_image"])

    detector = HoughCircleDetector(min_radius=5, max_radius=25)
    tracker = CentroidTracker(max_match_distance=40, min_hits_to_confirm=3, max_misses_before_drop=8)

    n_frames = len(gt["frames"])
    confirmed_counts = []

    for f in range(n_frames):
        ret, frame = cap.read()
        if not ret:
            break
        detections = detector.detect(frame, roi_mask=mask)
        confirmed_tracks = tracker.update(detections)
        confirmed_counts.append(len(confirmed_tracks))

    cap.release()

    print(f"จำนวนเฟรมทั้งหมด: {n_frames}")
    print(f"จำนวน confirmed track เฉลี่ยต่อเฟรม: {np.mean(confirmed_counts):.2f}")
    print(f"จำนวน confirmed track เฟรมสุดท้าย: {confirmed_counts[-1]} (ควรเป็น 5 = ลูก 4 + หมู 1)")
    print(f"min={min(confirmed_counts)} max={max(confirmed_counts)}")
