# Petanque Video Overlay — สถานะโปรเจกต์

ระบบ overlay วิดีโอเปตอง: ตรวจจับตำแหน่งลูกเปตอง/หมู คำนวณระยะห่างจริง วาดผลทับวิดีโอ
รองรับการแบ่งทีม (แดง/น้ำเงิน) และลูกได้สูงสุด 12 ลูก

## วิธีรันแต่ละโมดูล (เทสในตัวทุกไฟล์)

```bash
pip install opencv-python numpy --break-system-packages

python3 synthetic_test.py   # สร้างวิดีโอจำลอง assets/synthetic_petanque.mp4 + ground_truth.json
python3 calibration.py      # เทส homography (image<->world coordinate)
python3 detection.py        # เทส detection กับเฟรมเดียว
python3 tracking.py         # เทส tracking ทั้งคลิป
python3 distance.py         # เทส คำนวณระยะ + เทียบ ground truth
python3 overlay.py          # เทส overlay กับ 12 ลูกจำลอง + เทสเคสไม่มี pig
python3 pipeline.py         # รัน pipeline เต็ม end-to-end
python3 scoreboard_variants.py  # เทียบ scoreboard 4 สไตล์ (A/B/C/D)
```

## Architecture

```
synthetic_test.py   สร้างวิดีโอจำลองสนามเปตอง (มุมเอียง/perspective) + ground truth สำหรับเทส
calibration.py       Calibrator: แปลงพิกัดภาพ(px) <-> โลกจริง(เมตร) ด้วย homography (4 จุดมุมสนาม)
detection.py         HybridPetanqueDetector:
                       - หมู: color-blob (HSV) + contour + circularity + aspect-ratio filter
                       - ลูกเปตอง: Hough Circle + solid-object contrast filter + dedup
tracking.py          CentroidTracker: greedy nearest-neighbor matching ข้ามเฟรม
                       - Track มี field `team` (red/blue/None) ติดกับ track_id ตลอดอายุ
                       - assign_team(), get_track(), unassigned_ball_tracks()
                       - pig มี max_misses_before_drop ของตัวเอง (ลบเร็วกว่าลูกทั่วไป)
                       - กันมี pig 2 track ซ้อนกัน (เลือกตัวใหม่กว่าทันทีที่ confirm)
distance.py          compute_distances_to_pig() -> DistanceResult(distances, pig_detected)
                       compute_team_score() -> List[TeamScore] (กฎเปตองจริง: นับลูกใกล้กว่าคู่แข่ง)
overlay.py           draw_overlay(): วาดวงกลม/เส้น/เลขอันดับ/leaderboard/แต้มทีม
                       - รองรับ pig_detected=False -> วาดป้าย "PIG NOT DETECTED" ชัดเจน
                       - สีตามทีม (แดง/น้ำเงิน), ขอบขาวเน้นลูกอันดับ 1
pipeline.py          run_pipeline(): รวมทุกโมดูล รับวิดีโอ คืนวิดีโอ overlay
                       detect_initial_tracks(): warmup หา track_id ก่อนให้ผู้ใช้เลือกทีม
scoreboard_variants.py  ไฟล์ทดลอง 4 สไตล์ scoreboard (ยังไม่รวมเข้า overlay.py จริง)
```

## สถานะแต่ละฟีเจอร์

| ฟีเจอร์ | สถานะ |
|---|---|
| Calibration (4-point homography) | ✅ ทำงานถูกต้อง round-trip error = 0 |
| Detection ลูกเปตอง (Hough Circle) | ✅ ใช้ได้กับภาพจริงที่มี ROI เหมาะสม |
| Detection หมู (color blob) | ✅ แก้แล้ว (ellipse kernel + threshold ปรับแล้ว) |
| Tracking + dedup | ✅ ทดสอบแล้วกับวิดีโอจำลอง + ภาพจริง |
| รองรับ 12 ลูก | ✅ ปรับ min_dist แบบไดนามิก + overlay แบบ leaderboard |
| แบ่งทีม (แดง/น้ำเงิน) | ✅ assign_team + compute_team_score ทำงานถูกต้อง |
| เคสหมูออกนอกสนาม | ✅ แก้แล้ว (ellipse kernel + circularity 0.4) |
| Scoreboard 4 สไตล์ | ✅ render ตัวอย่างไว้แล้ว ยังไม่เลือกสไตล์สุดท้าย/รวมเข้า overlay.py |
| UI คลิกเลือก ROI/ทีม | ❌ ยังไม่ทำ (ตอนนี้ทุกอย่างเป็น hardcode coordinates ในเทส) |
| ทดสอบกับวิดีโอจริงเต็มคลิป | ❌ ยังไม่ได้ทำ (ทดสอบแค่ภาพนิ่ง 3 ภาพจาก YouTube) |

## บั๊ก "หมูออกนอกสนาม" — แก้แล้ว ✅

**สาเหตุ:** `_detect_pig()` ใช้ `MORPH_CLOSE` ด้วย square kernel (`np.ones((5,5))`) ทำให้ contour
ขอบหยักจาก noise จุดเล็กรอบข้างที่ถูกเชื่อมเข้ามา — circularity ของหมูจริงตกเหลือ ~0.45 ต่ำกว่า
threshold 0.5

**การแก้ใน `detection.py`:**
1. เปลี่ยน kernel เป็น `cv2.getStructuringElement(cv2.MORPH_ELLIPSE, ...)` ทั้ง OPEN และ CLOSE
2. ลด `pig_min_circularity` จาก 0.5 → 0.4 (noise เล็กยังถูกกรองโดย `pig_min_area=50`)
3. เข้ม aspect-ratio จาก 1.8 → 1.5 เพื่อชดเชย

**ผลทดสอบ `assets/test_pig_leaves.mp4`:**
- เฟรม 30 (หมูอยู่ปกติ): ✅ detect ได้
- เฟรม 75 (หมูออกนอกสนาม): ✅ ไม่เจอ false positive
- เฟรม 120 (หมูโผล่ตำแหน่งใหม่): ✅ detect ได้

**Regression tracking.py:** PASS (last frame = 5 tracks = 4 ลูก + 1 หมู)

## TODO อื่นๆที่คุยไว้แต่ยังไม่ทำ

1. **UI คลิกเลือก ROI/จุด calibration** — ตอนนี้ทุก ROI/court_corners เป็น hardcode
   coordinates ที่หาด้วยมือจากการดู grid overlay บนภาพ ในแอปจริงต้องมี UI (เช่น HTML canvas
   หรือ cv2.setMouseCallback สำหรับ desktop) ให้ผู้ใช้คลิกกำหนดเอง — ดู
   `calibration.py: calibrate_by_mouse_click()` เป็นจุดเริ่มต้น (ใช้ cv2.imshow ซึ่งต้องมี GUI)

2. **UI คลิกเลือกทีม** — `pipeline.py: detect_initial_tracks()` คืน track_id ให้แล้ว
   แต่ยังไม่มี UI ให้คลิกเลือกจริง (ตอนนี้ test script จำลองด้วยการแบ่งซ้าย-ขวาของภาพ)

3. **เลือกสไตล์ scoreboard** — มี 4 ตัวเลือกใน `scoreboard_variants.py`:
   - A: ตารางเต็มมุมซ้ายบน (ตัวที่ใช้ใน overlay.py ตอนนี้)
   - B: VS card กลางบน (RED 0-1 BLUE)
   - C: Lower-third แถบล่างจอ (สไตล์ broadcast)
   - D: Bar chart มุมขวาบน (แท่งกราฟเทียบระยะ)
   ยังไม่ได้ตัดสินใจว่าจะใช้ตัวไหนเป็นค่า default หรือรวมหลายแบบเข้าด้วยกัน

4. **ทดสอบกับวิดีโอจริงเต็มคลิป** — ตอนนี้ทดสอบแค่ภาพนิ่ง 3 ภาพ (screenshot จาก YouTube,
   เก็บพิกัดที่ใช้ทดสอบไว้ใน conversation แต่ไม่ได้เก็บไฟล์ภาพต้นฉบับไว้ใน repo นี้)
   ยังไม่เคยรันกับวิดีโอ .mp4 จริงที่มีการเคลื่อนไหวต่อเนื่อง

5. **Performance** — ปัจจุบันรันได้ ~13-14 fps (ช้ากว่า real-time ถ้าวิดีโอ 30fps)
   เพียงพอสำหรับ post-processing แต่ถ้าต้องการ live broadcast overlay ต้อง optimize เพิ่ม
   (เช่น ลด resolution ก่อน detect, ใช้ multi-threading, หรือสุดท้ายเปลี่ยนไปใช้ GPU-based
   deep learning model แทน classic CV ทั้งหมด)

6. **Deep learning detection (YOLO)** — แนวทางระยะยาวที่คุยไว้ว่า classic CV (Hough Circle)
   มีเพดานความแม่นยำที่จำกัด โดยเฉพาะเมื่อลูกซ้อนกัน/แสงไม่สม่ำเสมอ/ระยะไกล-contrast ต่ำ
   (ทดลองแล้วพบว่า sensitive parameter ที่จับลูกไกลได้ จะสร้าง false positive หลายร้อยจุด
   จาก texture พื้น) ถ้าต้องการความแม่นยำระดับ production ควรเทรนโมเดล object detection
   เฉพาะสำหรับลูกเปตอง/หมู ซึ่งต้องมี dataset ภาพ/วิดีโอเปตองมาก label

## ข้อจำกัดสำคัญที่ต้องรู้ก่อนใช้งานจริง (คุยไว้ตลอด conversation)

- Hough Circle เป็น classic CV ไม่ใช่ AI — แม่นยำกับวิดีโอคุณภาพดี แสงสม่ำเสมอ แต่พลาดง่าย
  เมื่อลูกซ้อนกัน มีเงา หรือพื้นสนามมีลายซับซ้อน
- ROI (พื้นที่ตรวจจับ) ต้องจำเพาะกับแต่ละวิดีโอ/มุมกล้อง ไม่มีค่าคงที่ใช้ได้ทุกที่
- Calibration ต้องทำใหม่ทุกครั้งที่กล้องขยับ/ซูม/ตัด shot ในคลิป YouTube จริงมักมีหลาย
  shot ต้อง calibrate แยกแต่ละช่วง
- cv2.putText ไม่รองรับฟอนต์ไทย (ใช้ภาษาอังกฤษในการวาด overlay จริง)
- เปตองจริงไม่มีสีต่างกันที่ลูก (แยกทีมด้วยลายสลัก) ระบบนี้จึงให้ผู้ใช้กำหนดทีมเองตอน
  เริ่มเกม ไม่ตรวจจับสีทีมจากภาพ
