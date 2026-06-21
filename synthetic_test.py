"""
synthetic_test.py
สร้างวิดีโอจำลองสนามเปตอง (มุมเอียง, perspective) พร้อมลูกเปตองและลูกหมู
สำหรับทดสอบ pipeline (calibration -> detection -> distance -> overlay)
โดยที่เรารู้ "ground truth" ตำแหน่งจริงทุกเฟรม จึงเอามาเช็คความแม่นยำของระบบได้

แนวคิด:
1. กำหนดสนามจริงขนาด 4m x 15m (กติกาเปตองมาตรฐาน ปรับเป็น 4x6 เพื่อให้พอดีเฟรม)
2. กำหนดจุดมุมสนามทั้ง 4 ในพิกัด "โลกจริง" (เมตร)
3. สร้าง homography จำลอง (โลกจริง -> ภาพ) เพื่อทำให้ดูเหมือนกล้องเอียงถ่ายมา
4. วางลูกเปตอง + ลูกหมูในพิกัดจริง แปลงเป็นพิกัดภาพด้วย homography เดียวกัน
5. วาดวงกลมแทนลูกแต่ละลูก ด้วยสีที่ใกล้เคียงของจริง (ลูกเปตอง=เทาเงิน, หมู=เหลือง/ไม้)
6. ขยับลูกเปตองบางลูกข้ามเฟรม (จำลองการโยน) เพื่อทดสอบ tracking
"""

import cv2
import numpy as np
import json
import os

OUT_DIR = "/home/claude/petanque_overlay/assets"
os.makedirs(OUT_DIR, exist_ok=True)

FRAME_W, FRAME_H = 1280, 720
FPS = 30
DURATION_SEC = 6
N_FRAMES = FPS * DURATION_SEC

# ----- 1. สนามจริง (หน่วยเมตร) -----
# เปตองจริงสนามมาตรฐานยาว 15m กว้าง 4m แต่เพื่อให้ทดสอบง่าย
# เราจำลองพื้นที่เล่นเฉพาะโซนที่มีลูกอยู่ ขนาด 4m x 6m
COURT_W_M = 4.0
COURT_H_M = 6.0

# มุมสนามจริง (เมตร) เรียงตามเข็มนาฬิกาจากบนซ้าย: TL, TR, BR, BL
court_corners_world = np.array([
    [0.0, 0.0],
    [COURT_W_M, 0.0],
    [COURT_W_M, COURT_H_M],
    [0.0, COURT_H_M],
], dtype=np.float32)

# ----- 2. มุมสนามในภาพ (จำลองกล้องเอียง/มุมข้างสนาม) -----
# บนภาพ: ขอบไกล (TL,TR) จะแคบกว่าขอบใกล้ (BL,BR) เพราะ perspective
court_corners_image = np.array([
    [430, 140],   # TL (ไกลซ้าย)
    [850, 140],   # TR (ไกลขวา)
    [1080, 650],  # BR (ใกล้ขวา)
    [200, 650],   # BL (ใกล้ซ้าย)
], dtype=np.float32)

# Homography: world(เมตร) -> image(พิกเซล)
H_world_to_image, _ = cv2.findHomography(court_corners_world, court_corners_image)

def world_to_image(pt_xy_m):
    """แปลงพิกัดโลกจริง (เมตร) -> พิกัดภาพ (พิกเซล)"""
    pt = np.array([[pt_xy_m]], dtype=np.float32)  # shape (1,1,2)
    img_pt = cv2.perspectiveTransform(pt, H_world_to_image)
    return img_pt[0, 0]


# ----- 3. กำหนดตำแหน่งลูก (โลกจริง, เมตร) -----
# หมู (cochonnet) - ลูกไม้เล็กสีเหลือง/ไม้
pig_world = np.array([2.0, 4.5])

# ลูกเปตอง 4 ลูก ตำแหน่งเริ่มต้น และตำแหน่งปลายทาง (สำหรับขยับข้ามเฟรม จำลองการโยน)
balls_start = np.array([
    [1.0, 1.0],
    [3.2, 1.5],
    [0.8, 3.0],
    [3.0, 5.2],
], dtype=np.float32)

balls_end = np.array([
    [1.0, 1.0],     # อยู่นิ่ง
    [3.2, 1.5],     # อยู่นิ่ง
    [1.8, 4.2],     # ลูกนี้ขยับเข้ามาใกล้หมู (จำลองการโยนสำเร็จ)
    [3.0, 5.2],     # อยู่นิ่ง
], dtype=np.float32)

# เฟรมที่เริ่มขยับ (ลูกที่ 3 / index 2) สมมติว่าเริ่มขยับช่วงกลางคลิป
MOVE_START_FRAME = int(N_FRAMES * 0.3)
MOVE_END_FRAME = int(N_FRAMES * 0.6)


def interpolate_ball_positions(frame_idx):
    """คำนวณตำแหน่งลูกเปตองทั้งหมด ณ เฟรมที่กำหนด (โลกจริง, เมตร)"""
    positions = balls_start.copy()
    if frame_idx >= MOVE_END_FRAME:
        positions = balls_end.copy()
    elif frame_idx > MOVE_START_FRAME:
        t = (frame_idx - MOVE_START_FRAME) / (MOVE_END_FRAME - MOVE_START_FRAME)
        positions = balls_start + t * (balls_end - balls_start)
    return positions


def draw_court(img):
    """วาดพื้นสนาม (สีน้ำตาล/ดิน) และเส้นขอบสนาม"""
    pts = court_corners_image.astype(np.int32)
    cv2.fillPoly(img, [pts], color=(70, 95, 120))  # โทนดิน/ทราย (BGR)
    cv2.polylines(img, [pts], isClosed=True, color=(40, 60, 80), thickness=3)

    # เส้นวงกลมคาสตา (จุดโยนหมู) - แค่ตกแต่งให้ดูเหมือนสนามจริง ไม่ใช้ในการคำนวณ
    circle_center_world = np.array([COURT_W_M / 2, COURT_H_M - 0.3])
    c_img = world_to_image(circle_center_world).astype(int)
    cv2.circle(img, tuple(c_img), 18, (40, 60, 80), 2)


def draw_ball(img, center_image, radius_px, color_bgr, label=None):
    center = tuple(np.round(center_image).astype(int))
    cv2.circle(img, center, radius_px, color_bgr, thickness=-1)
    cv2.circle(img, center, radius_px, (20, 20, 20), thickness=2)  # ขอบเข้มให้ดูเป็นทรงกลม
    if label:
        cv2.putText(img, label, (center[0] - 10, center[1] - radius_px - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def render_frame(frame_idx):
    img = np.full((FRAME_H, FRAME_W, 3), (110, 140, 90), dtype=np.uint8)  # พื้นหลังหญ้า
    draw_court(img)

    # ลูกเปตองยิ่งอยู่ "ไกล" (y world น้อย) ยิ่งดูเล็กลงเพราะ perspective
    # คำนวณ radius พิกเซลโดยประมาณจากตำแหน่ง depth คร่าวๆ
    def radius_for(world_y, base_r=16):
        # ปรับลดขนาดถ้าอยู่ใกล้ขอบไกลของสนาม (world_y เล็ก)
        depth_factor = 0.6 + 0.4 * (world_y / COURT_H_M)
        return max(6, int(base_r * depth_factor))

    # วาดหมู
    pig_img = world_to_image(pig_world)
    cv2.circle(img, tuple(np.round(pig_img).astype(int)), radius_for(pig_world[1], 9),
               (60, 200, 230), thickness=-1)  # เหลือง/ไม้
    cv2.circle(img, tuple(np.round(pig_img).astype(int)), radius_for(pig_world[1], 9),
               (20, 20, 20), thickness=1)

    # วาดลูกเปตอง (สีเงิน/เทา)
    positions = interpolate_ball_positions(frame_idx)
    for i, p in enumerate(positions):
        img_pt = world_to_image(p)
        r = radius_for(p[1], 16)
        draw_ball(img, img_pt, r, (190, 190, 195))  # สีเงิน (BGR ใกล้เคียง)

    return img, positions


def main():
    video_path = os.path.join(OUT_DIR, "synthetic_petanque.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(video_path, fourcc, FPS, (FRAME_W, FRAME_H))

    ground_truth = {
        "fps": FPS,
        "frame_w": FRAME_W,
        "frame_h": FRAME_H,
        "court_w_m": COURT_W_M,
        "court_h_m": COURT_H_M,
        "court_corners_image": court_corners_image.tolist(),
        "court_corners_world": court_corners_world.tolist(),
        "pig_world": pig_world.tolist(),
        "frames": [],
    }

    for f in range(N_FRAMES):
        img, positions = render_frame(f)
        writer.write(img)
        ground_truth["frames"].append({
            "frame": f,
            "balls_world": positions.tolist(),
        })

    writer.release()

    gt_path = os.path.join(OUT_DIR, "ground_truth.json")
    with open(gt_path, "w") as fp:
        json.dump(ground_truth, fp, indent=2)

    print(f"สร้างวิดีโอจำลองสำเร็จ: {video_path}")
    print(f"Ground truth บันทึกที่: {gt_path}")
    print(f"จำนวนเฟรม: {N_FRAMES}, ขนาด: {FRAME_W}x{FRAME_H}, FPS: {FPS}")


if __name__ == "__main__":
    main()
