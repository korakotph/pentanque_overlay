"""
calibration.py
รับจุดอ้างอิง 4 จุดในภาพ (พิกเซล) ที่ตรงกับมุมสนามจริง (เมตร)
แล้วคำนวณ homography matrix สำหรับแปลงพิกัดไปมาระหว่าง "ภาพ" <-> "โลกจริง"

วิธีใช้งานจริง (เวอร์ชัน production):
- ผู้ใช้คลิก 4 จุดบนเฟรมแรกของวิดีโอ (มุมสนาม หรือจุดอ้างอิงที่รู้ระยะจริง)
- ระบุขนาดสนามจริง (กว้าง x ยาว เมตร) ที่จุดเหล่านั้นแทน
- เรียก Calibrator(...) เพื่อใช้แปลงพิกัดต่อไปได้ตลอดทั้งคลิป (ถ้ากล้องไม่ขยับ)
- ถ้ากล้องขยับ/ซูม ระหว่างคลิป ต้อง re-calibrate ใหม่ในช่วงที่มุมเปลี่ยน
"""

import cv2
import numpy as np


class Calibrator:
    def __init__(self, image_points, world_points):
        """
        image_points: list ของ 4 จุด [(x_px, y_px), ...] เรียงตามลำดับเดียวกับ world_points
        world_points: list ของ 4 จุด [(x_m, y_m), ...] พิกัดจริงที่สัมพันธ์กัน (หน่วยเมตร)

        ลำดับจุดต้องตรงกัน เช่น TL, TR, BR, BL ทั้งสองชุด
        """
        assert len(image_points) == 4 and len(world_points) == 4, \
            "ต้องใช้ 4 จุดพอดี สำหรับคำนวณ homography"

        self.image_points = np.array(image_points, dtype=np.float32)
        self.world_points = np.array(world_points, dtype=np.float32)

        # H: image -> world
        self.H_img_to_world, status = cv2.findHomography(
            self.image_points, self.world_points
        )
        # H inverse: world -> image (เผื่อใช้วาด overlay กลับ)
        self.H_world_to_img, _ = cv2.findHomography(
            self.world_points, self.image_points
        )

        if self.H_img_to_world is None:
            raise ValueError("คำนวณ homography ไม่สำเร็จ ตรวจสอบจุดอ้างอิงอีกครั้ง "
                              "(4 จุดต้องไม่อยู่ในแนวเส้นตรงเดียวกัน)")

    def image_to_world(self, point_px):
        """แปลงจุดภาพ (x_px, y_px) -> พิกัดจริง (x_m, y_m)"""
        pt = np.array([[point_px]], dtype=np.float32)
        world_pt = cv2.perspectiveTransform(pt, self.H_img_to_world)
        return tuple(world_pt[0, 0])

    def world_to_image(self, point_m):
        """แปลงพิกัดจริง (x_m, y_m) -> จุดภาพ (x_px, y_px)"""
        pt = np.array([[point_m]], dtype=np.float32)
        img_pt = cv2.perspectiveTransform(pt, self.H_world_to_img)
        return tuple(img_pt[0, 0])

    def pixel_distance_to_meters(self, p1_px, p2_px):
        """คำนวณระยะห่างจริง (เมตร) ระหว่าง 2 จุดบนภาพ"""
        w1 = np.array(self.image_to_world(p1_px))
        w2 = np.array(self.image_to_world(p2_px))
        return float(np.linalg.norm(w1 - w2))


def calibrate_by_mouse_click(video_path, frame_index=0, window_name="Calibration - คลิก 4 จุดมุมสนามตามเข็มนาฬิกา (TL,TR,BR,BL)"):
    """
    เปิดเฟรมแรกของวิดีโอ ให้ผู้ใช้คลิก 4 จุดด้วยเมาส์ (สำหรับรันบนเครื่อง local ที่มีหน้าจอ)
    คืนค่าเป็น list ของจุดภาพ [(x,y), ...] ตามลำดับที่คลิก

    หมายเหตุ: ฟังก์ชันนี้ใช้ cv2.imshow ซึ่งต้องรันในสภาพแวดล้อมที่มี GUI (ไม่ใช่ headless server)
    สำหรับ headless / web ให้ใช้ฟรอนต์เอนด์ (เช่น HTML canvas) ส่งพิกัดที่คลิกมาแทน
    """
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise IOError(f"ไม่สามารถอ่านเฟรมที่ {frame_index} จากวิดีโอ: {video_path}")

    points = []
    display = frame.copy()

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((float(x), float(y)))
            cv2.circle(display, (x, y), 6, (0, 0, 255), -1)
            cv2.putText(display, str(len(points)), (x + 8, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow(window_name, display)

    cv2.imshow(window_name, display)
    cv2.setMouseCallback(window_name, on_click)

    while len(points) < 4:
        if cv2.waitKey(20) & 0xFF == 27:  # กด ESC เพื่อยกเลิก
            break

    cv2.destroyWindow(window_name)
    return points


if __name__ == "__main__":
    # ทดสอบ calibration ด้วยจุดมุมสนามจากวิดีโอจำลอง (อ่านจาก ground_truth.json)
    import json

    with open("/home/claude/petanque_overlay/assets/ground_truth.json") as f:
        gt = json.load(f)

    image_pts = gt["court_corners_image"]   # TL, TR, BR, BL (พิกเซล)
    world_pts = [
        [0.0, 0.0],
        [gt["court_w_m"], 0.0],
        [gt["court_w_m"], gt["court_h_m"]],
        [0.0, gt["court_h_m"]],
    ]

    calib = Calibrator(image_pts, world_pts)

    # ทดสอบ: แปลงตำแหน่งหมู (world) -> image -> กลับเป็น world อีกที ต้องได้ค่าเดิม
    pig_world_true = gt["pig_world"]
    pig_img = calib.world_to_image(pig_world_true)
    pig_world_roundtrip = calib.image_to_world(pig_img)

    print("หมู (world จริง):        ", pig_world_true)
    print("หมู (image ที่แปลงได้):   ", pig_img)
    print("หมู (world กลับมา):      ", pig_world_roundtrip)
    err = np.linalg.norm(np.array(pig_world_true) - np.array(pig_world_roundtrip))
    print(f"ความผิดพลาด round-trip: {err:.6f} เมตร (ควรใกล้ 0)")
