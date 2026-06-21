"""
detection.py
ตรวจจับลูกเปตอง / ลูกหมู ในเฟรมเดียว ด้วยวิธีผสม (hybrid):

1. ลูกหมู (cochonnet): ใช้ "color-blob detection" (หา contour ของพื้นที่สีเหลือง-เขียวสด)
   เพราะลูกหมูมีขนาดเล็กมาก (เส้นผ่านศูนย์กลางจริง ~30mm เทียบลูกเปตอง ~75mm)
   ทำให้ Hough Circle หาตัวกลมไม่ค่อยเจอ แต่สีของมันต่างจากพื้นชัดเจนมาก จึงใช้สีง่ายกว่า

2. ลูกเปตอง: ใช้ Hough Circle Transform (หาทรงกลม) + กรองด้วย solid-object check
   (ลูกเปตองสีเทาเข้ม saturation ต่ำ ไม่มีสีเด่นพอจะแยกด้วยสีอย่างเดียวได้)

ค่าพารามิเตอร์เริ่มต้นในไฟล์นี้ปรับมาจากการวัดค่าจริงจากภาพตัวอย่างสนามเปตอง
(แสงกลางแจ้ง, พื้นคอนกรีต/กรวด) — ถ้าใช้กับวิดีโออื่นที่แสง/กล้องต่างกันมาก
ควรปรับ pig_hsv_lower/upper และ min_radius/max_radius ใหม่

ข้อจำกัดสำคัญ (ต้องรู้ก่อนใช้งานจริง):
- วิธีนี้เป็น classic CV ไม่ใช่ deep learning จะพลาดได้ง่ายเมื่อ:
  - ลูกเปตองซ้อนทับกัน หรือถูกเงาบัง
  - แสงเปลี่ยนแปลงมาก (เมฆบัง, กลางวัน/เย็น)
  - พื้นสนามมีของอื่นที่กลมๆ คล้ายลูก (ก้อนหิน ฝาขวดน้ำ)
- ROI mask (จำกัดพื้นที่ค้นหาแค่ในสนาม) สำคัญมาก ช่วยตัด false positive จาก
  พื้นหลัง (ต้นไม้, คน, ป้าย) ได้เกือบทั้งหมด ควร calibrate สนามก่อนเสมอ
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class Detection:
    x: float             # พิกเซล x ของจุดศูนย์กลาง
    y: float              # พิกเซล y ของจุดศูนย์กลาง
    radius: float          # พิกเซล รัศมี (โดยประมาณ)
    label: str = "ball"     # "ball" (ลูกเปตอง) หรือ "pig" (ลูกหมู)
    confidence: float = 1.0


class HybridPetanqueDetector:
    """
    Detector แบบผสม: color-blob สำหรับหมู + Hough Circle สำหรับลูกเปตอง
    """

    def __init__(
        self,
        # --- พารามิเตอร์สำหรับตรวจจับลูกหมู (color blob) ---
        pig_hsv_lower=(18, 60, 100),
        pig_hsv_upper=(42, 255, 255),
        pig_min_area=50,         # พื้นที่ contour ขั้นต่ำ (พิกเซล^2) — ปรับขึ้นจาก 15 เพราะพบว่า
                                  # noise เล็กๆตามขอบสนาม/รอยต่อสี (เช่น anti-aliasing ที่ขอบเส้น)
                                  # มี area ราว 6-27px^2 และบางครั้งดู "กลม" พอจะผ่าน circularity filter
                                  # ได้ (contour เล็กมากมักดูกลมโดยบังเอิญ) ขณะที่หมูจริงมี area ~150-200px^2
                                  # ขึ้นไป (ขึ้นกับความละเอียดวิดีโอ) ค่า 50 จึงเป็นจุดกึ่งกลางที่ตัด noise
                                  # ได้แต่ยังไม่ตัดหมูจริงทิ้งไปด้วย — ควรปรับตามความละเอียดวิดีโอจริงเสมอ
        pig_max_area=2000,      # พื้นที่ contour สูงสุด กันพื้นที่สีเหลืองใหญ่ผิดปกติ (เสื้อ, ป้าย)
        pig_min_circularity=0.4,  # ความกลม 0-1 (1=กลมสมบูรณ์) กรอง blob ที่บูดเบี้ยวเกินไป
                                  # ลดจาก 0.5 → 0.4 เพราะหมูที่ตำแหน่งบางมุมได้ค่า ~0.45 แม้ใช้
                                  # ellipse kernel แล้ว — noise เล็ก (area<50) ถูกกรองด้วย pig_min_area
                                  # อยู่แล้ว จึงไม่จำเป็นต้องพึ่ง circularity เข้มมาก

        # --- พารามิเตอร์สำหรับตรวจจับลูกเปตอง (Hough Circle) ---
        ball_dp=1.2,
        ball_min_dist=18,
        ball_param1=80,
        ball_param2=26,
        ball_min_radius=10,
        ball_max_radius=28,
        ball_min_contrast=15,   # ความต่างสีขั้นต่ำระหว่างใจกลาง-รอบนอก (กันวงกลมตกแต่ง/เส้นสนาม)
    ):
        self.pig_hsv_lower = np.array(pig_hsv_lower)
        self.pig_hsv_upper = np.array(pig_hsv_upper)
        self.pig_min_area = pig_min_area
        self.pig_max_area = pig_max_area
        self.pig_min_circularity = pig_min_circularity

        self.ball_dp = ball_dp
        self.ball_min_dist = ball_min_dist
        self.ball_param1 = ball_param1
        self.ball_param2 = ball_param2
        self.ball_min_radius = ball_min_radius
        self.ball_max_radius = ball_max_radius
        self.ball_min_contrast = ball_min_contrast

    def detect(self, frame_bgr, roi_mask: Optional[np.ndarray] = None) -> List[Detection]:
        pig_detections = self._detect_pig(frame_bgr, roi_mask)
        ball_detections = self._detect_balls(frame_bgr, roi_mask, exclude=pig_detections)
        return pig_detections + ball_detections

    # ---------------- ลูกหมู: color blob ----------------

    def _detect_pig(self, frame_bgr, roi_mask) -> List[Detection]:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.pig_hsv_lower, self.pig_hsv_upper)

        if roi_mask is not None:
            mask = cv2.bitwise_and(mask, mask, mask=roi_mask)

        # ลบ noise เล็กๆ และเติมรูเล็กๆ ใน blob
        # ใช้ ellipse kernel แทน square kernel เพื่อให้ผลลัพธ์มนกว่า — square kernel
        # ทำให้ contour มีขอบหยักจาก noise จุดเล็กที่ถูกเชื่อมเข้ามา ส่งผลให้ circularity
        # ของหมูจริงตกต่ำกว่า threshold (พบ 0.393 < 0.5 ใน false-negative case)
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < self.pig_min_area or area > self.pig_max_area:
                continue

            perimeter = cv2.arcLength(c, True)
            if perimeter <= 0:
                continue
            circularity = 4 * np.pi * area / (perimeter ** 2)
            if circularity < self.pig_min_circularity:
                continue

            # กรองเพิ่ม: เช็ค aspect ratio ของ bounding box กันเส้นขอบสนาม/รอยต่อสีที่ยาวบาง
            # (อาจผ่าน area+circularity ได้บังเอิญถ้าเส้นนั้นโค้งงอเล็กน้อย) วัตถุกลมจริงควร
            # มี bounding box ใกล้เคียงสี่เหลี่ยมจัตุรัส (aspect ratio ใกล้ 1.0)
            _, _, bw, bh = cv2.boundingRect(c)
            aspect_ratio = max(bw, bh) / max(1, min(bw, bh))
            if aspect_ratio > 1.5:  # เข้มขึ้นจาก 1.8 เพื่อชดเชยที่ circularity threshold ลดลง
                continue

            (x, y), r = cv2.minEnclosingCircle(c)
            confidence = float(min(1.0, circularity))
            candidates.append(Detection(x=float(x), y=float(y), radius=float(r),
                                         label="pig", confidence=confidence))

        # ปกติในสนามเปตองมีหมูแค่ 1 ลูก ถ้าเจอหลาย candidate ให้เลือกตัวที่กลมที่สุด/มั่นใจสุด
        candidates.sort(key=lambda d: -d.confidence)
        return candidates[:1]

    # ---------------- ลูกเปตอง: Hough Circle ----------------

    def _detect_balls(self, frame_bgr, roi_mask, exclude: List[Detection]) -> List[Detection]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (7, 7), 1.5)

        if roi_mask is not None:
            gray = cv2.bitwise_and(gray, gray, mask=roi_mask)

        # หมายเหตุ: เคยทดลองเพิ่ม pass ที่สอง (param ต่ำกว่า) เพื่อจับลูกไกล/contrast ต่ำ
        # แต่พบว่า sensitive เกินไปจนสร้าง false positive จากพื้นกรวด/texture หลายร้อยจุด
        # (ดูบันทึกการทดสอบ) จึงตัดสินใจใช้ 1 pass เดียวที่ strict พอ ยอมรับว่าจะพลาดลูก
        # ที่อยู่ไกลมาก/แสงตกกระทบน้อยในบางเฟรม ดีกว่าต้องมาคัดกรอง noise จำนวนมาก
        #
        # min_dist คำนวณจาก min_radius แบบไดนามิก (ไม่ใช้ค่าคงที่) เพื่อให้แยกลูกที่อยู่
        # ติดกันสนิทได้ถูกต้อง — สำคัญมากเมื่อมีลูกจำนวนมากในสนาม (เกมจริงมีได้ถึง 12 ลูก)
        # ลูก 2 ลูกที่แตะกันพอดี จุดศูนย์กลางจะห่างกัน ~2*radius จึงตั้ง min_dist ให้ต่ำกว่านั้น
        # เล็กน้อย (1.3x ของ min_radius) เพื่อให้ Hough ยังแยกออกจากกันได้แม้ลูกชิดกันมาก
        effective_min_dist = min(self.ball_min_dist, self.ball_min_radius * 1.3)

        circles = cv2.HoughCircles(
            gray,
            cv2.HOUGH_GRADIENT,
            dp=self.ball_dp,
            minDist=effective_min_dist,
            param1=self.ball_param1,
            param2=self.ball_param2,
            minRadius=self.ball_min_radius,
            maxRadius=self.ball_max_radius,
        )

        raw_candidates: List[Detection] = []
        if circles is not None:
            for c in circles[0]:
                x, y, r = float(c[0]), float(c[1]), float(c[2])

                if self._overlaps_existing(x, y, r, exclude):
                    continue
                if not self._is_solid_object(frame_bgr, x, y, r):
                    continue

                raw_candidates.append(Detection(x=x, y=y, radius=r, label="ball", confidence=1.0))

        # Hough บางครั้งเจอวงกลมซ้อนกันหลายวงในตำแหน่งใกล้เคียงกันสำหรับลูกเดียวกัน (รัศมีต่างกันเล็กน้อย)
        # รวมให้เหลือจุดเดียวต่อลูก
        return self._merge_duplicates(raw_candidates)

    def _merge_duplicates(self, candidates: List[Detection], merge_dist_frac=2.2) -> List[Detection]:
        """
        รวม detection ที่ชี้ไปยังลูกเดียวกัน (จากหลาย pass / หลายวงกลมที่ Hough เจอซ้อนกัน)
        เป็นจุดเดียว โดยใช้ greedy clustering: จัดกลุ่มจุดที่อยู่ใกล้กันมากกว่า merge_dist_frac
        ของรัศมีเฉลี่ย แล้วแทนกลุ่มนั้นด้วยตำแหน่ง/รัศมีเฉลี่ยถ่วงน้ำหนักด้วย confidence
        """
        if not candidates:
            return []

        remaining = list(candidates)
        merged: List[Detection] = []

        while remaining:
            base = remaining.pop(0)
            cluster = [base]

            still_remaining = []
            for cand in remaining:
                dist = np.hypot(base.x - cand.x, base.y - cand.y)
                avg_r = (base.radius + cand.radius) / 2.0
                if dist < avg_r * merge_dist_frac:
                    cluster.append(cand)
                else:
                    still_remaining.append(cand)
            remaining = still_remaining

            total_w = sum(c.confidence for c in cluster) or len(cluster)
            mean_x = sum(c.x * c.confidence for c in cluster) / total_w
            mean_y = sum(c.y * c.confidence for c in cluster) / total_w
            mean_r = sum(c.radius * c.confidence for c in cluster) / total_w
            best_conf = max(c.confidence for c in cluster)

            merged.append(Detection(x=mean_x, y=mean_y, radius=mean_r,
                                     label="ball", confidence=best_conf))

        return merged

    @staticmethod
    def _overlaps_existing(x, y, r, existing: List[Detection], overlap_frac=0.6):
        for e in existing:
            dist = np.hypot(x - e.x, y - e.y)
            if dist < (r + e.radius) * overlap_frac:
                return True
        return False

    def _is_solid_object(self, frame_bgr, x, y, r, min_contrast=None):
        """เทียบสีใจกลางวงกลมกับรอบนอก เพื่อกรองวงกลม 'กลวง' (เส้นตกแต่งสนาม ไม่ใช่วัตถุทึบจริง)"""
        if min_contrast is None:
            min_contrast = self.ball_min_contrast
        h, w = frame_bgr.shape[:2]

        def mean_color(cx, cy, radius_frac):
            rr = max(1, int(r * radius_frac))
            x0, x1 = max(0, int(cx - rr)), min(w, int(cx + rr))
            y0, y1 = max(0, int(cy - rr)), min(h, int(cy + rr))
            if x1 <= x0 or y1 <= y0:
                return None
            return frame_bgr[y0:y1, x0:x1].reshape(-1, 3).mean(axis=0)

        inner = mean_color(x, y, 0.4)
        outer_x0, outer_x1 = max(0, int(x - r * 1.8)), min(w, int(x + r * 1.8))
        outer_y0, outer_y1 = max(0, int(y - r * 1.8)), min(h, int(y + r * 1.8))
        outer_patch = frame_bgr[outer_y0:outer_y1, outer_x0:outer_x1].reshape(-1, 3)

        if inner is None or outer_patch.size == 0:
            return False

        contrast = float(np.linalg.norm(inner.astype(np.float32) - outer_patch.mean(axis=0).astype(np.float32)))
        return contrast >= min_contrast


# alias เผื่อโค้ดเก่าที่เรียกชื่อ HoughCircleDetector อยู่ (เช่น tracking.py test, pipeline.py)
HoughCircleDetector = HybridPetanqueDetector


def build_court_mask(frame_shape, court_corners_image):
    """สร้าง mask จำกัดการค้นหาให้อยู่แค่ในขอบสนาม (ลด false positive จากพื้นหลังได้มาก)"""
    mask = np.zeros(frame_shape[:2], dtype=np.uint8)
    pts = np.array(court_corners_image, dtype=np.int32)
    cv2.fillPoly(mask, [pts], 255)
    return mask


if __name__ == "__main__":
    # ทดสอบกับภาพจริงจากสนามเปตอง (ที่ผู้ใช้อัปโหลดมา)
    img = cv2.imread("/home/claude/petanque_overlay/assets/real_frame.png")

    detector = HybridPetanqueDetector()
    # ยังไม่ทำ calibration เต็มรูปแบบ จึงยังไม่ใส่ roi_mask ในการทดสอบนี้
    detections = detector.detect(img)

    print(f"ตรวจพบทั้งหมด: {len(detections)}")
    for d in detections:
        print(f"  label={d.label:5s} x={d.x:.1f} y={d.y:.1f} r={d.radius:.1f} conf={d.confidence:.2f}")

    vis = img.copy()
    for d in detections:
        color = (0, 255, 255) if d.label == "pig" else (255, 80, 0)
        cv2.circle(vis, (int(d.x), int(d.y)), int(d.radius), color, 2)
        cv2.putText(vis, d.label, (int(d.x) - 15, int(d.y) - int(d.radius) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    cv2.imwrite("/home/claude/petanque_overlay/assets/detection_real_test.png", vis)
    print("บันทึกผลลัพธ์ภาพที่: assets/detection_real_test.png")
