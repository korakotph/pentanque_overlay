"""
overlay.py
วาดผลลัพธ์ทับเฟรมวิดีโอ:
- วงกลมล้อมรอบลูกเปตอง สีตามทีม (แดง/น้ำเงิน) ถ้ามีการกำหนดทีมไว้ — ลูกที่ยังไม่กำหนดทีมเป็นสีเทา
- วงแหวนหนาเน้นพิเศษรอบลูกที่เป็นอันดับ 1 (ลูกที่นำอยู่ ใกล้หมูที่สุด)
- เส้นเชื่อมจากลูกเปตองแต่ละลูกไปยังลูกหมู
- เลขอันดับสั้นๆ (#1, #2, ...) ติดอยู่ข้างลูกแต่ละลูก
- ตาราง "leaderboard" สรุปอันดับ+ระยะห่างทั้งหมด + แต้มทีม มุมซ้ายบนของภาพ

ออกแบบให้รองรับลูกได้สูงสุด 12 ลูก (ตามกติกาเปตองจริง: 2 ทีม x 6 ลูก หรือ 3 ทีม x 4 ลูก)
โดยไม่ให้ป้ายข้อความซ้อนทับกันเละเมื่อลูกอยู่ใกล้กันหนาแน่น — แนวทางคือ:
- บนตัวลูกเอง แสดงแค่เลขอันดับสั้นๆ (กินพื้นที่น้อย ไม่ชนกันง่าย)
- รายละเอียดระยะที่ยาวกว่า (เช่น "0.42 m") ย้ายไปไว้ในตารางแยกที่ไม่ทับกับเส้น/ลูกเลย

เรื่องทีม: เปตองจริงใช้ลูกเหล็กแบบเดียวกันทุกลูก (แยกทีมด้วยลายเส้นสลัก ไม่ใช่สี) ระบบนี้
จึงไม่ตรวจจับสีทีมจากภาพ แต่ให้ผู้ใช้กำหนดทีมของแต่ละ track_id ครั้งเดียวตอนเริ่มเกม
ผ่าน tracker.assign_team(track_id, "red"/"blue") แล้วค่านี้จะติดกับลูกนั้นไปตลอดคลิป
"""

import cv2
import numpy as np
from typing import List, Optional
from tracking import Track
from distance import BallDistance, TeamScore

COLOR_PIG = (50, 215, 245)         # เหลือง (BGR)
COLOR_UNASSIGNED = (180, 180, 180)  # เทา - ลูกที่ยังไม่กำหนดทีม
COLOR_RED_TEAM = (60, 60, 235)       # แดง (BGR)
COLOR_BLUE_TEAM = (235, 130, 40)      # น้ำเงิน (BGR)
COLOR_RANK1_RING = (255, 255, 255)     # ขอบขาวหนา เน้นลูกอันดับ 1 (ลูกที่นำอยู่)
COLOR_LINE = (255, 255, 255)
COLOR_TEXT_BG = (0, 0, 0)
COLOR_PANEL_BG = (25, 25, 25)

TEAM_COLORS = {
    "red": COLOR_RED_TEAM,
    "blue": COLOR_BLUE_TEAM,
}


def draw_overlay(frame_bgr, tracks: List[Track], distances: List[BallDistance],
                  pig_detected: bool = True,
                  team_scores: Optional[List[TeamScore]] = None,
                  show_leaderboard: bool = True,
                  scoreboard_style: str = "A") -> np.ndarray:
    """
    frame_bgr: เฟรมต้นฉบับ (จะถูกคัดลอกก่อนวาด ไม่แก้ของเดิม)
    tracks: track ทั้งหมดที่ confirmed (ลูกเปตอง+หมู) ในเฟรมนี้ — รองรับได้ถึง 12 ลูก
    distances: ผลคำนวณระยะห่างจาก distance.py (list ว่างถ้าไม่เจอหมู)
    pig_detected: มาจาก DistanceResult.pig_detected — ถ้า False จะวาดป้ายเตือนชัดเจนบนจอ
        แทนการไม่แสดงอะไรเลย (เคสนี้เกิดได้บ่อยตอนหมูถูกตีออกนอกสนาม/นอกเฟรมกล้อง
        หรือก่อนโยนหมูครั้งแรกของเทิร์น)
    team_scores: ผลคำนวณแต้มทีมจาก distance.compute_team_score (None ถ้ายังไม่กำหนดทีมครบ)
    show_leaderboard: แสดงตารางสรุปอันดับ/ระยะที่มุมซ้ายบนหรือไม่ (แนะนำเปิดไว้เมื่อลูกเยอะ)
    """
    vis = frame_bgr.copy()

    pig_tracks = [t for t in tracks if t.label == "pig"]
    ball_tracks = [t for t in tracks if t.label == "ball"]
    dist_by_track_id = {d.track_id: d for d in distances}

    # วาดหมูก่อน (อยู่ชั้นล่างสุด)
    for pig in pig_tracks:
        center = (int(pig.x), int(pig.y))
        cv2.circle(vis, center, int(pig.radius) + 3, COLOR_PIG, 2)
        _draw_label(vis, center, "PIG", COLOR_PIG, offset_y=-int(pig.radius) - 12, scale=0.45)

    pig = pig_tracks[0] if pig_tracks else None

    # วาดเส้นเชื่อมทุกลูก -> หมู ก่อน (อยู่ใต้วงกลม/เลขอันดับ)
    if pig is not None:
        pig_center = (int(pig.x), int(pig.y))
        for t in ball_tracks:
            center = (int(t.x), int(t.y))
            cv2.line(vis, center, pig_center, COLOR_LINE, 1, cv2.LINE_AA)

    # วาดวงกลม + เลขอันดับสั้นๆ บนลูกแต่ละลูก (ไม่ใส่ระยะตรงนี้ กันป้ายชนกันเมื่อลูกเยอะ)
    for t in ball_tracks:
        center = (int(t.x), int(t.y))
        d = dist_by_track_id.get(t.track_id)

        color = TEAM_COLORS.get(t.team, COLOR_UNASSIGNED)

        # ลูกอันดับ 1 (นำอยู่) ได้ขอบหนาสีขาวเน้นพิเศษ ชั้นนอกสุด เพิ่มเติมจากสีทีมปกติ
        if d is not None and d.rank == 1:
            cv2.circle(vis, center, int(t.radius) + 6, COLOR_RANK1_RING, 2)

        cv2.circle(vis, center, int(t.radius) + 3, color, 2)

        rank_text = f"#{d.rank}" if d is not None else "?"
        _draw_label(vis, center, rank_text, color, offset_y=-int(t.radius) - 12, scale=0.45)

    if not pig_detected:
        _draw_pig_warning(vis)
    elif show_leaderboard and distances:
        if scoreboard_style == "B":
            _draw_scoreboard_b_vs_card(vis, team_scores)
        elif scoreboard_style == "C":
            _draw_scoreboard_c_lower_third(vis, team_scores, distances)
        elif scoreboard_style == "D":
            _draw_scoreboard_d_bar_chart(vis, distances)
        else:  # default "A"
            _draw_leaderboard(vis, distances, len(ball_tracks), team_scores)

    return vis


def _draw_pig_warning(img):
    """
    วาดป้ายเตือนชัดเจนเมื่อไม่พบลูกหมูในเฟรมนี้ (pig_detected=False)
    เคสนี้เกิดได้บ่อยในเกมจริง: หมูถูกตีกระเด็นออกนอกเขตสนาม/ออกนอกเฟรมกล้อง ถูกบังมิด
    หรือยังไม่มีการโยนหมูในเทิร์นนั้น — ถ้าไม่เตือน ผู้ดูจะงงว่าทำไมไม่มีเส้น/ระยะ/แต้มขึ้นเลย
    """
    h, w = img.shape[:2]
    text = "PIG NOT DETECTED"
    sub_text = "out of court / out of frame / occluded"

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thickness = 0.6, 2
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    panel_w = max(tw, 260) + 24
    panel_h = 56

    x0 = (w - panel_w) // 2
    y0 = 14

    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (20, 20, 80), -1)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, dst=img)
    cv2.rectangle(img, (x0, y0), (x0 + panel_w, y0 + panel_h), (80, 80, 220), 2)

    cv2.putText(img, text, (x0 + 12, y0 + 26), font, scale, (120, 120, 255), thickness, cv2.LINE_AA)
    cv2.putText(img, sub_text, (x0 + 12, y0 + 46), font, 0.38, (200, 200, 200), 1, cv2.LINE_AA)


def _draw_leaderboard(img, distances: List[BallDistance], total_balls: int,
                       team_scores: Optional[List[TeamScore]] = None):
    """
    วาดตารางสรุปอันดับ+ระยะห่างทั้งหมด มุมซ้ายบนของภาพ
    ใช้แทนการแปะป้ายระยะยาวๆบนทุกเส้น เพื่อกันป้ายซ้อนทับกันเมื่อมีลูกจำนวนมาก (สูงสุด 12 ลูก)
    ถ้ามี team_scores จะแสดงสรุปแต้มทีม (เช่น "RED leads +3") ไว้บนสุดของตารางด้วย
    """
    sorted_dist = sorted(distances, key=lambda d: d.rank)

    pad_x, pad_y = 10, 8
    line_h = 22
    # หมายเหตุ: cv2.putText ไม่รองรับฟอนต์ไทย (จะแสดงเป็น ?) จึงใช้ภาษาอังกฤษในการวาดจริง
    title = "Distance to PIG (closest -> farthest)"

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.45
    thickness = 1

    score_line = None
    if team_scores:
        leading = next((s for s in team_scores if s.points > 0), None)
        if leading is not None:
            score_line = f"{leading.team.upper()} leads +{leading.points}"

    n_rows = len(sorted_dist)
    extra_rows = 1 if score_line else 0
    panel_w = 190
    panel_h = pad_y * 2 + line_h * (n_rows + 1 + extra_rows)

    overlay = img.copy()
    cv2.rectangle(overlay, (8, 8), (8 + panel_w, 8 + panel_h), COLOR_PANEL_BG, -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, dst=img)

    cv2.putText(img, title, (8 + pad_x, 8 + pad_y + 14), font, 0.4, (230, 230, 230), 1, cv2.LINE_AA)

    row_offset = 1
    if score_line:
        leading_color = TEAM_COLORS.get(leading.team, (230, 230, 230))
        y = 8 + pad_y + 14 + line_h * row_offset
        cv2.putText(img, score_line, (8 + pad_x, y), font, scale, leading_color, thickness, cv2.LINE_AA)
        row_offset += 1

    for i, d in enumerate(sorted_dist):
        y = 8 + pad_y + 14 + line_h * (i + row_offset)
        color = TEAM_COLORS.get(d.team, COLOR_UNASSIGNED)
        team_tag = d.team.upper()[0] if d.team else "-"
        text = f"#{d.rank}  [{team_tag}]  {d.distance_m:.2f} m"
        cv2.putText(img, text, (8 + pad_x, y), font, scale, color, thickness, cv2.LINE_AA)

    # ถ้าตรวจจับลูกได้น้อยกว่าที่คาด (เช่น 12 ลูกแต่เจอ confirmed แค่ 8) แจ้งเตือนไว้ในตาราง
    if total_balls < len(sorted_dist):
        pass  # total_balls ควร >= len(sorted_dist) เสมอ เผื่อไว้สำหรับ debug ในอนาคต


def _draw_label(img, anchor_xy, text, color_bgr, offset_y=0, scale=0.5):
    """วาดตัวอักษรพร้อมพื้นหลังโปร่งเข้มเล็กน้อย เพื่อให้อ่านง่ายบนพื้นหลังหลายสี"""
    x, y = anchor_xy[0], anchor_xy[1] + offset_y
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)

    pad = 2
    top_left = (x - tw // 2 - pad, y - th - pad)
    bottom_right = (x + tw // 2 + pad, y + pad)

    overlay = img.copy()
    cv2.rectangle(overlay, top_left, bottom_right, COLOR_TEXT_BG, -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, dst=img)

    cv2.putText(img, text, (x - tw // 2, y), font, scale, color_bgr, thickness, cv2.LINE_AA)


def _draw_scoreboard_b_vs_card(img, team_scores: Optional[List[TeamScore]]):
    """Variant B: VS card กลางบนจอ สไตล์ broadcast กีฬา"""
    if not team_scores:
        return
    red = next((s for s in team_scores if s.team == "red"), None)
    blue = next((s for s in team_scores if s.team == "blue"), None)
    if not red or not blue:
        return

    w = img.shape[1]
    card_w, card_h = 280, 56
    x0 = (w - card_w) // 2
    y0 = 14

    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + card_w, y0 + card_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, dst=img)

    cv2.rectangle(img, (x0, y0), (x0 + 10, y0 + card_h), COLOR_RED_TEAM, -1)
    cv2.rectangle(img, (x0 + card_w - 10, y0), (x0 + card_w, y0 + card_h), COLOR_BLUE_TEAM, -1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, "RED",  (x0 + 20, y0 + 24), font, 0.55, COLOR_RED_TEAM,  2, cv2.LINE_AA)
    cv2.putText(img, "BLUE", (x0 + card_w - 85, y0 + 24), font, 0.55, COLOR_BLUE_TEAM, 2, cv2.LINE_AA)

    cv2.putText(img, str(red.points),  (x0 + 105, y0 + 44), font, 0.9, COLOR_RED_TEAM,  2, cv2.LINE_AA)
    cv2.putText(img, "-",               (x0 + card_w // 2 - 6, y0 + 42), font, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, str(blue.points), (x0 + 155, y0 + 44), font, 0.9, COLOR_BLUE_TEAM, 2, cv2.LINE_AA)

    closest_text = f"closest: {min(red.closest_distance_m, blue.closest_distance_m):.2f}m"
    cv2.putText(img, closest_text, (x0 + 20, y0 + card_h + 16), font, 0.35, (210, 210, 210), 1, cv2.LINE_AA)


def _draw_scoreboard_c_lower_third(img, team_scores: Optional[List[TeamScore]],
                                    distances: List[BallDistance]):
    """Variant C: แถบ lower-third ด้านล่างจอ สไตล์รายการโทรทัศน์"""
    if not team_scores:
        return
    red = next((s for s in team_scores if s.team == "red"), None)
    blue = next((s for s in team_scores if s.team == "blue"), None)
    if not red or not blue:
        return

    h, w = img.shape[:2]
    bar_h = 64
    y0 = h - bar_h

    overlay = img.copy()
    cv2.rectangle(overlay, (0, y0), (w, h), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.8, img, 0.2, 0, dst=img)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.rectangle(img, (0, y0), (220, h), COLOR_RED_TEAM, -1)
    cv2.putText(img, "RED",         (16, y0 + 26), font, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, f"{red.points} pts", (16, y0 + 50), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.rectangle(img, (w - 220, y0), (w, h), COLOR_BLUE_TEAM, -1)
    cv2.putText(img, "BLUE",         (w - 205, y0 + 26), font, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, f"{blue.points} pts", (w - 205, y0 + 50), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    sorted_d = sorted(distances, key=lambda d: d.rank)[:6]
    mid_text = "   ".join(
        f"#{d.rank}{(d.team[0].upper() if d.team else '-')}" for d in sorted_d
    )
    (tw, _), _ = cv2.getTextSize(mid_text, font, 0.5, 1)
    cv2.putText(img, mid_text, (w // 2 - tw // 2, y0 + 38), font, 0.5, (230, 230, 230), 1, cv2.LINE_AA)


def _draw_scoreboard_d_bar_chart(img, distances: List[BallDistance]):
    """Variant D: Bar chart มุมขวาบน ความยาวแท่งแสดงระยะห่าง"""
    sorted_d = sorted(distances, key=lambda d: d.rank)
    if not sorted_d:
        return
    max_dist = max(d.distance_m for d in sorted_d) or 1.0

    panel_w, pad = 210, 10
    row_h = 20
    panel_h = pad * 2 + row_h * len(sorted_d) + 24
    h, w = img.shape[:2]
    x0 = w - panel_w - 10
    y0 = 10

    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), COLOR_PANEL_BG, -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, dst=img)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, "Distance (m)", (x0 + pad, y0 + 16), font, 0.4, (230, 230, 230), 1, cv2.LINE_AA)

    bar_max_w = 90
    for i, d in enumerate(sorted_d):
        y = y0 + 24 + i * row_h
        color = TEAM_COLORS.get(d.team, COLOR_UNASSIGNED)
        cv2.putText(img, f"#{d.rank}", (x0 + pad, y + 14), font, 0.4, color, 1, cv2.LINE_AA)
        bar_x0 = x0 + pad + 28
        bar_len = int(bar_max_w * d.distance_m / max_dist)
        cv2.rectangle(img, (bar_x0, y + 4), (bar_x0 + bar_len, y + 16), color, -1)
        cv2.putText(img, f"{d.distance_m:.2f}", (bar_x0 + bar_max_w + 6, y + 14),
                    font, 0.35, (220, 220, 220), 1, cv2.LINE_AA)


if __name__ == "__main__":
    # ทดสอบ overlay กับสถานการณ์ลูกจำนวนมาก (จำลอง 12 ลูก: ทีมแดง 6 + ทีมน้ำเงิน 6 + หมู 1)
    # เพื่อยืนยันว่าสีทีม/เลขอันดับ/เส้น/leaderboard/แต้มทีม ไม่ทับกันเละแม้ลูกกระจุกตัวหนาแน่น
    import numpy as np
    from tracking import Track
    from distance import BallDistance, compute_team_score

    rng = np.random.default_rng(42)
    frame = np.full((720, 1280, 3), (110, 140, 90), dtype=np.uint8)

    pig_track = Track(track_id=0, label="pig", x=640, y=400, radius=8, confirmed=True)

    ball_tracks = []
    for i in range(12):
        angle = rng.uniform(0, 2 * np.pi)
        dist_px = rng.uniform(30, 220)  # บางลูกอยู่ใกล้หมูมาก จำลองสถานการณ์ลูกกระจุกตัว
        x = 640 + dist_px * np.cos(angle)
        y = 400 + dist_px * np.sin(angle)
        # จำลองการกำหนดทีมตอนเริ่มเกม: ลูกเลขคู่เป็นทีมแดง ลูกเลขคี่เป็นทีมน้ำเงิน
        team = "red" if i % 2 == 0 else "blue"
        ball_tracks.append(Track(track_id=i + 1, label="ball", x=x, y=y, radius=18,
                                  confirmed=True, team=team))

    tracks = [pig_track] + ball_tracks

    # คำนวณระยะแบบง่าย (พิกเซล / 50 px ต่อเมตร) สำหรับทดสอบภาพอย่างเดียว ไม่ใช้ calibration จริง
    px_per_m = 50.0
    dists = []
    for t in ball_tracks:
        d_px = np.hypot(t.x - pig_track.x, t.y - pig_track.y)
        dists.append(BallDistance(track_id=t.track_id, distance_m=d_px / px_per_m, team=t.team))
    dists.sort(key=lambda d: d.distance_m)
    for rank, d in enumerate(dists, start=1):
        d.rank = rank

    team_scores = compute_team_score(dists)
    print("แต้มทีม:")
    for s in team_scores:
        print(f"  {s.team}: {s.points} แต้ม (ลูกใกล้สุด {s.closest_distance_m:.2f} m)")

    vis = draw_overlay(frame, tracks, dists, pig_detected=True, team_scores=team_scores)
    cv2.imwrite("/home/claude/petanque_overlay/assets/overlay_12balls_teams_test.png", vis)
    print(f"ทดสอบกับ {len(ball_tracks)} ลูก (2 ทีม) + หมู 1 ลูก -> "
          f"บันทึกที่ assets/overlay_12balls_teams_test.png")

    # ทดสอบเคสสำคัญ: หมูออกนอกสนาม/นอกเฟรม (ไม่มี pig track เลย) ต้องเห็นป้ายเตือนชัดเจน
    vis_no_pig = draw_overlay(frame, ball_tracks, [], pig_detected=False, team_scores=None)
    cv2.imwrite("/home/claude/petanque_overlay/assets/overlay_no_pig_test.png", vis_no_pig)
    print("ทดสอบเคสไม่พบหมู -> บันทึกที่ assets/overlay_no_pig_test.png")
