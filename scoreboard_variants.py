"""
scoreboard_variants.py
ทดลองออกแบบ scoreboard หลายสไตล์ สำหรับให้ผู้ใช้เลือกก่อนนำไปรวมกับ overlay.py จริง
ไม่กระทบไฟล์ระบบหลัก — ไฟล์นี้ใช้ครั้งเดียวเพื่อ render ภาพตัวอย่างเทียบกัน
"""

import cv2
import numpy as np

COLOR_PIG = (50, 215, 245)
COLOR_RED = (60, 60, 235)
COLOR_BLUE = (235, 130, 40)
COLOR_RANK1_RING = (255, 255, 255)
COLOR_LINE = (255, 255, 255)
COLOR_PANEL_BG = (25, 25, 25)
TEAM_COLORS = {"red": COLOR_RED, "blue": COLOR_BLUE}


def draw_base_scene(frame, pig, balls, distances):
    """วาดสนาม + ลูก + เส้น + เลขอันดับ เหมือน overlay.py ปัจจุบัน (ไม่รวม scoreboard)"""
    vis = frame.copy()
    pig_center = (int(pig["x"]), int(pig["y"]))
    cv2.circle(vis, pig_center, 11, COLOR_PIG, 2)

    dist_by_id = {d["id"]: d for d in distances}

    for b in balls:
        center = (int(b["x"]), int(b["y"]))
        cv2.line(vis, center, pig_center, COLOR_LINE, 1, cv2.LINE_AA)

    for b in balls:
        center = (int(b["x"]), int(b["y"]))
        d = dist_by_id.get(b["id"])
        color = TEAM_COLORS.get(b["team"], (180, 180, 180))
        if d and d["rank"] == 1:
            cv2.circle(vis, center, b["r"] + 6, COLOR_RANK1_RING, 2)
        cv2.circle(vis, center, b["r"] + 3, color, 2)
        text = f"#{d['rank']}" if d else "?"
        _label(vis, center, text, color, offset_y=-b["r"] - 12, scale=0.45)

    return vis


def _label(img, anchor, text, color, offset_y=0, scale=0.5, thickness=1):
    x, y = anchor[0], anchor[1] + offset_y
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    pad = 2
    overlay = img.copy()
    cv2.rectangle(overlay, (x - tw // 2 - pad, y - th - pad), (x + tw // 2 + pad, y + pad), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, dst=img)
    cv2.putText(img, text, (x - tw // 2, y), font, scale, color, thickness, cv2.LINE_AA)


# ============================================================
# Variant A: ตารางรายลูกแบบเดิม (baseline ปัจจุบัน) — สำหรับเทียบ
# ============================================================
def variant_a_full_table(img, distances, team_scores):
    sorted_d = sorted(distances, key=lambda d: d["rank"])
    pad_x, pad_y, line_h = 10, 8, 22
    score_line = None
    leading = next((s for s in team_scores if s["points"] > 0), None)
    if leading:
        score_line = f"{leading['team'].upper()} leads +{leading['points']}"

    n_rows = len(sorted_d)
    extra = 1 if score_line else 0
    panel_w, panel_h = 190, pad_y * 2 + line_h * (n_rows + 1 + extra)

    overlay = img.copy()
    cv2.rectangle(overlay, (8, 8), (8 + panel_w, 8 + panel_h), COLOR_PANEL_BG, -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, dst=img)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, "Distance to PIG (closest -> farthest)", (8 + pad_x, 8 + pad_y + 14),
                font, 0.4, (230, 230, 230), 1, cv2.LINE_AA)

    row = 1
    if score_line:
        color = TEAM_COLORS.get(leading["team"], (230, 230, 230))
        cv2.putText(img, score_line, (8 + pad_x, 8 + pad_y + 14 + line_h * row),
                    font, 0.45, color, 1, cv2.LINE_AA)
        row += 1

    for i, d in enumerate(sorted_d):
        y = 8 + pad_y + 14 + line_h * (i + row)
        color = TEAM_COLORS.get(d["team"], (180, 180, 180))
        tag = d["team"].upper()[0] if d["team"] else "-"
        text = f"#{d['rank']}  [{tag}]  {d['distance_m']:.2f} m"
        cv2.putText(img, text, (8 + pad_x, y), font, 0.45, color, 1, cv2.LINE_AA)

    return img


# ============================================================
# Variant B: Scoreboard กีฬาแบบ "VS card" บนสุดกลางจอ
# คล้ายกราฟิกถ่ายทอดสดกีฬา (สกอร์บอร์ดเล็กๆ ติดด้านบน ไม่ใช่ตารางยาว)
# ============================================================
def variant_b_vs_card(img, team_scores):
    red = next((s for s in team_scores if s["team"] == "red"), None)
    blue = next((s for s in team_scores if s["team"] == "blue"), None)
    if not red or not blue:
        return img

    w = img.shape[1]
    card_w, card_h = 280, 56
    x0 = (w - card_w) // 2
    y0 = 14

    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + card_w, y0 + card_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, dst=img)

    # แถบสีทีมซ้าย-ขวา
    cv2.rectangle(img, (x0, y0), (x0 + 10, y0 + card_h), COLOR_RED, -1)
    cv2.rectangle(img, (x0 + card_w - 10, y0), (x0 + card_w, y0 + card_h), COLOR_BLUE, -1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, "RED", (x0 + 20, y0 + 24), font, 0.55, COLOR_RED, 2, cv2.LINE_AA)
    cv2.putText(img, "BLUE", (x0 + card_w - 85, y0 + 24), font, 0.55, COLOR_BLUE, 2, cv2.LINE_AA)

    cv2.putText(img, str(red["points"]), (x0 + 105, y0 + 44), font, 0.9, COLOR_RED, 2, cv2.LINE_AA)
    cv2.putText(img, "-", (x0 + card_w // 2 - 6, y0 + 42), font, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, str(blue["points"]), (x0 + 155, y0 + 44), font, 0.9, COLOR_BLUE, 2, cv2.LINE_AA)

    closest_text = f"closest: {min(red['closest_distance_m'], blue['closest_distance_m']):.2f}m"
    cv2.putText(img, closest_text, (x0 + 20, y0 + card_h + 16), font, 0.35, (210, 210, 210), 1, cv2.LINE_AA)

    return img


# ============================================================
# Variant C: แถบบาร์แนวนอนด้านล่างจอ (broadcast lower-third style)
# ============================================================
def variant_c_lower_third(img, team_scores, distances):
    red = next((s for s in team_scores if s["team"] == "red"), None)
    blue = next((s for s in team_scores if s["team"] == "blue"), None)
    if not red or not blue:
        return img

    h, w = img.shape[:2]
    bar_h = 64
    y0 = h - bar_h

    overlay = img.copy()
    cv2.rectangle(overlay, (0, y0), (w, h), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.8, img, 0.2, 0, dst=img)

    font = cv2.FONT_HERSHEY_SIMPLEX

    # บล็อกซ้าย: RED
    cv2.rectangle(img, (0, y0), (220, h), COLOR_RED, -1)
    cv2.putText(img, "RED", (16, y0 + 26), font, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, f"{red['points']} pts", (16, y0 + 50), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # บล็อกขวา: BLUE
    cv2.rectangle(img, (w - 220, y0), (w, h), COLOR_BLUE, -1)
    cv2.putText(img, "BLUE", (w - 205, y0 + 26), font, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, f"{blue['points']} pts", (w - 205, y0 + 50), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # กลาง: รายชื่อลูกเรียงสั้นๆ ตามอันดับ (เฉพาะ 4 อันดับแรก กันรกเกินไป)
    sorted_d = sorted(distances, key=lambda d: d["rank"])[:6]
    mid_text = "   ".join(
        f"#{d['rank']}{d['team'][0].upper()}" for d in sorted_d
    )
    (tw, _), _ = cv2.getTextSize(mid_text, font, 0.5, 1)
    cv2.putText(img, mid_text, (w // 2 - tw // 2, y0 + 38), font, 0.5, (230, 230, 230), 1, cv2.LINE_AA)

    return img


# ============================================================
# Variant D: แถบแนวตั้ง "compact bar chart" มุมขวาบน — ใช้ความยาวแท่งแสดงระยะ
# ============================================================
def variant_d_bar_chart(img, distances):
    sorted_d = sorted(distances, key=lambda d: d["rank"])
    max_dist = max(d["distance_m"] for d in sorted_d) or 1.0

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
        color = TEAM_COLORS.get(d["team"], (180, 180, 180))
        label = f"#{d['rank']}"
        cv2.putText(img, label, (x0 + pad, y + 14), font, 0.4, color, 1, cv2.LINE_AA)

        bar_x0 = x0 + pad + 28
        bar_len = int(bar_max_w * d["distance_m"] / max_dist)
        cv2.rectangle(img, (bar_x0, y + 4), (bar_x0 + bar_len, y + 16), color, -1)

        cv2.putText(img, f"{d['distance_m']:.2f}", (bar_x0 + bar_max_w + 6, y + 14),
                    font, 0.35, (220, 220, 220), 1, cv2.LINE_AA)

    return img


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    frame = np.full((720, 1280, 3), (110, 140, 90), dtype=np.uint8)

    pig = {"x": 640, "y": 400}
    balls = []
    for i in range(12):
        angle = rng.uniform(0, 2 * np.pi)
        dist_px = rng.uniform(30, 220)
        x = 640 + dist_px * np.cos(angle)
        y = 400 + dist_px * np.sin(angle)
        team = "red" if i % 2 == 0 else "blue"
        balls.append({"id": i + 1, "x": x, "y": y, "r": 18, "team": team})

    px_per_m = 50.0
    distances = []
    for b in balls:
        d_px = np.hypot(b["x"] - pig["x"], b["y"] - pig["y"])
        distances.append({"id": b["id"], "distance_m": d_px / px_per_m, "team": b["team"]})
    distances.sort(key=lambda d: d["distance_m"])
    for rank, d in enumerate(distances, start=1):
        d["rank"] = rank

    # คำนวณแต้มทีมแบบง่าย (เหมือน compute_team_score)
    winning_team = distances[0]["team"]
    points = 0
    for d in distances:
        if d["team"] == winning_team:
            points += 1
        else:
            break
    closest_by_team = {}
    for d in distances:
        if d["team"] not in closest_by_team:
            closest_by_team[d["team"]] = d["distance_m"]
    team_scores = [
        {"team": "red", "points": points if winning_team == "red" else 0,
         "closest_distance_m": closest_by_team.get("red", 99)},
        {"team": "blue", "points": points if winning_team == "blue" else 0,
         "closest_distance_m": closest_by_team.get("blue", 99)},
    ]

    base = draw_base_scene(frame, pig, balls, distances)

    out_a = variant_a_full_table(base.copy(), distances, team_scores)
    cv2.imwrite("/home/claude/petanque_overlay/assets/scoreboard_A_full_table.png", out_a)

    out_b = variant_b_vs_card(base.copy(), team_scores)
    cv2.imwrite("/home/claude/petanque_overlay/assets/scoreboard_B_vs_card.png", out_b)

    out_c = variant_c_lower_third(base.copy(), team_scores, distances)
    cv2.imwrite("/home/claude/petanque_overlay/assets/scoreboard_C_lower_third.png", out_c)

    out_d = variant_d_bar_chart(base.copy(), distances)
    cv2.imwrite("/home/claude/petanque_overlay/assets/scoreboard_D_bar_chart.png", out_d)

    print("บันทึกตัวอย่างทั้ง 4 สไตล์ใน assets/scoreboard_*.png")
