"""Draw road-user tracks with compact non-overlapping labels and speed-alert styling."""
import cv2

# OpenCV uses BGR.
COLORS = {
    "motor": (232, 209, 55),
    "car": (228, 142, 64),
    "bicycle": (112, 211, 120),
    "bus": (214, 128, 219),
    "truck": (85, 177, 253),
}
ALERT_COLOR = (68, 68, 239)  # Red in BGR for overspeed warning


def draw_track(frame, row, speed, occupied, speed_limit=None):
    h, w = frame.shape[:2]
    x, y, right, bottom = (int(float(row[k])) for k in ("x1", "y1", "x2", "y2"))
    cls = row["class"]
    overspeed = speed is not None and speed_limit is not None and float(speed) >= float(speed_limit)
    color = ALERT_COLOR if overspeed else COLORS.get(cls, (200, 200, 200))
    thickness = 2 if overspeed else 1
    cv2.rectangle(frame, (x, y), (right, bottom), color, thickness, cv2.LINE_AA)

    display = {"motor": "Moto", "bicycle": "Bike"}.get(cls, cls.title())
    label = f"{display} #{row['track_id']}"
    if speed is not None:
        label += f"  {float(speed):.0f} km/h"
        if overspeed:
            label += " !"

    scale = 0.44 if w < 1200 else 0.52
    (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    width, height = tw + 12, th + baseline + 5
    candidates = []
    for left, top in [
        (x, y - height),
        (x, bottom),
        (right - width, y - height),
        (right - width, bottom),
        (x, y),
    ]:
        l = max(0, min(left, w - width))
        t = max(0, min(top, h - height))
        rect = (l, t, l + width, t + height)
        overlap = sum(
            max(0, min(rect[2], b) - max(l, a)) * max(0, min(rect[3], d) - max(t, c))
            for a, c, b, d in occupied
        )
        candidates.append((overlap, rect))
        if overlap == 0:
            break

    l, t, r, b = min(candidates, key=lambda v: v[0])[1]
    occupied.append((l, t, r, b))
    bg = (32, 24, 118) if overspeed else (38, 30, 23)
    cv2.rectangle(frame, (l, t), (r, b), bg, -1)
    cv2.rectangle(frame, (l, t), (l + 3, b), color, -1)
    cv2.putText(
        frame,
        label,
        (l + 7, t + th + 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (248, 248, 248),
        1,
        cv2.LINE_AA,
    )
