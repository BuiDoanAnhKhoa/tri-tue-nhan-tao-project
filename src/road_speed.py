"""Estimate speed from synchronized tracks in a calibrated fixed-camera road region."""
import argparse
import csv
import json
from collections import defaultdict, deque
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np

from .camera_io import read_video
from .overlay import draw_track


def geometry(config):
    points = np.float32(config["image_xy"])
    meters = np.float32(config["road_xy_m"])
    for array in (points, meters):
        if array.shape != (4, 2) or not np.isfinite(array).all() or not cv2.isContourConvex(array):
            raise ValueError("Cần đúng 4 đỉnh tạo thành tứ giác lồi theo thứ tự vòng quanh chu vi.")
    return points, cv2.getPerspectiveTransform(points, meters)


def estimate(history, seconds, position):
    if history and (seconds <= history[-1][0] or seconds - history[-1][0] > 0.25):
        history.clear()
    history.append((seconds, position))
    while len(history) > 1 and seconds - history[1][0] >= 0.5:
        history.popleft()
    elapsed = seconds - history[0][0]
    if elapsed < 0.5:
        return None
    return float(3.6 * np.linalg.norm(position - history[0][1]) / elapsed)


def run(video, tracks, calibration, outdir, speed_limit=None, progress_cb=None):
    config = json.loads(Path(calibration).read_text()) if not isinstance(calibration, dict) else calibration
    roi, matrix = geometry(config)
    histories = defaultdict(deque)
    smoothed = defaultdict(lambda: deque(maxlen=5))
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS) or 10.0
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    capture.release()

    size = tuple(int(v) for v in config["frame_size"])
    writer = cv2.VideoWriter(str(out / "speed_overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise OSError("Cannot create speed overlay video")

    base_fields = ["frame_id", "timestamp_s", "track_id", "class", "x1", "y1", "x2", "y2", "confidence"]
    try:
        with open(tracks, newline="") as src, (out / "speeds.csv").open("w", newline="") as dest:
            reader = csv.DictReader(src)
            result = csv.DictWriter(dest, fieldnames=[*base_fields, "raw_kmh", "speed_kmh"])
            result.writeheader()
            groups = groupby(reader, lambda r: int(r["frame_id"]))
            pending = next(groups, None)

            for index, ts, frame in read_video(video):
                if frame.shape[1::-1] != size:
                    raise ValueError(f"Độ phân giải hiệu chuẩn {size} khác video {frame.shape[1::-1]}")
                if pending and pending[0] < index:
                    raise ValueError("Tracks CSV phải được sắp xếp tăng dần theo frame_id")

                occupied = []
                # Draw semi-transparent ROI zone + clean border
                overlay_layer = frame.copy()
                cv2.fillPoly(overlay_layer, [roi.astype(int)], (0, 165, 255))
                cv2.addWeighted(overlay_layer, 0.10, frame, 0.90, 0, frame)
                cv2.polylines(frame, [roi.astype(int)], True, (0, 175, 255), 2, cv2.LINE_AA)

                if pending and pending[0] == index:
                    for row in pending[1]:
                        if abs(ts - float(row["timestamp_s"])) > 0.05:
                            # Allow minor container timestamp rounding while keeping frame sync
                            ts_use = float(row["timestamp_s"])
                        else:
                            ts_use = ts
                        identity = int(row["track_id"])
                        x1, y1, x2, y2 = (float(row[k]) for k in ("x1", "y1", "x2", "y2"))
                        anchor = ((x1 + x2) / 2.0, y2)
                        raw = speed = None
                        h = histories[identity]
                        if cv2.pointPolygonTest(roi, anchor, False) >= 0:
                            pos = cv2.perspectiveTransform(np.float32([[anchor]]), matrix)[0, 0]
                            raw = estimate(h, ts_use, pos)
                            if raw is not None:
                                smoothed[identity].append(raw)
                                speed = float(np.median(smoothed[identity]))
                        else:
                            h.clear()
                        if raw is None:
                            smoothed[identity].clear()
                        out_row = {k: row[k] for k in base_fields}
                        out_row["raw_kmh"] = f"{raw:.2f}" if raw is not None else ""
                        out_row["speed_kmh"] = f"{speed:.2f}" if speed is not None else ""
                        result.writerow(out_row)
                        draw_track(frame, row, speed, occupied, speed_limit=speed_limit)
                    pending = next(groups, None)

                writer.write(frame)
                if progress_cb and total_frames > 0 and (index % 5 == 0 or index + 1 == total_frames):
                    progress_cb(index + 1, total_frames)
    finally:
        writer.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "tracks", "calibration", "outdir"):
        parser.add_argument(name)
    parser.add_argument("--speed-limit", type=float, default=None)
    args = parser.parse_args()
    run(args.video, args.tracks, args.calibration, args.outdir, speed_limit=args.speed_limit)
