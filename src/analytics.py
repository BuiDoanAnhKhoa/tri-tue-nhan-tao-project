"""Compute rich traffic speed analytics from a speeds.csv file for Web Dashboard & reporting."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
import statistics


CLASS_LABELS_VI = {
    "motor": "Xe máy",
    "car": "Ô tô",
    "bicycle": "Xe đạp",
    "bus": "Xe buýt",
    "truck": "Xe tải",
}


def summarize_speeds(csv_path, speed_limit: float = 40.0) -> dict:
    path = Path(csv_path)
    total_obs = 0
    all_tracks = {}
    speed_obs = []
    per_track = defaultdict(lambda: {"class": "unknown", "speeds": [], "first_s": None, "last_s": None})
    timeline_buckets = defaultdict(list)
    max_ts = 0.0

    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            total_obs += 1
            tid = int(row["track_id"])
            cls = row["class"]
            ts = float(row["timestamp_s"])
            if ts > max_ts:
                max_ts = ts
            all_tracks[tid] = cls

            sp_raw = row.get("speed_kmh", "")
            if sp_raw != "" and sp_raw is not None:
                v = float(sp_raw)
                speed_obs.append(v)
                entry = per_track[tid]
                entry["class"] = cls
                entry["speeds"].append(v)
                if entry["first_s"] is None or ts < entry["first_s"]:
                    entry["first_s"] = ts
                if entry["last_s"] is None or ts > entry["last_s"]:
                    entry["last_s"] = ts
                bucket = int(ts // 5) * 5
                timeline_buckets[bucket].append(v)

    track_list = []
    overspeed_tracks = 0
    class_track_counts = Counter()
    class_speed_map = defaultdict(list)

    for tid, info in per_track.items():
        med_v = statistics.median(info["speeds"])
        max_v = max(info["speeds"])
        mean_v = statistics.mean(info["speeds"])
        is_over = med_v >= speed_limit or max_v >= speed_limit
        if is_over:
            overspeed_tracks += 1
        cls = info["class"]
        class_track_counts[cls] += 1
        class_speed_map[cls].extend(info["speeds"])
        track_list.append({
            "track_id": tid,
            "class": cls,
            "class_vi": CLASS_LABELS_VI.get(cls, cls),
            "observations": len(info["speeds"]),
            "median_kmh": round(med_v, 1),
            "mean_kmh": round(mean_v, 1),
            "max_kmh": round(max_v, 1),
            "first_s": round(info["first_s"] or 0.0, 1),
            "last_s": round(info["last_s"] or 0.0, 1),
            "overspeed": is_over,
        })

    track_list.sort(key=lambda item: item["median_kmh"], reverse=True)

    # Speed histogram bins: 0-10, 10-20, 20-30, 30-40, 40-50, 50+
    bin_defs = [(0, 10, "0–10"), (10, 20, "10–20"), (20, 30, "20–30"),
                (30, 40, "30–40"), (40, 50, "40–50"), (50, 999, "50+")]
    histogram = []
    for lo, hi, lbl in bin_defs:
        cnt = sum(1 for v in speed_obs if lo <= v < hi)
        histogram.append({"label": lbl, "count": cnt, "lo": lo, "hi": hi})

    # Per-class summary (based on tracks in ROI, fallback to all tracks if ROI empty)
    all_class_counts = Counter(all_tracks.values())
    class_breakdown = []
    for cls_key in ("motor", "car", "bicycle", "bus", "truck"):
        sp_vals = class_speed_map.get(cls_key, [])
        class_breakdown.append({
            "class": cls_key,
            "label": CLASS_LABELS_VI[cls_key],
            "tracks_all": all_class_counts.get(cls_key, 0),
            "tracks_roi": class_track_counts.get(cls_key, 0),
            "speed_obs": len(sp_vals),
            "median_kmh": round(statistics.median(sp_vals), 1) if sp_vals else 0.0,
        })

    timeline = [
        {"second": sec, "median_kmh": round(statistics.median(vals), 1), "count": len(vals)}
        for sec, vals in sorted(timeline_buckets.items())
    ]

    total_roi_tracks = len(track_list)
    motor_roi = class_track_counts.get("motor", 0)
    motor_all = all_class_counts.get("motor", 0)
    motor_ratio = (
        round(100.0 * motor_roi / total_roi_tracks, 1)
        if total_roi_tracks > 0
        else (round(100.0 * motor_all / len(all_tracks), 1) if all_tracks else 0.0)
    )

    return {
        "kpis": {
            "total_observations": total_obs,
            "total_tracks_all": len(all_tracks),
            "tracks_with_speed": total_roi_tracks,
            "speed_observations": len(speed_obs),
            "median_kmh": round(statistics.median(speed_obs), 1) if speed_obs else 0.0,
            "mean_kmh": round(statistics.mean(speed_obs), 1) if speed_obs else 0.0,
            "max_kmh": round(max(speed_obs), 1) if speed_obs else 0.0,
            "min_kmh": round(min(speed_obs), 1) if speed_obs else 0.0,
            "overspeed_tracks": overspeed_tracks,
            "speed_limit_kmh": speed_limit,
            "motor_ratio_pct": motor_ratio,
            "duration_s": round(max_ts, 1),
        },
        "histogram": histogram,
        "class_breakdown": class_breakdown,
        "timeline": timeline,
        "tracks": track_list[:200],
    }
