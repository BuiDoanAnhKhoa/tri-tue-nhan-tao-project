"""FastAPI backend for SpeedVision — Interactive Vehicle Speed Estimation Web App."""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.analytics import summarize_speeds
from src.detector_tracker import export as export_tracks
from src.road_speed import geometry, run as run_speed

REPO_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_PATH = REPO_ROOT / "runs/traffic/weights/best.pt"
REPORT_DIR = REPO_ROOT / "report_visdrone"
DEFAULT_ROI_PATH = REPO_ROOT / "configs/default_bridge_roi.json"
STATIC_DIR = Path(__file__).resolve().parent / "static"
JOBS_DIR = REPO_ROOT / "web_jobs"
CACHE_DIR = JOBS_DIR / "_cache"
UPLOADS_DIR = JOBS_DIR / "uploads"

for _d in (JOBS_DIR, CACHE_DIR, UPLOADS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _find_ffmpeg() -> str:
    env_ff = os.environ.get("FFMPEG_BIN")
    if env_ff and Path(env_ff).exists():
        return env_ff
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


FFMPEG_BIN = _find_ffmpeg()


def _detect_device() -> str:
    try:
        import torch
        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _find_kit_roots() -> tuple[Path | None, Path | None]:
    """Locate optional local dataset/output roots when running in the project workspace."""
    custom = os.environ.get("DEMO_WIDE_DIR")
    if custom and Path(custom).exists():
        return Path(custom), Path(os.environ.get("DEMO_RAW_DIR", Path(custom).parents[2]))

    parent = REPO_ROOT.parent
    for base in (parent / "03_du_lieu_thuc_nghiem", parent):
        wide_dir = base / "Vehicle_Speed_Estimation_Final_Report_Kit/outputs/wide"
        if wide_dir.exists():
            return wide_dir, base
    return None, None


def _discover_clips() -> dict[str, dict[str, Any]]:
    wide_dir, raw_root = _find_kit_roots()
    clips: dict[str, dict[str, Any]] = {}
    if not wide_dir:
        return clips

    group_labels = {
        "video-cau-nguyen-tri-phuong": "Cầu Nguyễn Tri Phương",
        "TTNT": "Tuyến phố đô thị (góc cao)",
    }

    for roi_file in sorted(wide_dir.glob("*/*/roi.json")):
        group_dir = roi_file.parent.parent.name
        clip_name = roi_file.parent.name
        clip_id = f"{group_dir}__{clip_name}"
        cfg = json.loads(roi_file.read_text())
        speeds_csv = roi_file.parent / "speeds.csv"
        pre_video = roi_file.parent / "video.mp4"

        raw_video = None
        if raw_root:
            raw_group = raw_root / group_dir
            if raw_group.exists():
                matches = list(raw_group.glob(f"{clip_name}.*"))
                if matches:
                    raw_video = matches[0]

        road = cfg.get("road_xy_m", [[0, 0], [18, 0], [18, 30], [0, 30]])
        width_m = float(road[1][0])
        length_m = float(road[2][1])

        clips[clip_id] = {
            "id": clip_id,
            "group": group_dir,
            "group_label": group_labels.get(group_dir, group_dir),
            "name": clip_name,
            "label": f"{group_labels.get(group_dir, group_dir)} — {clip_name}",
            "frame_size": cfg["frame_size"],
            "image_xy": cfg["image_xy"],
            "width_m": width_m,
            "length_m": length_m,
            "roi_path": str(roi_file),
            "speeds_csv": str(speeds_csv) if speeds_csv.exists() else None,
            "pre_video": str(pre_video) if pre_video.exists() else None,
            "raw_video": str(raw_video) if raw_video else None,
            "has_fast_mode": bool(speeds_csv.exists() and raw_video is not None),
            "has_precomputed": bool(pre_video.exists() and speeds_csv.exists()),
        }
    return clips


def _get_clip_scaled_source(clip: dict[str, Any]) -> Path:
    """Create (and cache) the 960x540 10 FPS clean source MP4 aligned with wide speeds.csv."""
    clip_id = clip["id"]
    cached = CACHE_DIR / f"{clip_id}_clean960.mp4"
    if cached.exists() and cached.stat().st_size > 1024:
        return cached
    raw = clip.get("raw_video")
    if not raw or not Path(raw).exists():
        raise FileNotFoundError("Không tìm thấy video gốc cho clip này.")
    w, h = clip["frame_size"]
    subprocess.run(
        [
            FFMPEG_BIN, "-loglevel", "error", "-y",
            "-i", str(raw),
            "-vf", f"fps=10,scale={w}:{h}",
            "-an", "-c:v", "libx264", "-preset", "veryfast",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(cached),
        ],
        check=True,
    )
    return cached


def _extract_first_frame_jpeg(video_path: Path, out_jpg: Path, target_size: tuple[int, int] | None = None) -> tuple[int, int]:
    cap = cv2.VideoCapture(str(video_path))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise ValueError("Không đọc được khung hình đầu tiên từ video.")
    if target_size is not None:
        frame = cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)
    h, w = frame.shape[:2]
    cv2.imwrite(str(out_jpg), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return w, h


def _encode_h264(src_mp4: Path, dst_mp4: Path):
    subprocess.run(
        [
            FFMPEG_BIN, "-loglevel", "error", "-y",
            "-i", str(src_mp4),
            "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(dst_mp4),
        ],
        check=True,
    )


# In-memory job registry
JOBS: dict[str, dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()


class AnalyzeRequest(BaseModel):
    source_type: Literal["clip", "upload"]
    source_id: str
    mode: Literal["fast_roi", "full_ai"] = "fast_roi"
    image_xy: list[list[float]] = Field(..., min_length=4, max_length=4)
    width_m: float = Field(default=18.0, gt=0.1, le=200.0)
    length_m: float = Field(default=30.0, gt=0.5, le=500.0)
    speed_limit_kmh: float = Field(default=50.0, gt=5.0, le=200.0)
    conf: float = Field(default=0.15, ge=0.05, le=0.95)
    target_fps: int = Field(default=10, ge=0, le=60)


app = FastAPI(
    title="SpeedVision — Ước lượng vận tốc phương tiện giao thông",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/assets/report/{filename}")
def serve_report_asset(filename: str):
    safe = Path(filename).name
    target = REPORT_DIR / safe
    if not target.exists() or target.suffix.lower() not in (".png", ".jpg", ".jpeg"):
        raise HTTPException(status_code=404, detail="Không tìm thấy hình ảnh báo cáo.")
    return FileResponse(target)


@app.get("/health/ready")
def health_ready():
    clips = _discover_clips()
    return {
        "status": "ready" if WEIGHTS_PATH.exists() else "degraded",
        "model_weights": str(WEIGHTS_PATH.name),
        "model_exists": WEIGHTS_PATH.exists(),
        "model_size_mb": round(WEIGHTS_PATH.stat().st_size / (1024 * 1024), 2) if WEIGHTS_PATH.exists() else 0.0,
        "device": "cuda" if _detect_device() == "0" else "cpu",
        "ffmpeg": FFMPEG_BIN,
        "preset_clips_count": len(clips),
    }


@app.get("/api/model-info")
def get_model_info():
    per_class = []
    val_csv = REPORT_DIR / "best_validation.csv"
    if val_csv.exists():
        with val_csv.open(newline="") as f:
            for r in csv.DictReader(f):
                per_class.append({
                    "class": r["class"],
                    "instances": int(r["instances"]),
                    "precision": round(float(r["precision"]) * 100, 1),
                    "recall": round(float(r["recall"]) * 100, 1),
                    "ap50": round(float(r["AP50"]) * 100, 1),
                    "ap50_95": round(float(r["AP50_95"]) * 100, 1),
                })

    benchmark = []
    bm_path = REPORT_DIR / "benchmark.json"
    if bm_path.exists():
        benchmark = json.loads(bm_path.read_text())

    return {
        "model": "YOLO11n (fine-tuned VisDrone2019-DET)",
        "weights_mb": round(WEIGHTS_PATH.stat().st_size / (1024 * 1024), 2) if WEIGHTS_PATH.exists() else 5.21,
        "epochs_completed": 128,
        "train_images": 6471,
        "val_images": 548,
        "val_boxes": 21238,
        "imgsz": 640,
        "batch": 4,
        "gpu_trained": "NVIDIA GTX 1650 SUPER (4 GB)",
        "per_class": per_class,
        "benchmark": benchmark,
        "wide_experiment": {
            "total_clips": 13,
            "groups": [
                {"name": "Bộ đường phố (TTNT)", "clips": 9, "ids_with_speed": 924, "speed_observations": 27367},
                {"name": "Cầu Nguyễn Tri Phương", "clips": 4, "ids_with_speed": 1519, "speed_observations": 41976},
            ],
        },
        "figures": [
            {"id": "losses", "title": "Hàm mất mát Train & Validation (128 epoch)", "url": "/assets/report/training_validation_losses.png"},
            {"id": "metrics", "title": "Diễn biến Precision, Recall, mAP theo epoch", "url": "/assets/report/validation_metrics_by_epoch.png"},
            {"id": "pr", "title": "Đường cong Precision–Recall (mAP50 = 41,2%)", "url": "/assets/report/BoxPR_curve.png"},
            {"id": "cm", "title": "Ma trận nhầm lẫn chuẩn hóa (5 lớp phương tiện)", "url": "/assets/report/confusion_matrix_normalized.png"},
        ],
    }


@app.get("/api/clips")
def list_clips():
    clips = _discover_clips()
    items = []
    for cid, c in clips.items():
        items.append({
            "id": cid,
            "group": c["group"],
            "group_label": c["group_label"],
            "name": c["name"],
            "label": c["label"],
            "frame_size": c["frame_size"],
            "image_xy": c["image_xy"],
            "width_m": c["width_m"],
            "length_m": c["length_m"],
            "has_fast_mode": c["has_fast_mode"],
            "has_precomputed": c["has_precomputed"],
            "preview_url": f"/api/clips/{cid}/frame",
        })
    return {"clips": items}


@app.get("/api/clips/{clip_id}/frame")
def clip_preview_frame(clip_id: str):
    clips = _discover_clips()
    clip = clips.get(clip_id)
    if not clip:
        raise HTTPException(status_code=404, detail="Không tìm thấy clip.")
    jpg = CACHE_DIR / f"{clip_id}_frame.jpg"
    if not jpg.exists():
        w, h = clip["frame_size"]
        src = Path(clip["raw_video"]) if clip.get("raw_video") else Path(clip["pre_video"])
        _extract_first_frame_jpeg(src, jpg, target_size=(w, h))
    return FileResponse(jpg, media_type="image/jpeg")


@app.get("/api/clips/{clip_id}/precomputed")
def clip_precomputed(clip_id: str, speed_limit: float = 50.0):
    clips = _discover_clips()
    clip = clips.get(clip_id)
    if not clip or not clip["has_precomputed"]:
        raise HTTPException(status_code=404, detail="Clip chưa có kết quả dựng sẵn.")
    analytics = summarize_speeds(clip["speeds_csv"], speed_limit=speed_limit)
    return {
        "clip_id": clip_id,
        "label": clip["label"],
        "video_url": f"/api/clips/{clip_id}/precomputed-video",
        "csv_url": f"/api/clips/{clip_id}/precomputed-csv",
        "analytics": analytics,
    }


@app.get("/api/clips/{clip_id}/precomputed-video")
def clip_precomputed_video(clip_id: str):
    clips = _discover_clips()
    clip = clips.get(clip_id)
    if not clip or not clip.get("pre_video"):
        raise HTTPException(status_code=404, detail="Không tìm thấy video kết quả.")
    return FileResponse(clip["pre_video"], media_type="video/mp4")


@app.get("/api/clips/{clip_id}/precomputed-csv")
def clip_precomputed_csv(clip_id: str):
    clips = _discover_clips()
    clip = clips.get(clip_id)
    if not clip or not clip.get("speeds_csv"):
        raise HTTPException(status_code=404, detail="Không tìm thấy tệp CSV.")
    return FileResponse(
        clip["speeds_csv"],
        media_type="text/csv",
        filename=f"{clip['name']}_speeds.csv",
    )


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in (".mp4", ".mov", ".avi", ".mkv"):
        raise HTTPException(status_code=400, detail="Chỉ hỗ trợ định dạng video MP4, MOV, AVI hoặc MKV.")

    upload_id = uuid.uuid4().hex[:12]
    up_dir = UPLOADS_DIR / upload_id
    up_dir.mkdir(parents=True, exist_ok=True)
    raw_path = up_dir / f"raw{suffix}"

    with raw_path.open("wb") as out_f:
        while chunk := await file.read(1024 * 1024):
            out_f.write(chunk)

    cap = cv2.VideoCapture(str(raw_path))
    if not cap.isOpened():
        shutil.rmtree(up_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="Không thể giải mã tệp video vừa tải lên.")
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()

    # Standardize working resolution to max width 960 (preserving aspect ratio, even dimensions)
    if orig_w > 960:
        work_w = 960
        work_h = int(round(orig_h * (960 / orig_w)))
        work_h = work_h if work_h % 2 == 0 else work_h + 1
    else:
        work_w = orig_w if orig_w % 2 == 0 else orig_w - 1
        work_h = orig_h if orig_h % 2 == 0 else orig_h - 1

    preview_jpg = up_dir / "frame.jpg"
    _extract_first_frame_jpeg(raw_path, preview_jpg, target_size=(work_w, work_h))

    # Nice default trapezoid ROI centered on lower road area
    default_roi = [
        [int(work_w * 0.32), int(work_h * 0.42)],
        [int(work_w * 0.68), int(work_h * 0.42)],
        [int(work_w * 0.88), int(work_h * 0.90)],
        [int(work_w * 0.12), int(work_h * 0.90)],
    ]

    meta = {
        "upload_id": upload_id,
        "filename": file.filename,
        "raw_path": str(raw_path),
        "orig_size": [orig_w, orig_h],
        "frame_size": [work_w, work_h],
        "fps": round(fps, 2),
        "duration_s": round(frame_count / fps, 1) if fps > 0 else 0.0,
        "image_xy": default_roi,
        "width_m": 12.0,
        "length_m": 24.0,
    }
    (up_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return {**meta, "preview_url": f"/api/uploads/{upload_id}/frame"}


@app.get("/api/uploads/{upload_id}/frame")
def upload_preview_frame(upload_id: str):
    jpg = UPLOADS_DIR / upload_id / "frame.jpg"
    if not jpg.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy khung hình xem trước.")
    return FileResponse(jpg, media_type="image/jpeg")


def _update_job(job_id: str, **kwargs):
    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id].update(kwargs)


def _run_analysis_worker(job_id: str, req: AnalyzeRequest, frame_size: list[int], clip: dict | None, up_meta: dict | None):
    t0 = time.perf_counter()
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    w, h = frame_size

    try:
        cal_cfg = {
            "frame_size": [w, h],
            "image_xy": [[int(round(x)), int(round(y))] for x, y in req.image_xy],
            "road_xy_m": [[0, 0], [req.width_m, 0], [req.width_m, req.length_m], [0, req.length_m]],
            "scale_status": "calibrated",
        }
        cal_path = job_dir / "roi.json"
        cal_path.write_text(json.dumps(cal_cfg, indent=2))

        if req.source_type == "clip" and clip is not None:
            _update_job(job_id, status="running", stage="Chuẩn bị video nguồn chuẩn 960×540…", progress=12)
            work_video = _get_clip_scaled_source(clip)
            if req.mode == "fast_roi" and clip.get("speeds_csv"):
                tracks_csv = Path(clip["speeds_csv"])
                _update_job(job_id, stage="Tái sử dụng quỹ đạo ByteTrack, đang chiếu Homography & tính vận tốc…", progress=45)
            else:
                tracks_csv = job_dir / "tracks.csv"
                _update_job(job_id, stage="Đang chạy YOLO11n + ByteTrack phát hiện & theo dõi phương tiện…", progress=20)
                export_tracks(
                    str(work_video),
                    str(WEIGHTS_PATH),
                    str(tracks_csv),
                    device=_detect_device(),
                    conf=req.conf,
                    progress_cb=lambda cur, tot: _update_job(
                        job_id,
                        progress=min(72, 20 + int(52 * cur / max(1, tot))),
                        stage=f"Đang chạy YOLO11n + ByteTrack ({cur}/{tot} khung hình)…",
                    ),
                )
        else:
            assert up_meta is not None
            up_dir = UPLOADS_DIR / up_meta["upload_id"]
            fps_tag = req.target_fps if req.target_fps > 0 else 0
            work_video = up_dir / f"work_{w}x{h}_fps{fps_tag}.mp4"
            if not work_video.exists():
                _update_job(job_id, status="running", stage="Chuẩn hóa độ phân giải & tốc độ khung hình video…", progress=10)
                vf_parts = [f"scale={w}:{h}"]
                if req.target_fps > 0:
                    vf_parts.insert(0, f"fps={req.target_fps}")
                subprocess.run(
                    [
                        FFMPEG_BIN, "-loglevel", "error", "-y",
                        "-i", up_meta["raw_path"],
                        "-vf", ",".join(vf_parts),
                        "-an", "-c:v", "libx264", "-preset", "veryfast",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        str(work_video),
                    ],
                    check=True,
                )

            cached_tracks = up_dir / f"tracks_fps{fps_tag}_conf{req.conf:.2f}.csv"
            if req.mode == "fast_roi" and cached_tracks.exists():
                tracks_csv = cached_tracks
                _update_job(job_id, stage="Tái sử dụng kết quả ByteTrack đã lưu, đang tính lại vận tốc theo ROI mới…", progress=50)
            else:
                tracks_csv = cached_tracks
                _update_job(job_id, stage="Đang chạy YOLO11n + ByteTrack phát hiện & theo dõi phương tiện…", progress=18)
                export_tracks(
                    str(work_video),
                    str(WEIGHTS_PATH),
                    str(tracks_csv),
                    device=_detect_device(),
                    conf=req.conf,
                    progress_cb=lambda cur, tot: _update_job(
                        job_id,
                        progress=min(74, 18 + int(56 * cur / max(1, tot))),
                        stage=f"Đang chạy YOLO11n + ByteTrack ({cur}/{tot} khung hình)…",
                    ),
                )

        # Stage 2: Homography + Speed Estimation + Overlay
        _update_job(job_id, stage="Chiếu Homography, lọc trung vị vận tốc & vẽ nhãn…", progress=76)
        run_speed(
            str(work_video),
            str(tracks_csv),
            cal_cfg,
            job_dir,
            speed_limit=req.speed_limit_kmh,
            progress_cb=lambda cur, tot: _update_job(
                job_id,
                progress=min(90, 76 + int(14 * cur / max(1, tot))),
            ),
        )

        # Stage 3: Encode browser-compatible H.264 MP4
        _update_job(job_id, stage="Mã hóa video H.264 tối ưu cho trình duyệt…", progress=92)
        final_mp4 = job_dir / "result.mp4"
        _encode_h264(job_dir / "speed_overlay.mp4", final_mp4)
        (job_dir / "speed_overlay.mp4").unlink(missing_ok=True)

        # Stage 4: Compute dashboard analytics
        analytics = summarize_speeds(job_dir / "speeds.csv", speed_limit=req.speed_limit_kmh)
        elapsed = round(time.perf_counter() - t0, 2)
        _update_job(
            job_id,
            status="completed",
            stage="Hoàn tất phân tích",
            progress=100,
            elapsed_s=elapsed,
            video_url=f"/api/jobs/{job_id}/video",
            csv_url=f"/api/jobs/{job_id}/csv",
            analytics=analytics,
        )
    except Exception as exc:
        _update_job(
            job_id,
            status="error",
            stage="Có lỗi xảy ra trong quá trình phân tích",
            error=str(exc),
            elapsed_s=round(time.perf_counter() - t0, 2),
        )


@app.post("/api/analyze")
def start_analysis(req: AnalyzeRequest):
    clip = None
    up_meta = None

    if req.source_type == "clip":
        clips = _discover_clips()
        clip = clips.get(req.source_id)
        if not clip:
            raise HTTPException(status_code=404, detail="Không tìm thấy clip mẫu đã chọn.")
        frame_size = clip["frame_size"]
    else:
        meta_path = UPLOADS_DIR / req.source_id / "meta.json"
        if not meta_path.exists():
            raise HTTPException(status_code=404, detail="Không tìm thấy video đã tải lên.")
        up_meta = json.loads(meta_path.read_text())
        frame_size = up_meta["frame_size"]

    # Validate ROI convexity & bounds before launching worker
    w, h = frame_size
    try:
        pts, _ = geometry({
            "image_xy": req.image_xy,
            "road_xy_m": [[0, 0], [req.width_m, 0], [req.width_m, req.length_m], [0, req.length_m]],
        })
        if np.any(pts < 0) or np.any(pts[:, 0] > w) or np.any(pts[:, 1] > h):
            raise ValueError("Các đỉnh ROI phải nằm trong phạm vi khung hình.")
    except (ValueError, cv2.error) as exc:
        raise HTTPException(status_code=400, detail=f"Vùng ROI không hợp lệ: {exc}")

    job_id = uuid.uuid4().hex[:12]
    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "stage": "Đang khởi tạo tác vụ…",
            "progress": 2,
            "mode": req.mode,
            "elapsed_s": 0.0,
            "error": None,
        }

    th = threading.Thread(
        target=_run_analysis_worker,
        args=(job_id, req, frame_size, clip, up_meta),
        daemon=True,
    )
    th.start()
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ.")
    return JSONResponse(job)


@app.get("/api/jobs/{job_id}/video")
def get_job_video(job_id: str):
    target = JOBS_DIR / job_id / "result.mp4"
    if not target.exists():
        raise HTTPException(status_code=404, detail="Video kết quả chưa sẵn sàng.")
    return FileResponse(target, media_type="video/mp4")


@app.get("/api/jobs/{job_id}/csv")
def get_job_csv(job_id: str):
    target = JOBS_DIR / job_id / "speeds.csv"
    if not target.exists():
        raise HTTPException(status_code=404, detail="Tệp CSV chưa sẵn sàng.")
    return FileResponse(target, media_type="text/csv", filename=f"speeds_{job_id}.csv")
