"""Unit tests for Homography geometry, speed estimation, analytics and FastAPI endpoints."""
from collections import deque
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.analytics import summarize_speeds
from src.road_speed import estimate, geometry
from web.server import app


def test_homography_convex_validation():
    cfg = {
        "image_xy": [[100, 100], [400, 100], [500, 400], [50, 400]],
        "road_xy_m": [[0, 0], [10, 0], [10, 20], [0, 20]],
    }
    pts, matrix = geometry(cfg)
    assert pts.shape == (4, 2)
    assert matrix.shape == (3, 3)

    # Bowtie / non-convex polygon must fail
    bad_cfg = {
        "image_xy": [[100, 100], [500, 400], [400, 100], [50, 400]],
        "road_xy_m": [[0, 0], [10, 0], [10, 20], [0, 20]],
    }
    with pytest.raises(ValueError):
        geometry(bad_cfg)


def test_synthetic_constant_speed_36_kmh():
    history = deque()
    # Constant urban motion: 10 m/s along Y -> 36.0 km/h
    speeds = []
    for step in range(8):
        t = step * 0.1
        pos = np.array([0.0, 10.0 * t], dtype=np.float32)
        v = estimate(history, t, pos)
        if v is not None:
            speeds.append(v)
    assert len(speeds) >= 2
    assert speeds[0] == pytest.approx(36.0, rel=1e-4)


def test_speed_estimator_resets_on_gap_over_0_25s():
    history = deque()
    estimate(history, 0.0, np.array([0.0, 0.0]))
    estimate(history, 0.2, np.array([0.0, 4.0]))
    # Gap of 0.4s > 0.25s must reset history and return None
    assert estimate(history, 0.6, np.array([0.0, 20.0])) is None
    assert len(history) == 1


def test_analytics_summary(tmp_path: Path):
    csv_file = tmp_path / "speeds.csv"
    csv_file.write_text(
        "frame_id,timestamp_s,track_id,class,x1,y1,x2,y2,confidence,raw_kmh,speed_kmh\n"
        "0,0.0,1,motor,10,10,40,60,0.9,30.0,30.0\n"
        "1,0.1,1,motor,10,12,40,62,0.9,32.0,31.0\n"
        "2,0.2,2,car,50,10,120,80,0.95,46.0,45.0\n"
    )
    summary = summarize_speeds(csv_file, speed_limit=40.0)
    assert summary["kpis"]["tracks_with_speed"] == 2
    assert summary["kpis"]["overspeed_tracks"] == 1
    assert summary["kpis"]["max_kmh"] == 45.0


def test_fastapi_health_and_model_info():
    client = TestClient(app)
    r1 = client.get("/health/ready")
    assert r1.status_code == 200
    assert r1.json()["model_exists"] is True

    r2 = client.get("/api/model-info")
    assert r2.status_code == 200
    body = r2.json()
    assert body["epochs_completed"] == 128
    assert len(body["per_class"]) == 6
