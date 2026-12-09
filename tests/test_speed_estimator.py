"""Unit tests for speed calculation logic."""

from __future__ import annotations

import math

import pytest

from services.calibration import CalibrationManager, PerspectiveCalibration
from services.speed_estimator import SpeedEstimator
from services.tracking import TrackedVehicle, TrackingResult


def _vehicle(track_id: int, cx: float, cy: float, name: str = "Car") -> TrackedVehicle:
    half = 20.0
    return TrackedVehicle(
        track_id=track_id,
        xyxy=(cx - half, cy - half, cx + half, cy + half),
        confidence=0.9,
        class_id=2,
        class_name=name,
        centroid=(cx, cy),
    )


def test_speed_formula_basic():
    """
    Move 150 px over 15 frames at 30 FPS with 10 px/m.

    distance = 15 m, time = 15/30 = 0.5 s → 30 m/s → 108 km/h
    """
    fps = 30.0
    ppm = 10.0
    estimator = SpeedEstimator(
        fps=fps,
        calibration=CalibrationManager(pixels_per_meter=ppm),
        smoothing_window=3,
        min_frames=3,
    )

    result = None
    for i in range(16):
        x = i * 10.0  # 10 px per frame
        result = estimator.update(TrackingResult(vehicles=[_vehicle(1, x, 0.0)]))

    assert result is not None and len(result) == 1
    speed = result[0]
    assert speed.speed_kmh is not None
    # Expect roughly 108 km/h; allow tolerance for lookback / smoothing.
    assert 70.0 <= speed.speed_kmh <= 140.0


def test_speed_smoothing_reduces_spikes():
    """Moving average should damp a single outlier spike."""
    estimator = SpeedEstimator(
        fps=30.0,
        calibration=CalibrationManager(pixels_per_meter=10.0),
        smoothing_window=5,
        min_frames=2,
    )

    x = 0.0
    speeds = []
    for i in range(20):
        # Steady small motion, one huge jump mid-way
        if i == 10:
            x += 500.0
        else:
            x += 5.0
        result = estimator.update(TrackingResult(vehicles=[_vehicle(1, x, 0.0)]))
        if result[0].speed_kmh is not None:
            speeds.append(result[0].speed_kmh)

    assert speeds, "Expected speed samples after warm-up"
    # Final smoothed speed should not equal the raw spike magnitude
    spike_raw_kmh = (500.0 / 10.0) / (1.0 / 30.0) * 3.6  # enormous
    assert speeds[-1] < spike_raw_kmh * 0.5


def test_stationary_vehicle_near_zero():
    """A vehicle that does not move should report near-zero speed."""
    estimator = SpeedEstimator(
        fps=25.0,
        calibration=CalibrationManager(pixels_per_meter=8.0),
        smoothing_window=3,
        min_frames=2,
    )
    for _ in range(15):
        result = estimator.update(TrackingResult(vehicles=[_vehicle(7, 200.0, 100.0)]))

    assert result[0].speed_kmh is not None
    assert result[0].speed_kmh < 1.0


def test_invalid_fps_raises():
    with pytest.raises(ValueError):
        SpeedEstimator(fps=0)


def test_mps_kmh_relationship():
    estimator = SpeedEstimator(
        fps=30.0,
        calibration=CalibrationManager(pixels_per_meter=10.0),
        smoothing_window=1,
        min_frames=2,
    )
    estimator.update(TrackingResult(vehicles=[_vehicle(1, 0.0, 0.0)]))
    estimator.update(TrackingResult(vehicles=[_vehicle(1, 0.0, 0.0)]))
    estimator.update(TrackingResult(vehicles=[_vehicle(1, 50.0, 0.0)]))
    result = estimator.update(TrackingResult(vehicles=[_vehicle(1, 100.0, 0.0)]))[0]

    if result.speed_kmh is not None and result.speed_mps is not None:
        assert math.isclose(result.speed_kmh, result.speed_mps * 3.6, rel_tol=1e-3)


def test_perspective_speed_estimator_constant_metric_speed():
    """
    A vehicle moving at constant 20 m/s (72 km/h) on an angled road should
    yield ~72 km/h both far from and close to the camera when calibrated.
    """
    import cv2
    import numpy as np

    src_pts = [(400, 100), (600, 100), (800, 500), (200, 500)]
    cal = PerspectiveCalibration(
        source_points=src_pts,
        target_width_m=10.0,
        target_length_m=40.0,
    )
    fps = 20.0  # 1 m per frame == 20 m/s == 72 km/h
    estimator = SpeedEstimator(
        fps=fps,
        calibration=CalibrationManager(strategy=cal),
        smoothing_window=3,
        min_frames=3,
    )

    # Inverse homography: metric world (5m, Y_m) -> image pixels for ground point
    inv_h = np.linalg.inv(cal._matrix)
    speeds = []
    for frame_i in range(30):
        world_pt = np.array([[[5.0, float(frame_i)]]], dtype=np.float32)
        img_pt = cv2.perspectiveTransform(world_pt, inv_h)[0][0]
        gx, gy = float(img_pt[0]), float(img_pt[1])
        # Ground point is bottom-center (cx, y2), so build bbox with y2 = gy
        veh = TrackedVehicle(
            track_id=1,
            xyxy=(gx - 25.0, gy - 40.0, gx + 25.0, gy),
            confidence=0.95,
            class_id=2,
            class_name="Car",
            centroid=(gx, gy - 20.0),
        )
        res = estimator.update(TrackingResult(vehicles=[veh]))[0]
        if res.speed_kmh is not None:
            speeds.append(res.speed_kmh)

    assert len(speeds) >= 10
    # Both early (far) and late (near) estimates should stay close to 72 km/h
    assert speeds[0] == pytest.approx(72.0, abs=2.0)
    assert speeds[-1] == pytest.approx(72.0, abs=2.0)


def test_video_processor_summarizes_median_not_peak():
    from services.video_processor import VideoProcessor

    samples = {
        1: [60.0, 62.0, 59.0, 61.0, 240.0],  # 1 spike should not dominate
        2: [70.0, 72.0, 68.0, 71.0],
        3: [250.0],  # 1-sample ghost track ignored when mature tracks exist
    }
    summary = VideoProcessor._summarize_track_speeds(samples)
    assert len(summary) == 2
    assert summary[0] == pytest.approx(61.0)
    assert summary[1] == pytest.approx(70.5)
