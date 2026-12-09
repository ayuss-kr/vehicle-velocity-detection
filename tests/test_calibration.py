"""Unit tests for the calibration module."""

from __future__ import annotations

import pytest

from services.calibration import (
    CalibrationManager,
    PerspectiveCalibration,
    UniformScaleCalibration,
)
from utils.exceptions import CalibrationError


def test_uniform_pixels_to_meters():
    cal = UniformScaleCalibration(_pixels_per_meter=10.0)
    assert cal.pixels_to_meters(100.0) == pytest.approx(10.0)
    assert cal.meters_to_pixels(5.0) == pytest.approx(50.0)


def test_rejects_non_positive_scale():
    with pytest.raises(CalibrationError):
        UniformScaleCalibration(_pixels_per_meter=0)

    cal = UniformScaleCalibration(_pixels_per_meter=10.0)
    with pytest.raises(CalibrationError):
        cal.set_pixels_per_meter(-1.0)


def test_manager_runtime_update():
    manager = CalibrationManager(pixels_per_meter=8.0)
    assert manager.pixels_per_meter == pytest.approx(8.0)
    manager.set_pixels_per_meter(20.0)
    assert manager.pixels_to_meters(40.0) == pytest.approx(2.0)


def test_manager_default_from_config():
    manager = CalibrationManager()
    assert manager.pixels_per_meter > 0
    assert manager.uses_ground_point is False


def test_perspective_calibration_maps_trapezoid_to_metric_rectangle():
    # Elevated camera view: top edge (far) is narrower than bottom edge (near).
    cal = PerspectiveCalibration(
        source_points=[(400, 100), (600, 100), (800, 500), (200, 500)],
        target_width_m=10.0,
        target_length_m=40.0,
    )
    assert cal.uses_ground_point is True

    # Full width across top edge (200 px) == 10 m; across bottom edge (600 px) == 10 m
    assert cal.points_to_meters((400, 100), (600, 100)) == pytest.approx(10.0, abs=1e-3)
    assert cal.points_to_meters((200, 500), (800, 500)) == pytest.approx(10.0, abs=1e-3)

    # Full length along left lane boundary == 40 m
    assert cal.points_to_meters((400, 100), (200, 500)) == pytest.approx(40.0, abs=1e-3)


def test_perspective_calibration_rejects_invalid_inputs():
    with pytest.raises(CalibrationError):
        PerspectiveCalibration(
            source_points=[(0, 0), (100, 0), (100, 100)],
            target_width_m=5.0,
            target_length_m=10.0,
        )

    # Collinear points
    with pytest.raises(CalibrationError):
        PerspectiveCalibration(
            source_points=[(0, 0), (50, 0), (100, 0), (100, 100)],
            target_width_m=5.0,
            target_length_m=10.0,
        )

    with pytest.raises(CalibrationError):
        PerspectiveCalibration(
            source_points=[(100, 100), (200, 100), (300, 300), (50, 300)],
            target_width_m=0.0,
            target_length_m=10.0,
        )


def test_perspective_calibration_rejects_horizon_points():
    cal = PerspectiveCalibration(
        source_points=[(400, 200), (600, 200), (800, 500), (200, 500)],
        target_width_m=10.0,
        target_length_m=30.0,
    )
    # Vanishing point of sides (400,200)->(200,500) and (600,200)->(800,500) is at y=-100
    assert cal.pixel_to_world((500, -150)) is None
    assert cal.points_to_meters((500, -150), (500, 300)) is None


def test_calibration_manager_perspective_strategy():
    strategy = PerspectiveCalibration(
        source_points=[(100, 100), (300, 100), (400, 400), (0, 400)],
        target_width_m=8.0,
        target_length_m=24.0,
    )
    manager = CalibrationManager(strategy=strategy)
    assert manager.uses_ground_point is True
    with pytest.raises(CalibrationError):
        manager.set_pixels_per_meter(10.0)


def test_perspective_auto_orders_counterclockwise_points():
    # Counter-clockwise order starting at top-left: TL -> BL -> BR -> TR
    cal = PerspectiveCalibration(
        source_points=[(400, 100), (200, 500), (800, 500), (600, 100)],
        target_width_m=10.0,
        target_length_m=40.0,
    )
    assert cal.source_points == ((400.0, 100.0), (600.0, 100.0), (800.0, 500.0), (200.0, 500.0))
    assert cal.points_to_meters((400, 100), (600, 100)) == pytest.approx(10.0, abs=1e-3)
    assert cal.points_to_meters((400, 100), (200, 500)) == pytest.approx(40.0, abs=1e-3)


def test_perspective_rejects_far_horizon_corridor_points():
    cal = PerspectiveCalibration(
        source_points=[(400, 280), (645, 290), (645, 425), (0, 420)],
        target_width_m=16.0,
        target_length_m=25.0,
    )
    # Near the top horizon bridge (y=220), far above the calibrated road zone
    assert cal.pixel_to_world((500, 220)) is None
