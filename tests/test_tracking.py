"""Unit tests for tracking ID consistency."""

from __future__ import annotations

from services.detection import Detection, DetectionResult
from services.tracking import VehicleTracker


def _det(x: float, y: float, w: float = 40.0, h: float = 40.0) -> Detection:
    return Detection(
        xyxy=(x, y, x + w, y + h),
        confidence=0.9,
        class_id=2,
        class_name="Car",
    )


def test_tracker_assigns_stable_ids():
    tracker = VehicleTracker()
    # First frame – two cars
    r1 = tracker.update(
        DetectionResult(detections=[_det(10, 10), _det(200, 10)])
    )
    assert len(r1) == 2
    ids_f1 = sorted(v.track_id for v in r1.vehicles)

    # Second frame – slight movement, same cars
    r2 = tracker.update(
        DetectionResult(detections=[_det(12, 11), _det(202, 12)])
    )
    ids_f2 = sorted(v.track_id for v in r2.vehicles)

    assert ids_f1 == ids_f2
    assert ids_f1[0] != ids_f1[1]


def test_tracker_new_vehicle_gets_new_id():
    tracker = VehicleTracker()
    # Warm up first track across a few frames (ByteTrack needs persistence).
    for _ in range(3):
        r1 = tracker.update(DetectionResult(detections=[_det(10, 10)]))
    id1 = r1.vehicles[0].track_id

    # Introduce a second, spatially distant vehicle and keep both visible.
    ids = set()
    for offset in range(5):
        r2 = tracker.update(
            DetectionResult(
                detections=[
                    _det(12 + offset, 11),
                    _det(400 + offset, 300),
                ]
            )
        )
        ids.update(v.track_id for v in r2.vehicles)

    assert id1 in ids
    assert len(ids) >= 2


def test_tracker_reset_clears_state():
    tracker = VehicleTracker()
    tracker.update(DetectionResult(detections=[_det(10, 10)]))
    tracker.reset()
    r = tracker.update(DetectionResult(detections=[_det(10, 10)]))
    assert r.vehicles[0].track_id == 1


def test_empty_detections():
    tracker = VehicleTracker()
    r = tracker.update(DetectionResult(detections=[]))
    assert len(r) == 0
