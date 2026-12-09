"""
Multi-object vehicle tracking using ByteTrack via Ultralytics / Supervision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

import config
from services.detection import Detection, DetectionResult
from utils.logger import logger


@dataclass
class TrackedVehicle:
    """A tracked vehicle with a stable identity."""

    track_id: int
    xyxy: Tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str
    centroid: Tuple[float, float]

    @property
    def label(self) -> str:
        """Human-readable label, e.g. ``Car #7``."""
        return f"{self.class_name} #{self.track_id}"


@dataclass
class TrackingResult:
    """Tracking output for a single frame."""

    vehicles: List[TrackedVehicle] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.vehicles)

    def by_id(self) -> Dict[int, TrackedVehicle]:
        return {v.track_id: v for v in self.vehicles}


class VehicleTracker:
    """
    ByteTrack-based tracker that assigns stable IDs to detections.

    Prefer Ultralytics' built-in ``model.track`` path when a detector
    model is available; otherwise fall back to a Supervision ByteTrack
    wrapper operating on precomputed detections.
    """

    def __init__(
        self,
        tracker_type: Optional[str] = None,
        tracker_config: Optional[str] = None,
    ) -> None:
        self.tracker_type = tracker_type or config.TRACKER_TYPE
        self.tracker_config = tracker_config or config.TRACKER_CONFIG
        self._sv_tracker = None
        self._frame_index = 0
        self._id_remap: Dict[int, int] = {}
        self._next_display_id = 1

    def _ensure_sv_tracker(self) -> None:
        """Lazily initialise a Supervision ByteTrack instance."""
        if self._sv_tracker is not None:
            return
        try:
            import supervision as sv

            self._sv_tracker = sv.ByteTrack()
            logger.info("Initialised Supervision ByteTrack tracker.")
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Supervision ByteTrack unavailable (%s); "
                "using simple centroid tracker fallback.",
                exc,
            )
            self._sv_tracker = _CentroidTracker()

    def _display_id(self, raw_id: int) -> int:
        """Map internal tracker IDs to sequential display IDs starting at 1."""
        if raw_id not in self._id_remap:
            self._id_remap[raw_id] = self._next_display_id
            self._next_display_id += 1
        return self._id_remap[raw_id]

    def update(self, detection_result: DetectionResult) -> TrackingResult:
        """
        Update tracker state with the latest detections.

        Args:
            detection_result: Filtered vehicle detections for the frame.

        Returns:
            ``TrackingResult`` with stable vehicle IDs.
        """
        self._ensure_sv_tracker()
        self._frame_index += 1

        xyxy, confidences, class_ids = detection_result.as_arrays()

        # Supervision path
        if hasattr(self._sv_tracker, "update_with_detections"):
            import supervision as sv

            detections = sv.Detections(
                xyxy=xyxy,
                confidence=confidences,
                class_id=class_ids,
            )
            tracked = self._sv_tracker.update_with_detections(detections)
            vehicles = self._from_sv(tracked, detection_result)
            return TrackingResult(vehicles=vehicles)

        # Centroid fallback
        tracked_list = self._sv_tracker.update(detection_result.detections)
        return TrackingResult(vehicles=tracked_list)

    def _from_sv(
        self,
        tracked,
        detection_result: DetectionResult,
    ) -> List[TrackedVehicle]:
        """Convert Supervision Detections (with tracker_id) to TrackedVehicle."""
        vehicles: List[TrackedVehicle] = []
        if tracked.tracker_id is None or len(tracked) == 0:
            return vehicles

        name_lookup = {
            d.class_id: d.class_name for d in detection_result.detections
        }
        # Prefer config names for consistency
        name_lookup.update(config.VEHICLE_CLASS_NAMES)

        for i in range(len(tracked)):
            tid = int(tracked.tracker_id[i])
            if tid < 0:
                continue
            box = tracked.xyxy[i]
            cls_id = int(tracked.class_id[i]) if tracked.class_id is not None else 2
            conf = (
                float(tracked.confidence[i])
                if tracked.confidence is not None
                else 0.0
            )
            cx = float((box[0] + box[2]) / 2.0)
            cy = float((box[1] + box[3]) / 2.0)
            vehicles.append(
                TrackedVehicle(
                    track_id=self._display_id(tid),
                    xyxy=(
                        float(box[0]),
                        float(box[1]),
                        float(box[2]),
                        float(box[3]),
                    ),
                    confidence=conf,
                    class_id=cls_id,
                    class_name=name_lookup.get(cls_id, f"Class-{cls_id}"),
                    centroid=(cx, cy),
                )
            )
        return vehicles

    def reset(self) -> None:
        """Reset tracker state for a new video."""
        self._sv_tracker = None
        self._frame_index = 0
        self._id_remap.clear()
        self._next_display_id = 1
        logger.info("Tracker reset.")


class _CentroidTracker:
    """
    Lightweight IOU / centroid tracker used when Supervision is unavailable.

    Not as robust as ByteTrack, but keeps the pipeline functional.
    """

    def __init__(self, max_lost: int = 30, iou_threshold: float = 0.3) -> None:
        self.max_lost = max_lost
        self.iou_threshold = iou_threshold
        self._next_id = 1
        self._tracks: Dict[int, dict] = {}

    @staticmethod
    def _iou(a: Tuple[float, float, float, float], b: Tuple[float, ...]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)
        inter = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    def update(self, detections: List[Detection]) -> List[TrackedVehicle]:
        """Greedy IOU matching between existing tracks and new detections."""
        if not self._tracks and not detections:
            return []

        track_ids = list(self._tracks.keys())
        matched_tracks = set()
        matched_dets = set()
        assignments: List[Tuple[int, int]] = []

        # Build IOU matrix and greedily assign
        ious: List[Tuple[float, int, int]] = []
        for ti, tid in enumerate(track_ids):
            for di, det in enumerate(detections):
                ious.append((self._iou(self._tracks[tid]["xyxy"], det.xyxy), ti, di))
        ious.sort(reverse=True)

        for score, ti, di in ious:
            if score < self.iou_threshold:
                break
            if ti in matched_tracks or di in matched_dets:
                continue
            matched_tracks.add(ti)
            matched_dets.add(di)
            assignments.append((track_ids[ti], di))

        for tid, di in assignments:
            det = detections[di]
            self._tracks[tid] = {
                "xyxy": det.xyxy,
                "confidence": det.confidence,
                "class_id": det.class_id,
                "class_name": det.class_name,
                "lost": 0,
            }

        for di, det in enumerate(detections):
            if di in matched_dets:
                continue
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = {
                "xyxy": det.xyxy,
                "confidence": det.confidence,
                "class_id": det.class_id,
                "class_name": det.class_name,
                "lost": 0,
            }

        for ti, tid in enumerate(track_ids):
            if ti in matched_tracks:
                continue
            self._tracks[tid]["lost"] += 1

        stale = [tid for tid, t in self._tracks.items() if t["lost"] > self.max_lost]
        for tid in stale:
            del self._tracks[tid]

        result: List[TrackedVehicle] = []
        for tid, t in self._tracks.items():
            if t["lost"] > 0:
                continue
            x1, y1, x2, y2 = t["xyxy"]
            result.append(
                TrackedVehicle(
                    track_id=tid,
                    xyxy=t["xyxy"],
                    confidence=t["confidence"],
                    class_id=t["class_id"],
                    class_name=t["class_name"],
                    centroid=((x1 + x2) / 2.0, (y1 + y2) / 2.0),
                )
            )
        return result
