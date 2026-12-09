"""
Speed estimation from tracked vehicle centroids.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from statistics import median
from typing import Deque, Dict, List, Optional, Tuple

import config
from services.calibration import CalibrationManager
from services.tracking import TrackedVehicle, TrackingResult
from utils.helpers import clamp
from utils.logger import logger


@dataclass
class VehicleSpeed:
    """Speed estimate for a single tracked vehicle."""

    track_id: int
    speed_kmh: Optional[float]
    speed_mps: Optional[float]
    class_name: str
    xyxy: Tuple[float, float, float, float]
    confidence: float

    @property
    def display_speed(self) -> str:
        if self.speed_kmh is None:
            return "..."
        return f"{self.speed_kmh:.0f} km/h"


class SpeedEstimator:
    """
    Estimate vehicle speed from pixel displacement over time.

    Formula
    -------
    distance_meters = pixel_distance / pixels_per_meter
    time_seconds    = frames_elapsed / fps
    speed_mps       = distance_meters / time_seconds
    speed_kmh       = speed_mps * 3.6

    Speeds are smoothed with a moving average to reduce flicker.
    """

    def __init__(
        self,
        fps: float,
        calibration: Optional[CalibrationManager] = None,
        smoothing_window: Optional[int] = None,
        min_frames: Optional[int] = None,
    ) -> None:
        if fps <= 0:
            raise ValueError("FPS must be positive.")

        self.fps = float(fps)
        self.calibration = calibration or CalibrationManager()
        self.smoothing_window = (
            smoothing_window
            if smoothing_window is not None
            else config.SPEED_SMOOTHING_WINDOW
        )
        self.min_frames = (
            min_frames if min_frames is not None else config.MIN_FRAMES_FOR_SPEED
        )

        # track_id -> deque of (frame_index, cx, cy)
        self._history: Dict[int, Deque[Tuple[int, float, float]]] = defaultdict(
            lambda: deque(maxlen=max(self.smoothing_window * 3, 30))
        )
        # track_id -> list of raw km/h samples
        self._speed_samples: Dict[int, List[float]] = defaultdict(list)
        # track_id -> last smoothed km/h
        self._last_speed: Dict[int, float] = {}
        self._frame_index = 0

        logger.info(
            "SpeedEstimator ready (fps=%.2f, px/m=%.2f, window=%d)",
            self.fps,
            self.calibration.pixels_per_meter,
            self.smoothing_window,
        )

    def update(self, tracking: TrackingResult) -> List[VehicleSpeed]:
        """
        Ingest one frame of tracking results and return speed estimates.

        Args:
            tracking: Tracker output for the current frame.

        Returns:
            List of ``VehicleSpeed`` for every currently visible vehicle.
        """
        self._frame_index += 1
        results: List[VehicleSpeed] = []

        active_ids = set()
        for vehicle in tracking.vehicles:
            active_ids.add(vehicle.track_id)
            speed = self._estimate_for_vehicle(vehicle)
            results.append(speed)

        # Optionally prune very old inactive tracks to bound memory.
        self._prune_inactive(active_ids)
        return results

    def _estimate_for_vehicle(self, vehicle: TrackedVehicle) -> VehicleSpeed:
        """Compute smoothed speed for a single tracked vehicle."""
        if self.calibration.uses_ground_point:
            x1, _y1, x2, y2 = vehicle.xyxy
            ref_x, ref_y = (x1 + x2) / 2.0, float(y2)
        else:
            ref_x, ref_y = vehicle.centroid

        history = self._history[vehicle.track_id]
        history.append((self._frame_index, ref_x, ref_y))

        speed_kmh: Optional[float] = self._last_speed.get(vehicle.track_id)
        speed_mps: Optional[float] = (
            speed_kmh / 3.6 if speed_kmh is not None else None
        )

        if len(history) >= self.min_frames:
            # Compare across ~0.4s (when available) to damp bounding-box jitter.
            target_lookback = max(
                self.min_frames,
                self.smoothing_window,
                int(round(self.fps * 0.4)),
            )
            lookback = min(len(history) - 1, target_lookback)
            prev_frame, prev_x, prev_y = (
                history[-(lookback + 1)] if len(history) > lookback else history[0]
            )
            curr_frame, curr_x, curr_y = history[-1]

            frames_elapsed = curr_frame - prev_frame
            if frames_elapsed > 0:
                distance_m = self.calibration.points_to_meters(
                    (prev_x, prev_y), (curr_x, curr_y)
                )
                time_s = frames_elapsed / self.fps

                if distance_m is not None and time_s > 0:
                    raw_mps = distance_m / time_s
                    raw_kmh = raw_mps * 3.6
                    # Discard impossible tracking jumps / horizon glitches instead
                    # of letting them inflate the smoothed speed.
                    if config.MIN_SPEED_KMH <= raw_kmh <= config.MAX_SPEED_KMH:
                        samples = self._speed_samples[vehicle.track_id]
                        samples.append(raw_kmh)
                        if len(samples) > self.smoothing_window * 4:
                            del samples[: len(samples) - self.smoothing_window * 2]

                        recent = samples[-max(1, self.smoothing_window):]
                        smoothed = float(median(recent))
                        smoothed = clamp(
                            smoothed, config.MIN_SPEED_KMH, config.MAX_SPEED_KMH
                        )
                        speed_kmh = smoothed
                        speed_mps = smoothed / 3.6
                        self._last_speed[vehicle.track_id] = smoothed

        return VehicleSpeed(
            track_id=vehicle.track_id,
            speed_kmh=speed_kmh,
            speed_mps=speed_mps,
            class_name=vehicle.class_name,
            xyxy=vehicle.xyxy,
            confidence=vehicle.confidence,
        )

    def _prune_inactive(self, active_ids: set, grace: int = 60) -> None:
        """Drop histories for tracks not seen recently."""
        # Keep histories for tracks that might briefly disappear.
        # Full prune when they exceed grace frames of absence is handled
        # simply by only storing active tracks here when dict grows large.
        if len(self._history) < 200:
            return
        stale = [tid for tid in self._history if tid not in active_ids]
        for tid in stale[: len(stale) // 2]:
            self._history.pop(tid, None)
            self._speed_samples.pop(tid, None)
            self._last_speed.pop(tid, None)

    def reset(self) -> None:
        """Clear all track histories (e.g. when starting a new video)."""
        self._history.clear()
        self._speed_samples.clear()
        self._last_speed.clear()
        self._frame_index = 0
        logger.info("SpeedEstimator reset.")

    def set_pixels_per_meter(self, value: float) -> None:
        """Update calibration without recreating the estimator."""
        self.calibration.set_pixels_per_meter(value)
