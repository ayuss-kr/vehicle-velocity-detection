"""
Pixel-to-meter calibration module.

Provides a pluggable interface so future calibration strategies
(vanishing-point, known landmark, GPS) can be added without rewriting
the speed estimator.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from math import hypot, sqrt
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

import config
from utils.exceptions import CalibrationError
from utils.logger import logger

Point2D = Tuple[float, float]


class CalibrationStrategy(ABC):
    """Abstract base for calibration strategies."""

    @abstractmethod
    def pixels_to_meters(self, pixel_distance: float) -> float:
        """Convert a Euclidean pixel distance to metres."""

    @abstractmethod
    def meters_to_pixels(self, meters: float) -> float:
        """Convert metres to an approximate pixel distance."""

    def points_to_meters(
        self, p1: Point2D, p2: Point2D
    ) -> Optional[float]:
        """
        Convert motion between two image coordinates into metres.

        Returns ``None`` if either point cannot be validly mapped (e.g.,
        at or above a camera horizon line).
        """
        return self.pixels_to_meters(hypot(p2[0] - p1[0], p2[1] - p1[1]))

    @property
    def uses_ground_point(self) -> bool:
        """Whether speed tracking should use bbox bottom-center on the road plane."""
        return False

    @property
    @abstractmethod
    def pixels_per_meter(self) -> float:
        """Current pixels-per-metre scale factor."""


@dataclass
class UniformScaleCalibration(CalibrationStrategy):
    """
    Simple uniform scale: one global pixels-per-metre value.

    Suitable for roughly top-down or fixed roadside cameras where
    perspective distortion is acceptable for an estimate.
    """

    _pixels_per_meter: float = config.PIXELS_PER_METER

    def __post_init__(self) -> None:
        self.set_pixels_per_meter(self._pixels_per_meter)

    @property
    def pixels_per_meter(self) -> float:
        return self._pixels_per_meter

    def set_pixels_per_meter(self, value: float) -> None:
        """
        Update the scale factor at runtime.

        Args:
            value: Positive pixels-per-metre value.

        Raises:
            CalibrationError: If the value is not positive.
        """
        if value <= 0:
            raise CalibrationError(
                f"PIXELS_PER_METER must be positive, got {value}."
            )
        self._pixels_per_meter = float(value)
        logger.info("Calibration updated: %.4f px/m", self._pixels_per_meter)

    def pixels_to_meters(self, pixel_distance: float) -> float:
        """Convert pixel distance to metres using the uniform scale."""
        return float(pixel_distance) / self._pixels_per_meter

    def meters_to_pixels(self, meters: float) -> float:
        """Convert metres to pixels using the uniform scale."""
        return float(meters) * self._pixels_per_meter


@dataclass
class PerspectiveCalibration(CalibrationStrategy):
    """
    4-point homography calibration for elevated, angled, or overhead cameras.

    Maps image pixel coordinates on the road plane to a metric top-down
    bird's-eye plane (in metres) using a 3x3 perspective transform.
    Points must be ordered around the perimeter of a known road rectangle:
    ``[top_left, top_right, bottom_right, bottom_left]``.
    """

    source_points: Sequence[Point2D]
    target_width_m: float
    target_length_m: float
    _matrix: np.ndarray = field(init=False, repr=False)
    _approx_ppm: float = field(init=False, repr=False)
    _quad_center_w_sign: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if len(self.source_points) != 4:
            raise CalibrationError(
                f"Perspective calibration requires exactly 4 points, got {len(self.source_points)}."
            )
        if self.target_width_m <= 0 or self.target_length_m <= 0:
            raise CalibrationError(
                "Real-world width and length must both be positive."
            )

        pts = [(float(x), float(y)) for x, y in self.source_points]
        for x, y in pts:
            if not (np.isfinite(x) and np.isfinite(y)):
                raise CalibrationError("Calibration coordinates must be finite numbers.")

        self.source_points = tuple(pts)
        self.target_width_m = float(self.target_width_m)
        self.target_length_m = float(self.target_length_m)

        if not self._is_valid_quad(pts):
            raise CalibrationError(
                "The 4 calibration points must form a non-degenerate quadrilateral "
                "(no 3 collinear points and non-zero area)."
            )

        src = np.array(pts, dtype=np.float32)
        dst = np.array(
            [
                [0.0, 0.0],
                [self.target_width_m, 0.0],
                [self.target_width_m, self.target_length_m],
                [0.0, self.target_length_m],
            ],
            dtype=np.float32,
        )

        matrix = cv2.getPerspectiveTransform(src, dst)
        if not np.all(np.isfinite(matrix)) or abs(float(np.linalg.det(matrix))) < 1e-12:
            raise CalibrationError(
                "Could not compute a valid perspective transform from the selected points."
            )
        self._matrix = matrix.astype(np.float64)

        # Record the homogeneous w-sign at the quad centroid so points behind
        # the vanishing line (horizon) are safely rejected.
        cx = sum(p[0] for p in pts) / 4.0
        cy = sum(p[1] for p in pts) / 4.0
        w_center = (
            self._matrix[2, 0] * cx
            + self._matrix[2, 1] * cy
            + self._matrix[2, 2]
        )
        self._quad_center_w_sign = 1.0 if w_center >= 0 else -1.0

        area_px = float(cv2.contourArea(src))
        area_m2 = self.target_width_m * self.target_length_m
        self._approx_ppm = max(1e-3, sqrt(area_px / area_m2))

        logger.info(
            "PerspectiveCalibration ready (%.2fm x %.2fm, approx %.2f px/m)",
            self.target_width_m,
            self.target_length_m,
            self._approx_ppm,
        )

    @staticmethod
    def _is_valid_quad(pts: Sequence[Point2D]) -> bool:
        """Ensure non-zero area and that no 3 points are nearly collinear."""
        src = np.array(pts, dtype=np.float32)
        if float(cv2.contourArea(src)) < 25.0:
            return False
        for i in range(4):
            p0 = pts[i]
            p1 = pts[(i + 1) % 4]
            p2 = pts[(i + 2) % 4]
            cross = abs(
                (p1[0] - p0[0]) * (p2[1] - p0[1])
                - (p1[1] - p0[1]) * (p2[0] - p0[0])
            )
            if cross < 10.0:
                return False
        return True

    @property
    def uses_ground_point(self) -> bool:
        return True

    @property
    def pixels_per_meter(self) -> float:
        return self._approx_ppm

    def pixel_to_world(self, point: Point2D) -> Optional[Point2D]:
        """
        Project an image pixel coordinate onto the metric ground plane.

        Returns ``None`` when the point lies on or behind the horizon line.
        """
        x, y = float(point[0]), float(point[1])
        m = self._matrix
        w = m[2, 0] * x + m[2, 1] * y + m[2, 2]
        if w * self._quad_center_w_sign <= 1e-6:
            return None
        wx = (m[0, 0] * x + m[0, 1] * y + m[0, 2]) / w
        wy = (m[1, 0] * x + m[1, 1] * y + m[1, 2]) / w
        if not (np.isfinite(wx) and np.isfinite(wy)):
            return None
        return (float(wx), float(wy))

    def points_to_meters(
        self, p1: Point2D, p2: Point2D
    ) -> Optional[float]:
        """Compute Euclidean ground-plane distance in metres between two pixels."""
        w1 = self.pixel_to_world(p1)
        w2 = self.pixel_to_world(p2)
        if w1 is None or w2 is None:
            return None
        return hypot(w2[0] - w1[0], w2[1] - w1[1])

    def pixels_to_meters(self, pixel_distance: float) -> float:
        """Approximate fallback conversion using average quad scale."""
        return float(pixel_distance) / self._approx_ppm

    def meters_to_pixels(self, meters: float) -> float:
        """Approximate fallback conversion using average quad scale."""
        return float(meters) * self._approx_ppm


class CalibrationManager:
    """
    Facade that holds the active calibration strategy.

    Future strategies (homography, zone-based) can be swapped in via
    ``set_strategy`` without touching callers.
    """

    def __init__(
        self,
        strategy: Optional[CalibrationStrategy] = None,
        pixels_per_meter: Optional[float] = None,
    ) -> None:
        if strategy is not None:
            self._strategy = strategy
        else:
            ppm = (
                pixels_per_meter
                if pixels_per_meter is not None
                else config.PIXELS_PER_METER
            )
            self._strategy = UniformScaleCalibration(_pixels_per_meter=ppm)

    @property
    def strategy(self) -> CalibrationStrategy:
        return self._strategy

    @property
    def uses_ground_point(self) -> bool:
        return self._strategy.uses_ground_point

    def set_strategy(self, strategy: CalibrationStrategy) -> None:
        """Replace the active calibration strategy."""
        self._strategy = strategy
        logger.info("Calibration strategy set to %s", type(strategy).__name__)

    def set_pixels_per_meter(self, value: float) -> None:
        """
        Convenience for uniform-scale strategies.

        Raises:
            CalibrationError: If the active strategy does not support updates.
        """
        if isinstance(self._strategy, UniformScaleCalibration):
            self._strategy.set_pixels_per_meter(value)
        else:
            raise CalibrationError(
                "Active calibration strategy does not support "
                "set_pixels_per_meter."
            )

    def pixels_to_meters(self, pixel_distance: float) -> float:
        return self._strategy.pixels_to_meters(pixel_distance)

    def points_to_meters(
        self, p1: Point2D, p2: Point2D
    ) -> Optional[float]:
        return self._strategy.points_to_meters(p1, p2)

    @property
    def pixels_per_meter(self) -> float:
        return self._strategy.pixels_per_meter
