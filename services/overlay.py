"""
Modern overlay rendering for tracked vehicles and speed labels.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

import config
from services.speed_estimator import VehicleSpeed
from utils.helpers import format_speed


class OverlayRenderer:
    """
    Draw bounding boxes and rounded labels onto video frames.

    Colour coding (BGR):
        Car → Green, Truck → Orange, Bus → Blue, Motorcycle → Purple
    """

    def __init__(
        self,
        font_scale: Optional[float] = None,
        thickness: Optional[int] = None,
        box_thickness: Optional[int] = None,
    ) -> None:
        self.font_scale = font_scale or config.LABEL_FONT_SCALE
        self.thickness = thickness or config.LABEL_THICKNESS
        self.box_thickness = box_thickness or config.BOX_THICKNESS
        self.font = cv2.FONT_HERSHEY_SIMPLEX

    def draw(
        self,
        frame: np.ndarray,
        speeds: List[VehicleSpeed],
        show_confidence: bool = False,
    ) -> np.ndarray:
        """
        Draw overlays in-place and return the same frame for chaining.

        Args:
            frame: BGR image to annotate (modified in place).
            speeds: Per-vehicle speed estimates for this frame.
            show_confidence: Optionally append detection confidence.

        Returns:
            The annotated frame (same object as input).
        """
        if frame is None or frame.size == 0:
            return frame

        for item in speeds:
            color = config.VEHICLE_COLORS.get(
                item.class_name, config.DEFAULT_BOX_COLOR
            )
            x1, y1, x2, y2 = [int(v) for v in item.xyxy]
            self._draw_box(frame, x1, y1, x2, y2, color)

            line1 = f"{item.class_name} #{item.track_id}"
            line2 = format_speed(item.speed_kmh)
            if show_confidence:
                line2 = f"{line2} ({item.confidence:.0%})"

            self._draw_label(frame, line1, line2, x1, y1, color)

        return frame

    def draw_calibration_zone(
        self,
        frame: np.ndarray,
        points: Sequence[Tuple[float, float]],
    ) -> np.ndarray:
        """Draw a subtle translucent quadrilateral for the calibrated road zone."""
        if frame is None or frame.size == 0 or len(points) != 4:
            return frame

        pts = np.array([[int(round(x)), int(round(y))] for x, y in points], dtype=np.int32)
        overlay = frame.copy()
        cv2.fillPoly(overlay, [pts], (255, 170, 50))
        cv2.addWeighted(overlay, 0.12, frame, 0.88, 0, frame)
        cv2.polylines(
            frame,
            [pts],
            isClosed=True,
            color=(255, 190, 70),
            thickness=2,
            lineType=cv2.LINE_AA,
        )
        for idx, (px, py) in enumerate(pts, start=1):
            cv2.circle(frame, (int(px), int(py)), 5, (255, 190, 70), -1, cv2.LINE_AA)
            cv2.putText(
                frame,
                str(idx),
                (int(px) + 7, int(py) - 6),
                self.font,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        return frame

    def _draw_box(
        self,
        frame: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        color: Tuple[int, int, int],
    ) -> None:
        """Draw a rectangle with slightly rounded corners via polylines."""
        # OpenCV lacks a true rounded-rect primitive; approximate with
        # a thick rectangle plus filled corner circles for a softer look.
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, self.box_thickness)
        radius = 4
        for cx, cy in ((x1, y1), (x2, y1), (x1, y2), (x2, y2)):
            cv2.circle(frame, (cx, cy), radius, color, -1, lineType=cv2.LINE_AA)

    def _draw_label(
        self,
        frame: np.ndarray,
        line1: str,
        line2: str,
        x1: int,
        y1: int,
        color: Tuple[int, int, int],
    ) -> None:
        """
        Draw a semi-transparent rounded label above the bounding box.
        """
        pad_x, pad_y = 8, 6
        gap = 4

        (w1, h1), _ = cv2.getTextSize(
            line1, self.font, self.font_scale, self.thickness
        )
        (w2, h2), _ = cv2.getTextSize(
            line2, self.font, self.font_scale, self.thickness
        )

        box_w = max(w1, w2) + pad_x * 2
        box_h = h1 + h2 + gap + pad_y * 2

        # Prefer placing the label above the box; flip below if clipped.
        lx1 = max(0, x1)
        ly2 = y1 - 6
        ly1 = ly2 - box_h
        if ly1 < 0:
            ly1 = y1 + 6
            ly2 = ly1 + box_h

        lx2 = min(frame.shape[1] - 1, lx1 + box_w)
        ly1 = max(0, ly1)
        ly2 = min(frame.shape[0] - 1, ly2)

        overlay = frame.copy()
        self._filled_rounded_rect(overlay, lx1, ly1, lx2, ly2, color, radius=8)
        # Soft dark panel for text contrast
        inner = (
            lx1 + 2,
            ly1 + 2,
            lx2 - 2,
            ly2 - 2,
        )
        self._filled_rounded_rect(
            overlay, inner[0], inner[1], inner[2], inner[3], (20, 20, 20), radius=6
        )
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        text_x = lx1 + pad_x
        text_y1 = ly1 + pad_y + h1
        text_y2 = text_y1 + gap + h2

        cv2.putText(
            frame,
            line1,
            (text_x, text_y1),
            self.font,
            self.font_scale,
            (255, 255, 255),
            self.thickness,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            line2,
            (text_x, text_y2),
            self.font,
            self.font_scale,
            (240, 240, 240),
            self.thickness,
            cv2.LINE_AA,
        )

    @staticmethod
    def _filled_rounded_rect(
        img: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        color: Tuple[int, int, int],
        radius: int = 8,
    ) -> None:
        """Draw a filled rounded rectangle using circles + rectangles."""
        if x2 <= x1 or y2 <= y1:
            return
        radius = min(radius, (x2 - x1) // 2, (y2 - y1) // 2)
        cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, -1)
        cv2.circle(img, (x1 + radius, y1 + radius), radius, color, -1, cv2.LINE_AA)
        cv2.circle(img, (x2 - radius, y1 + radius), radius, color, -1, cv2.LINE_AA)
        cv2.circle(img, (x1 + radius, y2 - radius), radius, color, -1, cv2.LINE_AA)
        cv2.circle(img, (x2 - radius, y2 - radius), radius, color, -1, cv2.LINE_AA)
