"""
Vehicle detection service powered by Ultralytics YOLO.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

import config
from utils.exceptions import ModelError
from utils.helpers import resolve_device
from utils.logger import logger


@dataclass
class Detection:
    """A single vehicle detection in image coordinates."""

    xyxy: Tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str

    @property
    def centroid(self) -> Tuple[float, float]:
        """Return the bounding-box centre (cx, cy)."""
        x1, y1, x2, y2 = self.xyxy
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def width(self) -> float:
        return self.xyxy[2] - self.xyxy[0]

    @property
    def height(self) -> float:
        return self.xyxy[3] - self.xyxy[1]


@dataclass
class DetectionResult:
    """Collection of detections for one frame."""

    detections: List[Detection] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.detections)

    def as_arrays(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return (xyxy, confidences, class_ids) NumPy arrays.

        Empty results yield zero-row arrays with the correct shapes.
        """
        if not self.detections:
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int32),
            )
        xyxy = np.array([d.xyxy for d in self.detections], dtype=np.float32)
        conf = np.array(
            [d.confidence for d in self.detections], dtype=np.float32
        )
        cls = np.array(
            [d.class_id for d in self.detections], dtype=np.int32
        )
        return xyxy, conf, cls


class VehicleDetector:
    """
    YOLO-based vehicle detector.

    Loads YOLOv11 by default and falls back to YOLOv8 if the primary
    weights cannot be resolved. Filters detections to vehicle classes only.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        confidence: Optional[float] = None,
        iou: Optional[float] = None,
        device: Optional[str] = None,
        class_ids: Optional[Sequence[int]] = None,
    ) -> None:
        self.model_path = model_path or config.MODEL_PATH
        self.confidence = (
            confidence if confidence is not None else config.CONFIDENCE_THRESHOLD
        )
        self.iou = iou if iou is not None else config.IOU_THRESHOLD
        self.device = resolve_device(device or config.DEVICE)
        self.class_ids = list(class_ids or config.VEHICLE_CLASS_IDS)
        self.class_names = dict(config.VEHICLE_CLASS_NAMES)
        self._model = None

    def load(self) -> None:
        """Load the YOLO model, with fallback to YOLOv8 on failure."""
        if self._model is not None:
            return

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ModelError(
                "Ultralytics is not installed. Run: pip install ultralytics"
            ) from exc

        errors: List[str] = []
        for candidate in (self.model_path, config.FALLBACK_MODEL_PATH, "yolov8n.pt"):
            try:
                logger.info("Loading YOLO model from %s ...", candidate)
                self._model = YOLO(candidate)
                self.model_path = str(candidate)
                # Move / bind device.
                self._model.to(self.device)
                logger.info(
                    "Model loaded: %s on %s", self.model_path, self.device
                )
                return
            except Exception as exc:  # noqa: BLE001 – collect and try next
                errors.append(f"{candidate}: {exc}")
                logger.warning("Failed to load %s: %s", candidate, exc)

        raise ModelError(
            "Unable to load a YOLO model. Tried primary and fallback paths. "
            + " | ".join(errors)
        )

    @property
    def model(self):
        """Lazy-load accessor for the underlying YOLO model."""
        if self._model is None:
            self.load()
        return self._model

    def set_confidence(self, value: float) -> None:
        """Update the detection confidence threshold at runtime."""
        if not 0.0 < value <= 1.0:
            raise ValueError("Confidence must be in (0, 1].")
        self.confidence = float(value)
        logger.info("Detection confidence set to %.2f", self.confidence)

    def detect(self, frame: np.ndarray) -> DetectionResult:
        """
        Run vehicle detection on a BGR frame.

        Args:
            frame: OpenCV BGR image (H, W, 3).

        Returns:
            ``DetectionResult`` containing only vehicle classes.
        """
        if frame is None or frame.size == 0:
            return DetectionResult()

        results = self.model.predict(
            source=frame,
            conf=self.confidence,
            iou=self.iou,
            classes=self.class_ids,
            imgsz=config.INFERENCE_IMGSZ,
            device=self.device,
            verbose=False,
        )

        detections: List[Detection] = []
        if not results:
            return DetectionResult(detections)

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return DetectionResult(detections)

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)

        for box, conf, cls_id in zip(xyxy, confs, clss):
            name = self.class_names.get(int(cls_id), f"Class-{cls_id}")
            detections.append(
                Detection(
                    xyxy=(
                        float(box[0]),
                        float(box[1]),
                        float(box[2]),
                        float(box[3]),
                    ),
                    confidence=float(conf),
                    class_id=int(cls_id),
                    class_name=name,
                )
            )

        return DetectionResult(detections=detections)

    def unload(self) -> None:
        """Release model references to free GPU / system memory."""
        self._model = None
        logger.info("Detector model unloaded.")
