"""
End-to-end video processing pipeline.

Detect → Track → Estimate speed → Overlay → Write output video.
"""

from __future__ import annotations

import time
import traceback
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from statistics import median
from typing import Callable, Dict, List, Optional, Tuple

import cv2

import config
from services.calibration import (
    CalibrationManager,
    PerspectiveCalibration,
    Point2D,
)
from services.detection import VehicleDetector
from services.overlay import OverlayRenderer
from services.speed_estimator import SpeedEstimator
from services.tracking import VehicleTracker
from utils.exceptions import ProcessingError, VideoError
from utils.helpers import timed
from utils.logger import logger
from utils.video_utils import probe_video
from utils.video_writer import create_video_writer, finalize_browser_video


class JobStatus(str, Enum):
    """Lifecycle states for a processing job."""

    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class ProcessingStage(str, Enum):
    """Human-readable pipeline stages for the UI."""

    QUEUED = "queued"
    OPENING = "opening"
    LOADING_MODEL = "loading_model"
    DETECTING = "detecting"
    TRACKING = "tracking"
    ESTIMATING = "estimating"
    RENDERING = "rendering"
    COMPLETED = "completed"
    FAILED = "failed"


STAGE_LABELS = {
    ProcessingStage.QUEUED: "Queued",
    ProcessingStage.OPENING: "Opening Video",
    ProcessingStage.LOADING_MODEL: "Loading Model",
    ProcessingStage.DETECTING: "Detecting Vehicles",
    ProcessingStage.TRACKING: "Tracking Vehicles",
    ProcessingStage.ESTIMATING: "Estimating Speed",
    ProcessingStage.RENDERING: "Rendering Output",
    ProcessingStage.COMPLETED: "Completed",
    ProcessingStage.FAILED: "Failed",
}


@dataclass
class ProcessingJob:
    """Mutable state for an asynchronous processing job."""

    job_id: str
    input_path: Path
    output_path: Path
    original_filename: str = ""
    status: JobStatus = JobStatus.QUEUED
    stage: ProcessingStage = ProcessingStage.QUEUED
    progress: float = 0.0
    message: str = "Queued"
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    fps: float = 0.0
    total_frames: int = 0
    processed_frames: int = 0
    vehicles_seen: int = 0
    processing_fps: float = 0.0
    avg_speed_kmh: Optional[float] = None
    max_speed_kmh: Optional[float] = None
    processing_time_sec: Optional[float] = None
    confidence: float = config.CONFIDENCE_THRESHOLD
    pixels_per_meter: float = config.PIXELS_PER_METER
    calibration_mode: str = "uniform"
    perspective_points: Optional[List[Point2D]] = None
    real_width_m: float = config.DEFAULT_REAL_WIDTH_M
    real_length_m: float = config.DEFAULT_REAL_LENGTH_M

    def to_dict(self) -> Dict:
        """Serialize job state for JSON API responses."""
        return {
            "job_id": self.job_id,
            "status": self.status.value,
            "stage": self.stage.value,
            "stage_label": STAGE_LABELS.get(self.stage, self.message),
            "progress": round(self.progress, 2),
            "message": self.message,
            "error": self.error,
            "fps": self.fps,
            "total_frames": self.total_frames,
            "processed_frames": self.processed_frames,
            "vehicles_seen": self.vehicles_seen,
            "processing_fps": round(self.processing_fps, 2),
            "avg_speed_kmh": (
                round(self.avg_speed_kmh, 1)
                if self.avg_speed_kmh is not None
                else None
            ),
            "max_speed_kmh": (
                round(self.max_speed_kmh, 1)
                if self.max_speed_kmh is not None
                else None
            ),
            "processing_time_sec": (
                round(self.processing_time_sec, 1)
                if self.processing_time_sec is not None
                else None
            ),
            "original_filename": self.original_filename,
            "calibration_mode": self.calibration_mode,
            "output_ready": self.status == JobStatus.COMPLETED,
            "output_name": self.output_path.name
            if self.status == JobStatus.COMPLETED
            else None,
        }


ProgressCallback = Callable[[ProcessingJob], None]


class VideoProcessor:
    """
    Orchestrates detection, tracking, speed estimation, and rendering
    for a single video file.
    """

    def __init__(
        self,
        detector: Optional[VehicleDetector] = None,
        tracker: Optional[VehicleTracker] = None,
        renderer: Optional[OverlayRenderer] = None,
    ) -> None:
        self.detector = detector or VehicleDetector()
        self.tracker = tracker or VehicleTracker()
        self.renderer = renderer or OverlayRenderer()

    def process(
        self,
        job: ProcessingJob,
        on_progress: Optional[ProgressCallback] = None,
    ) -> Path:
        """
        Process ``job.input_path`` and write annotated video to ``job.output_path``.
        """
        job.status = JobStatus.PROCESSING
        job.started_at = time.perf_counter()
        self._set_stage(job, ProcessingStage.OPENING, "Opening video...", 2.0)
        self._notify(job, on_progress)

        try:
            fps, frame_count, width, height = probe_video(job.input_path)
        except VideoError:
            job.status = JobStatus.FAILED
            job.stage = ProcessingStage.FAILED
            job.error = "Unable to open or read the video."
            job.message = job.error
            self._notify(job, on_progress)
            raise

        job.fps = fps
        job.total_frames = frame_count

        self.detector.set_confidence(job.confidence)
        self.tracker.reset()

        perspective_zone: Optional[List[Point2D]] = None
        if job.calibration_mode == "perspective" and job.perspective_points:
            strategy = PerspectiveCalibration(
                source_points=job.perspective_points,
                target_width_m=job.real_width_m,
                target_length_m=job.real_length_m,
            )
            calibration = CalibrationManager(strategy=strategy)
            perspective_zone = list(strategy.source_points)
        else:
            calibration = CalibrationManager(pixels_per_meter=job.pixels_per_meter)
        speed_estimator = SpeedEstimator(fps=fps, calibration=calibration)

        self._set_stage(
            job, ProcessingStage.LOADING_MODEL, "Loading detection model...", 8.0
        )
        self._notify(job, on_progress)
        self.detector.load()

        capture = cv2.VideoCapture(str(job.input_path))
        if not capture.isOpened():
            raise VideoError(f"Failed to open video: {job.input_path}")

        job.output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            writer, output_codec = create_video_writer(
                job.output_path, fps, (width, height)
            )
        except RuntimeError as exc:
            capture.release()
            raise ProcessingError(str(exc)) from exc

        seen_ids = set()
        # Per-track speed samples for robust median-per-vehicle summary stats
        track_speed_samples: Dict[int, List[float]] = defaultdict(list)
        frame_idx = 0
        loop_start = time.perf_counter()
        capture_ref = capture
        writer_ref = writer
        codec_used = output_codec

        try:
            self._set_stage(
                job, ProcessingStage.DETECTING, "Detecting vehicles...", 10.0
            )
            self._notify(job, on_progress)

            with timed(f"Process job {job.job_id}"):
                while True:
                    ok, frame = capture_ref.read()
                    if not ok or frame is None:
                        break

                    detections = self.detector.detect(frame)
                    tracking = self.tracker.update(detections)
                    speeds = speed_estimator.update(tracking)
                    if perspective_zone is not None:
                        self.renderer.draw_calibration_zone(frame, perspective_zone)
                    self.renderer.draw(frame, speeds)

                    for v in tracking.vehicles:
                        seen_ids.add(v.track_id)
                    for item in speeds:
                        if item.speed_kmh is not None:
                            track_speed_samples[item.track_id].append(item.speed_kmh)

                    writer_ref.write(frame)
                    frame_idx += 1
                    job.processed_frames = frame_idx
                    job.vehicles_seen = len(seen_ids)

                    vehicle_speeds = self._summarize_track_speeds(track_speed_samples)
                    if vehicle_speeds:
                        job.max_speed_kmh = max(vehicle_speeds)
                        job.avg_speed_kmh = sum(vehicle_speeds) / len(vehicle_speeds)
                    if job.started_at is not None:
                        job.processing_time_sec = time.perf_counter() - job.started_at

                    elapsed = time.perf_counter() - loop_start
                    job.processing_fps = frame_idx / elapsed if elapsed > 0 else 0.0

                    if frame_count > 0:
                        ratio = frame_idx / frame_count
                        job.progress = min(96.0, 10.0 + ratio * 86.0)
                        self._update_loop_stage(job, ratio)
                    else:
                        job.progress = min(95.0, job.progress + 0.05)

                    if frame_idx == 1 or frame_idx % 5 == 0:
                        job.message = STAGE_LABELS.get(job.stage, "Processing...")
                        self._notify(job, on_progress)

                    del frame

            if frame_idx == 0:
                raise VideoError("Video contained no readable frames.")

            writer_ref.release()
            writer_ref = None
            capture_ref.release()
            capture_ref = None

            # Ensure browser-playable H.264 when needed.
            self._set_stage(
                job,
                ProcessingStage.RENDERING,
                "Preparing video for playback...",
                97.0,
            )
            self._notify(job, on_progress)
            finalize_browser_video(job.output_path, codec_used)

            vehicle_speeds_final = self._summarize_track_speeds(track_speed_samples)
            job.vehicles_seen = len(seen_ids)
            job.max_speed_kmh = max(vehicle_speeds_final) if vehicle_speeds_final else 0.0
            job.avg_speed_kmh = (
                (sum(vehicle_speeds_final) / len(vehicle_speeds_final))
                if vehicle_speeds_final
                else 0.0
            )
            job.processing_time_sec = time.perf_counter() - (job.started_at or loop_start)
            job.progress = 100.0
            job.status = JobStatus.COMPLETED
            job.stage = ProcessingStage.COMPLETED
            job.message = "Processing complete."
            job.finished_at = time.time()
            self._notify(job, on_progress)

            logger.info(
                "Job %s done: %d frames, %d vehicles, avg=%.1f max=%.1f km/h → %s",
                job.job_id,
                frame_idx,
                len(seen_ids),
                job.avg_speed_kmh or 0.0,
                job.max_speed_kmh or 0.0,
                job.output_path.name,
            )
            return job.output_path

        except Exception as exc:
            job.status = JobStatus.FAILED
            job.stage = ProcessingStage.FAILED
            job.error = str(exc)
            job.message = f"Processing failed: {exc}"
            job.finished_at = time.time()
            if job.started_at is not None:
                job.processing_time_sec = time.perf_counter() - job.started_at
            logger.error(
                "Job %s failed: %s\n%s",
                job.job_id,
                exc,
                traceback.format_exc(),
            )
            self._notify(job, on_progress)
            if job.output_path.exists():
                try:
                    job.output_path.unlink()
                except OSError:
                    pass
            if isinstance(exc, (VideoError, ProcessingError)):
                raise
            raise ProcessingError(str(exc)) from exc

        finally:
            if capture_ref is not None:
                capture_ref.release()
            if writer_ref is not None:
                writer_ref.release()

    @staticmethod
    def _summarize_track_speeds(
        track_samples: Dict[int, List[float]],
        min_samples: int = 3,
    ) -> List[float]:
        """Compute one representative median speed per sufficiently tracked vehicle."""
        mature = [
            float(median(samples))
            for samples in track_samples.values()
            if len(samples) >= min_samples
        ]
        if mature:
            return mature
        return [
            float(median(samples))
            for samples in track_samples.values()
            if samples
        ]

    @staticmethod
    def _set_stage(
        job: ProcessingJob,
        stage: ProcessingStage,
        message: str,
        progress: Optional[float] = None,
    ) -> None:
        job.stage = stage
        job.message = message
        if progress is not None:
            job.progress = progress

    @staticmethod
    def _update_loop_stage(job: ProcessingJob, ratio: float) -> None:
        """Map frame progress to a readable pipeline stage for the UI."""
        if ratio < 0.35:
            job.stage = ProcessingStage.DETECTING
        elif ratio < 0.60:
            job.stage = ProcessingStage.TRACKING
        elif ratio < 0.85:
            job.stage = ProcessingStage.ESTIMATING
        else:
            job.stage = ProcessingStage.RENDERING
        job.message = STAGE_LABELS[job.stage]

    @staticmethod
    def _notify(
        job: ProcessingJob, callback: Optional[ProgressCallback]
    ) -> None:
        if callback is not None:
            try:
                callback(job)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Progress callback error: %s", exc)
