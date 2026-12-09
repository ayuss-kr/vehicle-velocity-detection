"""
Lightweight in-memory job store for asynchronous video processing.
"""

from __future__ import annotations

import threading
import time
from typing import Dict, Optional

import config
from services.video_processor import ProcessingJob
from utils.logger import logger


class JobStore:
    """Thread-safe dictionary of processing jobs with optional TTL cleanup."""

    def __init__(self) -> None:
        self._jobs: Dict[str, ProcessingJob] = {}
        self._lock = threading.Lock()

    def add(self, job: ProcessingJob) -> None:
        with self._lock:
            self._jobs[job.job_id] = job
            logger.info("Job registered: %s", job.job_id)

    def get(self, job_id: str) -> Optional[ProcessingJob]:
        with self._lock:
            return self._jobs.get(job_id)

    def update(self, job: ProcessingJob) -> None:
        with self._lock:
            self._jobs[job.job_id] = job

    def remove(self, job_id: str) -> None:
        with self._lock:
            self._jobs.pop(job_id, None)

    def cleanup(self, max_age_hours: Optional[int] = None) -> int:
        """Remove jobs older than the configured TTL. Returns count removed."""
        max_age = (max_age_hours or config.JOB_CLEANUP_HOURS) * 3600
        now = time.time()
        removed = 0
        with self._lock:
            stale = [
                jid
                for jid, job in self._jobs.items()
                if (now - job.created_at) > max_age
            ]
            for jid in stale:
                del self._jobs[jid]
                removed += 1
        if removed:
            logger.info("Cleaned up %d expired jobs.", removed)
        return removed


# Process-wide singleton.
job_store = JobStore()
