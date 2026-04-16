from __future__ import annotations

import queue
import threading
from pathlib import Path
from typing import Any

from server.job_store import JobStore
from server.service import execute_punch_beat_job


class JobRunner:
    def __init__(self, job_store: JobStore, *, max_workers: int = 1) -> None:
        self.job_store = job_store
        self.max_workers = max_workers
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._worker_loop, name="punch-beat-worker", daemon=True)
        self._running_job_id: str | None = None

    def start(self) -> None:
        if not self._thread.is_alive():
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._queue.put(None)
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)

    def submit(self, job_id: str) -> None:
        self._queue.put(job_id)

    def get_health(self) -> dict[str, Any]:
        with self._lock:
            running_job_id = self._running_job_id
        return {
            "worker_running": self._thread.is_alive() and not self._stop_event.is_set(),
            "max_concurrent_jobs": self.max_workers,
            "queued_job_count": self._queue.qsize(),
            "running_job_id": running_job_id,
        }

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job_id = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if job_id is None:
                self._queue.task_done()
                break

            with self._lock:
                self._running_job_id = job_id

            try:
                job = self.job_store.mark_job_running(job_id)
                job_root = self.job_store.job_dir(job_id)
                input_path = job_root / str(job["input_relative_path"])
                result = execute_punch_beat_job(
                    job_root=job_root,
                    input_path=input_path,
                    options=dict(job["options"]),
                    stage_callback=lambda stage_name, current_job_id=job_id: self.job_store.update_stage(
                        current_job_id,
                        stage_name,
                    ),
                )
                self.job_store.mark_job_completed(
                    job_id,
                    summary=result["summary"],
                    artifacts=result["artifacts"],
                )
            except Exception as exc:  # noqa: BLE001
                failed_stage = None
                existing_job = self.job_store.get_job(job_id)
                if existing_job is not None:
                    failed_stage = str(existing_job.get("current_stage"))
                self.job_store.mark_job_failed(
                    job_id,
                    error_message=str(exc),
                    failed_stage=failed_stage,
                )
            finally:
                with self._lock:
                    self._running_job_id = None
                self._queue.task_done()
