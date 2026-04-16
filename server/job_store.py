from __future__ import annotations

import json
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class JobStore:
    def __init__(self, storage_root: Path) -> None:
        self.storage_root = Path(storage_root).expanduser().resolve()
        self.jobs_root = self.storage_root / "jobs"
        self._lock = threading.RLock()
        self.jobs_root.mkdir(parents=True, exist_ok=True)

    def generate_job_id(self) -> str:
        return uuid.uuid4().hex

    def prepare_job_dir(self, job_id: str) -> Path:
        job_dir = self.jobs_root / job_id
        (job_dir / "input").mkdir(parents=True, exist_ok=True)
        return job_dir

    def job_dir(self, job_id: str) -> Path:
        return self.jobs_root / job_id

    def job_json_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "job.json"

    def create_job(
        self,
        *,
        job_id: str,
        input_filename: str,
        input_relative_path: str,
        options: dict[str, Any],
    ) -> dict[str, Any]:
        job = {
            "job_id": job_id,
            "job_type": "punch-beat",
            "status": "queued",
            "current_stage": "upload_received",
            "created_at": _utc_now(),
            "started_at": None,
            "finished_at": None,
            "input_filename": input_filename,
            "input_relative_path": input_relative_path,
            "options": options,
            "summary": None,
            "artifacts": {},
            "error_message": None,
            "failed_stage": None,
        }
        with self._lock:
            self._write_job(job)
        return job

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs: list[dict[str, Any]] = []
            for job_json_path in sorted(self.jobs_root.glob("*/job.json")):
                try:
                    jobs.append(json.loads(job_json_path.read_text(encoding="utf-8")))
                except json.JSONDecodeError:
                    continue
            jobs.sort(key=lambda job: str(job.get("created_at", "")), reverse=True)
            return jobs

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        path = self.job_json_path(job_id)
        if not path.exists():
            return None
        with self._lock:
            return json.loads(path.read_text(encoding="utf-8"))

    def mark_job_running(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._require_job(job_id)
            job["status"] = "running"
            job["started_at"] = _utc_now()
            self._write_job(job)
            return job

    def update_stage(self, job_id: str, stage_name: str) -> dict[str, Any]:
        with self._lock:
            job = self._require_job(job_id)
            job["current_stage"] = stage_name
            self._write_job(job)
            return job

    def mark_job_completed(
        self,
        job_id: str,
        *,
        summary: dict[str, Any],
        artifacts: dict[str, Any],
    ) -> dict[str, Any]:
        with self._lock:
            job = self._require_job(job_id)
            job["status"] = "completed"
            job["current_stage"] = "completed"
            job["finished_at"] = _utc_now()
            job["summary"] = summary
            job["artifacts"] = artifacts
            job["error_message"] = None
            job["failed_stage"] = None
            self._write_job(job)
            return job

    def mark_job_failed(
        self,
        job_id: str,
        *,
        error_message: str,
        failed_stage: str | None,
    ) -> dict[str, Any]:
        with self._lock:
            job = self._require_job(job_id)
            job["status"] = "failed"
            job["finished_at"] = _utc_now()
            job["error_message"] = error_message
            job["failed_stage"] = failed_stage
            self._write_job(job)
            return job

    def abort_unfinished_jobs(self, *, reason: str) -> None:
        with self._lock:
            for job in self.list_jobs():
                if job.get("status") not in {"queued", "running"}:
                    continue
                job["status"] = "failed"
                job["finished_at"] = _utc_now()
                job["error_message"] = reason
                job["failed_stage"] = str(job.get("current_stage"))
                self._write_job(job)

    def _require_job(self, job_id: str) -> dict[str, Any]:
        job = self.get_job(job_id)
        if job is None:
            raise FileNotFoundError(f"Job was not found: {job_id}")
        return job

    def _write_job(self, job: dict[str, Any]) -> None:
        path = self.job_json_path(str(job["job_id"]))
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file_handle:
            json.dump(job, file_handle, indent=2, ensure_ascii=True)


def _utc_now() -> str:
    return datetime.now(tz=UTC).isoformat()
