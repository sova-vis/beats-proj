from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


JobStatus = Literal["queued", "running", "completed", "failed"]
JobStage = Literal[
    "upload_received",
    "beat_detection",
    "pose_detection",
    "punch_detection",
    "comparison",
    "final_render",
    "completed",
]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    worker_running: bool
    max_concurrent_jobs: int
    queued_job_count: int
    running_job_id: str | None = None


class WindowResponse(BaseModel):
    index: int
    start_time_seconds: float
    start_timestamp: str
    end_time_seconds: float
    end_timestamp: str
    duration_seconds: float


class JobOptionsResponse(BaseModel):
    window_inputs: list[str] = Field(default_factory=list)
    normalized_windows: list[WindowResponse] = Field(default_factory=list)
    perfect_window_seconds: float
    good_window_seconds: float


class ArtifactResponse(BaseModel):
    artifact_name: str
    filename: str
    media_type: str
    download_url: str


class JobProcessingSummaryResponse(BaseModel):
    beat_count: int | None = None
    punch_count: int | None = None
    compared_punch_count: int | None = None
    perfect_count: int | None = None
    good_count: int | None = None
    miss_count: int | None = None
    final_score_fraction: str | None = None
    final_score_ratio: float | None = None
    comparison_window_count: int | None = None
    rendered_frame_count: int | None = None
    endcard_frame_count: int | None = None
    audio_mux_succeeded: bool | None = None


class CreatePunchBeatJobResponse(BaseModel):
    job_id: str
    job_type: Literal["punch-beat"] = "punch-beat"
    status: JobStatus
    current_stage: JobStage
    input_filename: str
    options: JobOptionsResponse


class JobListItemResponse(BaseModel):
    job_id: str
    job_type: Literal["punch-beat"] = "punch-beat"
    status: JobStatus
    current_stage: str
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    input_filename: str
    final_score_fraction: str | None = None
    final_score_ratio: float | None = None
    error_message: str | None = None


class JobDetailResponse(BaseModel):
    job_id: str
    job_type: Literal["punch-beat"] = "punch-beat"
    status: JobStatus
    current_stage: str
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    input_filename: str
    options: JobOptionsResponse
    summary: JobProcessingSummaryResponse | None = None
    artifacts: dict[str, ArtifactResponse] = Field(default_factory=dict)
    error_message: str | None = None
    failed_stage: str | None = None
