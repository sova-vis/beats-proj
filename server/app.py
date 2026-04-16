from __future__ import annotations

import re
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from config import SUPPORTED_VIDEO_EXTENSIONS, build_app_config, build_server_config
from file_processor import probe_media
from punch_beat_analyzer import parse_comparison_windows
from server.job_store import JobStore
from server.models import (
    ArtifactResponse,
    CreatePunchBeatJobResponse,
    HealthResponse,
    JobDetailResponse,
    JobListItemResponse,
    JobOptionsResponse,
    JobProcessingSummaryResponse,
    WindowResponse,
)
from server.runner import JobRunner


@asynccontextmanager
async def lifespan(app: FastAPI):
    server_config = build_server_config()
    job_store = JobStore(server_config.storage_root)
    job_store.abort_unfinished_jobs(reason="Server restarted before job completion.")
    runner = JobRunner(job_store, max_workers=server_config.max_concurrent_jobs)
    runner.start()
    app.state.server_config = server_config
    app.state.job_store = job_store
    app.state.runner = runner
    try:
        yield
    finally:
        runner.stop()


app = FastAPI(title="Punch-Beat Server", version="1.0.0", lifespan=lifespan)

server_config = build_server_config()
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(server_config.cors_allowed_origins),
    allow_origin_regex=server_config.cors_allowed_origin_regex,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    runner: JobRunner = request.app.state.runner
    return HealthResponse(status="ok", **runner.get_health())


@app.post("/api/jobs/punch-beat", response_model=CreatePunchBeatJobResponse, status_code=202)
async def create_punch_beat_job(
    request: Request,
    media_file: UploadFile = File(...),
    window: list[str] = Form(default=[]),
    perfect_window_seconds: float | None = Form(default=None),
    good_window_seconds: float | None = Form(default=None),
) -> CreatePunchBeatJobResponse:
    job_store: JobStore = request.app.state.job_store
    base_app_config = build_app_config()
    resolved_perfect_window_seconds = (
        perfect_window_seconds
        if perfect_window_seconds is not None
        else base_app_config.punch_beat.perfect_window_seconds
    )
    resolved_good_window_seconds = (
        good_window_seconds
        if good_window_seconds is not None
        else base_app_config.punch_beat.good_window_seconds
    )
    if resolved_perfect_window_seconds <= 0:
        raise HTTPException(status_code=400, detail="perfect_window_seconds must be greater than zero.")
    if resolved_good_window_seconds <= 0:
        raise HTTPException(status_code=400, detail="good_window_seconds must be greater than zero.")
    if resolved_good_window_seconds < resolved_perfect_window_seconds:
        raise HTTPException(
            status_code=400,
            detail="good_window_seconds must be greater than or equal to perfect_window_seconds.",
        )

    filename = _sanitize_upload_filename(media_file.filename)
    if not filename:
        raise HTTPException(status_code=400, detail="Uploaded file must include a filename.")
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {suffix}. Punch-beat jobs require a video file.",
        )

    job_id = job_store.generate_job_id()
    job_root = job_store.prepare_job_dir(job_id)
    input_relative_path = Path("input") / filename
    input_path = job_root / input_relative_path

    try:
        await _save_upload(media_file, input_path)
        probe = probe_media(input_path, build_app_config(job_root / "output"))
        duration_seconds = _extract_duration_seconds(probe)
        normalized_windows = parse_comparison_windows(window or None, duration_seconds=duration_seconds)
    except HTTPException:
        shutil.rmtree(job_root, ignore_errors=True)
        raise
    except Exception as exc:  # noqa: BLE001
        shutil.rmtree(job_root, ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    options = {
        "window_inputs": list(window),
        "normalized_windows": normalized_windows,
        "perfect_window_seconds": resolved_perfect_window_seconds,
        "good_window_seconds": resolved_good_window_seconds,
    }
    job_store.create_job(
        job_id=job_id,
        input_filename=filename,
        input_relative_path=str(input_relative_path),
        options=options,
    )

    runner: JobRunner = request.app.state.runner
    runner.submit(job_id)
    return CreatePunchBeatJobResponse(
        job_id=job_id,
        status="queued",
        current_stage="upload_received",
        input_filename=filename,
        options=_options_response(options),
    )


@app.get("/api/jobs", response_model=list[JobListItemResponse])
def list_jobs(request: Request) -> list[JobListItemResponse]:
    job_store: JobStore = request.app.state.job_store
    return [_job_to_list_item(job) for job in job_store.list_jobs()]


@app.get("/api/jobs/{job_id}", response_model=JobDetailResponse)
def get_job(job_id: str, request: Request) -> JobDetailResponse:
    job_store: JobStore = request.app.state.job_store
    job = job_store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return _job_to_detail(job=job, request=request)


@app.get("/api/jobs/{job_id}/artifacts", response_model=dict[str, ArtifactResponse])
def list_artifacts(job_id: str, request: Request) -> dict[str, ArtifactResponse]:
    job_store: JobStore = request.app.state.job_store
    job = job_store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return {
        artifact_name: _artifact_to_response(job_id=job_id, artifact=artifact, request=request)
        for artifact_name, artifact in dict(job.get("artifacts", {})).items()
    }


@app.get("/api/jobs/{job_id}/artifacts/{artifact_name}", name="download_artifact")
def download_artifact(job_id: str, artifact_name: str, request: Request) -> FileResponse:
    job_store: JobStore = request.app.state.job_store
    job = job_store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

    artifact = dict(job.get("artifacts", {})).get(artifact_name)
    if artifact is None:
        raise HTTPException(status_code=404, detail=f"Artifact not found: {artifact_name}")

    artifact_path = job_store.job_dir(job_id) / str(artifact["relative_path"])
    if not artifact_path.exists():
        raise HTTPException(status_code=404, detail=f"Artifact file missing on disk: {artifact_name}")

    return FileResponse(
        path=artifact_path,
        media_type=str(artifact["media_type"]),
        filename=str(artifact["filename"]),
    )


def _job_to_list_item(job: dict[str, Any]) -> JobListItemResponse:
    summary = job.get("summary") or {}
    return JobListItemResponse(
        job_id=str(job["job_id"]),
        status=str(job["status"]),
        current_stage=str(job["current_stage"]),
        created_at=str(job["created_at"]),
        started_at=_optional_string(job.get("started_at")),
        finished_at=_optional_string(job.get("finished_at")),
        input_filename=str(job["input_filename"]),
        final_score_fraction=_optional_string(summary.get("final_score_fraction")),
        final_score_ratio=_optional_float(summary.get("final_score_ratio")),
        error_message=_optional_string(job.get("error_message")),
    )


def _job_to_detail(job: dict[str, Any], request: Request) -> JobDetailResponse:
    summary = job.get("summary") or {}
    artifacts = {
        artifact_name: _artifact_to_response(job_id=str(job["job_id"]), artifact=artifact, request=request)
        for artifact_name, artifact in dict(job.get("artifacts", {})).items()
    }
    return JobDetailResponse(
        job_id=str(job["job_id"]),
        status=str(job["status"]),
        current_stage=str(job["current_stage"]),
        created_at=str(job["created_at"]),
        started_at=_optional_string(job.get("started_at")),
        finished_at=_optional_string(job.get("finished_at")),
        input_filename=str(job["input_filename"]),
        options=_options_response(dict(job["options"])),
        summary=JobProcessingSummaryResponse(
            beat_count=_optional_int(summary.get("beat_count")),
            punch_count=_optional_int(summary.get("punch_count")),
            compared_punch_count=_optional_int(summary.get("compared_punch_count")),
            perfect_count=_optional_int(summary.get("perfect_count")),
            good_count=_optional_int(summary.get("good_count")),
            miss_count=_optional_int(summary.get("miss_count")),
            final_score_fraction=_optional_string(summary.get("final_score_fraction")),
            final_score_ratio=_optional_float(summary.get("final_score_ratio")),
            comparison_window_count=_optional_int(summary.get("comparison_window_count")),
            rendered_frame_count=_optional_int(summary.get("rendered_frame_count")),
            endcard_frame_count=_optional_int(summary.get("endcard_frame_count")),
            audio_mux_succeeded=_optional_bool(summary.get("audio_mux_succeeded")),
        ) if summary else None,
        artifacts=artifacts,
        error_message=_optional_string(job.get("error_message")),
        failed_stage=_optional_string(job.get("failed_stage")),
    )


def _artifact_to_response(job_id: str, artifact: dict[str, Any], request: Request) -> ArtifactResponse:
    download_url = str(
        request.url_for(
            "download_artifact",
            job_id=job_id,
            artifact_name=str(artifact["artifact_name"]),
        )
    )
    return ArtifactResponse(
        artifact_name=str(artifact["artifact_name"]),
        filename=str(artifact["filename"]),
        media_type=str(artifact["media_type"]),
        download_url=download_url,
    )


def _options_response(options: dict[str, Any]) -> JobOptionsResponse:
    normalized_windows = [
        WindowResponse(
            index=int(window["index"]),
            start_time_seconds=float(window["start_time_seconds"]),
            start_timestamp=str(window["start_timestamp"]),
            end_time_seconds=float(window["end_time_seconds"]),
            end_timestamp=str(window["end_timestamp"]),
            duration_seconds=float(window["duration_seconds"]),
        )
        for window in list(options.get("normalized_windows", []))
    ]
    return JobOptionsResponse(
        window_inputs=[str(window) for window in list(options.get("window_inputs", []))],
        normalized_windows=normalized_windows,
        perfect_window_seconds=float(options["perfect_window_seconds"]),
        good_window_seconds=float(options["good_window_seconds"]),
    )


async def _save_upload(media_file: UploadFile, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as file_handle:
        while True:
            chunk = await media_file.read(1024 * 1024)
            if not chunk:
                break
            file_handle.write(chunk)
    await media_file.close()


def _extract_duration_seconds(probe: dict[str, Any]) -> float:
    streams = list(probe.get("streams", []))
    if not any(stream.get("codec_type") == "video" for stream in streams):
        raise HTTPException(status_code=400, detail="Uploaded file does not contain a video stream.")

    format_section = probe.get("format", {})
    duration = _optional_float(format_section.get("duration"))
    if duration is None:
        for stream in streams:
            if stream.get("codec_type") != "video":
                continue
            duration = _optional_float(stream.get("duration"))
            if duration is not None:
                break
    if duration is None or duration <= 0:
        raise HTTPException(status_code=400, detail="Unable to determine uploaded video duration.")
    return duration


def _sanitize_upload_filename(filename: str | None) -> str:
    if not filename:
        return ""
    name = Path(filename).name
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-")
    return sanitized or ""


def _optional_string(value: object) -> str | None:
    if value is None:
        return None
    return str(value)


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    return float(value)


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    return int(value)


def _optional_bool(value: object) -> bool | None:
    if value is None:
        return None
    return bool(value)
