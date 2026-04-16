from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from pipeline_service import run_punch_beat_pipeline


_ARTIFACT_MEDIA_TYPES = {
    "metadata_json": "application/json",
    "beats_json": "application/json",
    "pose_summary_json": "application/json",
    "pose_frames_jsonl": "application/x-ndjson",
    "pose_punches_json": "application/json",
    "pose_punch_states_jsonl": "application/x-ndjson",
    "final_comparison_json": "application/json",
    "final_video_mp4": "video/mp4",
}


def execute_punch_beat_job(
    *,
    job_root: Path,
    input_path: Path,
    options: dict[str, Any],
    stage_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    output_root = job_root / "output"
    pipeline_result = run_punch_beat_pipeline(
        input_video_path=input_path,
        output_root=output_root,
        windows=list(options.get("window_inputs", [])),
        perfect_window_seconds=_optional_float(options.get("perfect_window_seconds")),
        good_window_seconds=_optional_float(options.get("good_window_seconds")),
        stage_callback=stage_callback,
    )
    return {
        "summary": _build_job_summary(pipeline_result),
        "artifacts": _build_artifacts(job_root=job_root, artifact_paths=pipeline_result["artifacts"]),
        "pipeline_result": pipeline_result,
    }


def _build_job_summary(pipeline_result: dict[str, Any]) -> dict[str, Any]:
    return {
        "beat_count": int(pipeline_result["beat_count"]),
        "punch_count": int(pipeline_result["punch_count"]),
        "compared_punch_count": int(pipeline_result["compared_punch_count"]),
        "perfect_count": int(pipeline_result["perfect_count"]),
        "good_count": int(pipeline_result["good_count"]),
        "miss_count": int(pipeline_result["miss_count"]),
        "final_score_fraction": str(pipeline_result["final_score_fraction"]),
        "final_score_ratio": pipeline_result["final_score_ratio"],
        "comparison_window_count": int(pipeline_result["comparison_window_count"]),
        "rendered_frame_count": int(pipeline_result["rendered_frame_count"]),
        "endcard_frame_count": int(pipeline_result.get("endcard_frame_count", 0)),
        "audio_mux_succeeded": bool(pipeline_result["audio_mux_succeeded"]),
        "windows": pipeline_result["windows"],
        "perfect_window_seconds": float(pipeline_result["punch_beat_config"]["perfect_window_seconds"]),
        "good_window_seconds": float(pipeline_result["punch_beat_config"]["good_window_seconds"]),
    }


def _build_artifacts(job_root: Path, artifact_paths: dict[str, str]) -> dict[str, dict[str, str]]:
    artifacts: dict[str, dict[str, str]] = {}
    resolved_job_root = job_root.expanduser().resolve()
    for artifact_name, artifact_path in artifact_paths.items():
        path = Path(artifact_path).expanduser().resolve()
        relative_path = path.relative_to(resolved_job_root)
        artifacts[artifact_name] = {
            "artifact_name": artifact_name,
            "relative_path": str(relative_path),
            "filename": path.name,
            "media_type": _ARTIFACT_MEDIA_TYPES[artifact_name],
        }
    return artifacts


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    return float(value)
