from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from beat_detector import detect_beats, estimate_bpm
from config import SUPPORTED_VIDEO_EXTENSIONS, AppConfig, build_app_config, get_detector_config_for_bpm
from file_processor import prepare_media, write_json, write_jsonl
from pose_annotator import DEFAULT_DISCLAIMER_LINES, DEFAULT_DISCLAIMER_SECONDS, render_punch_beat_video
from pose_detector import PoseDetectionConfig, detect_video_pose
from punch_beat_analyzer import analyze_punch_beat_alignment, parse_comparison_windows
from punch_logic import PunchLogicConfig, detect_punches


def run_punch_beat_pipeline(
    input_video_path: Path,
    output_root: Path,
    *,
    windows: list[str] | None = None,
    perfect_window_seconds: float | None = None,
    good_window_seconds: float | None = None,
    pose_model_path: Path | None = None,
    stage_callback: Callable[[str], None] | None = None,
) -> dict[str, object]:
    resolved_input_path = Path(input_video_path).expanduser().resolve()
    if resolved_input_path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        raise ValueError(f"Punch-beat processing only supports video inputs: {resolved_input_path}")

    app_config = build_app_config(Path(output_root).expanduser().resolve())
    app_config = _apply_punch_beat_overrides(
        app_config=app_config,
        perfect_window_seconds=perfect_window_seconds,
        good_window_seconds=good_window_seconds,
    )

    resolved_pose_model_path = (
        Path(pose_model_path).expanduser().resolve()
        if pose_model_path is not None
        else app_config.default_pose_model_path
    )
    pose_config = PoseDetectionConfig(model_asset_path=resolved_pose_model_path)
    punch_config = PunchLogicConfig()

    prepared_media = prepare_media(resolved_input_path, app_config, extract_normalized_audio=True)
    if prepared_media.normalized_audio_path is None:
        raise RuntimeError("Normalized audio extraction was not produced for beat detection.")

    _notify_stage(stage_callback, "beat_detection")
    estimated_bpm_for_preset = estimate_bpm(prepared_media.normalized_audio_path, app_config.detector)
    detector_config, preset = get_detector_config_for_bpm(estimated_bpm_for_preset)
    beat_payload = detect_beats(prepared_media.normalized_audio_path, detector_config, estimated_bpm_for_preset)
    beat_payload.setdefault("diagnostics", {})
    beat_payload["diagnostics"]["estimated_bpm_for_preset"] = (
        round(float(estimated_bpm_for_preset), 3) if estimated_bpm_for_preset is not None else None
    )
    beat_payload["diagnostics"]["preset"] = preset
    beat_payload["input_reference"] = {
        "source_id": prepared_media.source_id,
        "source_kind": prepared_media.source_kind,
        "original_input_path": str(prepared_media.input_path),
        "metadata_json_path": str(prepared_media.metadata_json_path),
        "beats_json_path": str(prepared_media.beats_json_path),
    }
    beat_payload["generated_at"] = datetime.now(tz=UTC).isoformat()
    write_json(prepared_media.beats_json_path, beat_payload)

    input_reference = {
        "source_id": prepared_media.source_id,
        "source_kind": prepared_media.source_kind,
        "original_input_path": str(prepared_media.input_path),
        "metadata_json_path": str(prepared_media.metadata_json_path),
        "beats_json_path": str(prepared_media.beats_json_path),
        "pose_summary_json_path": str(prepared_media.pose_summary_json_path),
        "pose_frames_jsonl_path": str(prepared_media.pose_frames_jsonl_path),
        "pose_punches_json_path": str(prepared_media.pose_punches_json_path),
        "pose_punch_states_jsonl_path": str(prepared_media.pose_punch_states_jsonl_path),
    }

    _notify_stage(stage_callback, "pose_detection")
    pose_payload = detect_video_pose(prepared_media.input_path, pose_config)
    pose_payload["input_reference"] = input_reference

    _notify_stage(stage_callback, "punch_detection")
    punch_payload = detect_punches(pose_payload, punch_config)

    pose_summary_payload = {key: value for key, value in pose_payload.items() if key != "frames"}
    punch_summary_payload = {key: value for key, value in punch_payload.items() if key != "frame_states"}
    write_json(prepared_media.pose_summary_json_path, pose_summary_payload)
    write_jsonl(prepared_media.pose_frames_jsonl_path, pose_payload["frames"])
    write_json(prepared_media.pose_punches_json_path, punch_summary_payload)
    write_jsonl(prepared_media.pose_punch_states_jsonl_path, punch_payload["frame_states"])

    video_duration_seconds = float(pose_payload["video"]["duration_seconds"])
    normalized_windows = parse_comparison_windows(windows, duration_seconds=video_duration_seconds)

    _notify_stage(stage_callback, "comparison")
    comparison_payload = analyze_punch_beat_alignment(
        beat_payload=beat_payload,
        punch_payload=punch_payload,
        windows=normalized_windows,
        config=app_config.punch_beat,
    )

    timestamp_token = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%S")
    final_video_path, final_json_path = build_final_output_paths(
        input_path=prepared_media.input_path,
        timestamp_token=timestamp_token,
        final_dir=app_config.final_dir,
    )
    if isinstance(comparison_payload.get("input_reference"), dict):
        comparison_payload["input_reference"] = {
            **comparison_payload["input_reference"],
            "final_video_path": str(final_video_path),
            "final_json_path": str(final_json_path),
        }
    write_json(final_json_path, comparison_payload)

    _notify_stage(stage_callback, "final_render")
    disclaimer_seconds = DEFAULT_DISCLAIMER_SECONDS
    disclaimer_lines = list(DEFAULT_DISCLAIMER_LINES)
    render_result = render_punch_beat_video(
        video_path=prepared_media.input_path,
        beat_json_path=prepared_media.beats_json_path,
        pose_frames_jsonl_path=prepared_media.pose_frames_jsonl_path,
        punch_json_path=prepared_media.pose_punches_json_path,
        comparison_payload=comparison_payload,
        output_path=final_video_path,
        ffmpeg_binary=app_config.ffmpeg_binary,
        disclaimer_seconds=disclaimer_seconds,
        disclaimer_lines=disclaimer_lines,
    )

    beat_count = int(beat_payload["summary"]["beat_count"])
    punch_count = int(punch_payload["summary"]["punch_count"])
    compared_punch_count = int(comparison_payload["summary"]["total_punch_count"])
    perfect_count = int(comparison_payload["summary"]["perfect_count"])
    good_count = int(comparison_payload["summary"]["good_count"])
    miss_count = int(comparison_payload["summary"]["miss_count"])

    _notify_stage(stage_callback, "completed")
    return {
        "source_id": prepared_media.source_id,
        "input_file": str(prepared_media.input_path),
        "output_root": str(app_config.output_root),
        "windows": normalized_windows,
        "pose_model_path": str(resolved_pose_model_path),
        "punch_logic_config": punch_config.to_dict(),
        "punch_beat_config": app_config.punch_beat.to_dict(),
        "metadata_json_path": str(prepared_media.metadata_json_path),
        "beats_json_path": str(prepared_media.beats_json_path),
        "pose_summary_json_path": str(prepared_media.pose_summary_json_path),
        "pose_frames_jsonl_path": str(prepared_media.pose_frames_jsonl_path),
        "pose_punches_json_path": str(prepared_media.pose_punches_json_path),
        "pose_punch_states_jsonl_path": str(prepared_media.pose_punch_states_jsonl_path),
        "final_json_path": str(final_json_path),
        "final_video_path": str(final_video_path),
        "beat_count": beat_count,
        "punch_count": punch_count,
        "compared_punch_count": compared_punch_count,
        "perfect_count": perfect_count,
        "good_count": good_count,
        "miss_count": miss_count,
        "final_score_fraction": str(comparison_payload["summary"]["final_score_fraction"]),
        "final_score_ratio": comparison_payload["summary"]["final_score_ratio"],
        "comparison_window_count": int(comparison_payload["summary"]["window_count"]),
        "rendered_frame_count": int(render_result["rendered_frame_count"]),
        "endcard_frame_count": int(render_result.get("endcard_frame_count", 0)),
        "audio_mux_succeeded": bool(render_result["audio_mux_succeeded"]),
        "artifacts": {
            "metadata_json": str(prepared_media.metadata_json_path),
            "beats_json": str(prepared_media.beats_json_path),
            "pose_summary_json": str(prepared_media.pose_summary_json_path),
            "pose_frames_jsonl": str(prepared_media.pose_frames_jsonl_path),
            "pose_punches_json": str(prepared_media.pose_punches_json_path),
            "pose_punch_states_jsonl": str(prepared_media.pose_punch_states_jsonl_path),
            "final_comparison_json": str(final_json_path),
            "final_video_mp4": str(final_video_path),
        },
    }


def build_final_output_paths(input_path: Path, timestamp_token: str, final_dir: Path) -> tuple[Path, Path]:
    sanitized_stem = _sanitize_output_stem(input_path.stem)
    base_name = f"{sanitized_stem}_{timestamp_token}"
    video_path = final_dir / f"{base_name}.mp4"
    json_path = final_dir / f"{base_name}.json"
    suffix = 1
    while video_path.exists() or json_path.exists():
        video_path = final_dir / f"{base_name}_{suffix:02d}.mp4"
        json_path = final_dir / f"{base_name}_{suffix:02d}.json"
        suffix += 1
    return video_path, json_path


def _apply_punch_beat_overrides(
    app_config: AppConfig,
    *,
    perfect_window_seconds: float | None,
    good_window_seconds: float | None,
) -> AppConfig:
    updates: dict[str, float] = {}
    if perfect_window_seconds is not None:
        updates["perfect_window_seconds"] = perfect_window_seconds
    if good_window_seconds is not None:
        updates["good_window_seconds"] = good_window_seconds
    if not updates:
        return app_config
    return replace(app_config, punch_beat=replace(app_config.punch_beat, **updates))


def _notify_stage(
    stage_callback: Callable[[str], None] | None,
    stage_name: str,
) -> None:
    if stage_callback is not None:
        stage_callback(stage_name)


def _sanitize_output_stem(value: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    return sanitized or "video"
