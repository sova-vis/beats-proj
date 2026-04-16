from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterable

from config import AppConfig, SUPPORTED_INPUT_EXTENSIONS


@dataclass(frozen=True)
class PreparedMedia:
    input_path: Path
    source_id: str
    source_kind: str
    normalized_audio_path: Path | None
    metadata_json_path: Path
    beats_json_path: Path
    pose_summary_json_path: Path
    pose_frames_jsonl_path: Path
    pose_punches_json_path: Path
    pose_punch_states_jsonl_path: Path
    pose_punch_frames_dir: Path
    pose_annotated_video_path: Path
    pose_eval_json_path: Path
    pose_eval_matches_csv_path: Path
    metadata: dict[str, object]


def ensure_output_directories(config: AppConfig) -> None:
    config.output_root.mkdir(parents=True, exist_ok=True)
    config.metadata_dir.mkdir(parents=True, exist_ok=True)
    config.extracted_audio_dir.mkdir(parents=True, exist_ok=True)
    config.beats_dir.mkdir(parents=True, exist_ok=True)
    config.pose_dir.mkdir(parents=True, exist_ok=True)
    config.pose_summary_dir.mkdir(parents=True, exist_ok=True)
    config.pose_frames_dir.mkdir(parents=True, exist_ok=True)
    config.pose_punches_dir.mkdir(parents=True, exist_ok=True)
    config.pose_punch_states_dir.mkdir(parents=True, exist_ok=True)
    config.pose_punch_frames_dir.mkdir(parents=True, exist_ok=True)
    config.pose_annotated_videos_dir.mkdir(parents=True, exist_ok=True)
    config.pose_eval_dir.mkdir(parents=True, exist_ok=True)
    config.final_dir.mkdir(parents=True, exist_ok=True)
    config.models_dir.mkdir(parents=True, exist_ok=True)


def collect_input_files(raw_inputs: Iterable[str], recursive: bool = False) -> list[Path]:
    discovered: list[Path] = []

    for raw_input in raw_inputs:
        path = Path(raw_input).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Input path does not exist: {path}")

        if path.is_file():
            if path.suffix.lower() in SUPPORTED_INPUT_EXTENSIONS:
                discovered.append(path)
            continue

        iterator = path.rglob("*") if recursive else path.glob("*")
        for candidate in iterator:
            if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_INPUT_EXTENSIONS:
                discovered.append(candidate.resolve())

    unique_paths = sorted(set(discovered))
    if not unique_paths:
        raise FileNotFoundError("No supported audio/video files were found in the provided inputs.")

    return unique_paths


def prepare_media(input_path: Path, config: AppConfig, extract_normalized_audio: bool = True) -> PreparedMedia:
    ensure_output_directories(config)

    if input_path.suffix.lower() not in SUPPORTED_INPUT_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {input_path.suffix}")

    original_probe = probe_media(input_path, config)
    source_kind = _detect_source_kind(original_probe)
    content_hash = _compute_sha256(input_path)
    source_id = f"{_sanitize_name(input_path.stem)}_{content_hash[:10]}"

    generated_paths = _build_generated_paths(source_id, config)

    resolved_normalized_audio_path: Path | None = None
    normalized_audio_probe: dict[str, object] | None = None
    if extract_normalized_audio:
        extract_audio_to_wav(input_path, generated_paths["normalized_audio_path"], config)
        resolved_normalized_audio_path = generated_paths["normalized_audio_path"]
        normalized_audio_probe = probe_media(generated_paths["normalized_audio_path"], config)

    metadata = {
        "schema_version": 1,
        "generated_at": _utc_now(),
        "input": _build_input_section(input_path, source_kind, content_hash),
        "processing": {
            "source_id": source_id,
            "normalized_audio_path": str(resolved_normalized_audio_path) if resolved_normalized_audio_path else None,
            "metadata_json_path": str(generated_paths["metadata_json_path"]),
            "beats_json_path": str(generated_paths["beats_json_path"]),
            "pose_summary_json_path": str(generated_paths["pose_summary_json_path"]),
            "pose_frames_jsonl_path": str(generated_paths["pose_frames_jsonl_path"]),
            "pose_punches_json_path": str(generated_paths["pose_punches_json_path"]),
            "pose_punch_states_jsonl_path": str(generated_paths["pose_punch_states_jsonl_path"]),
            "pose_punch_frames_dir": str(generated_paths["pose_punch_frames_dir"]),
            "pose_annotated_video_path": str(generated_paths["pose_annotated_video_path"]),
            "pose_eval_json_path": str(generated_paths["pose_eval_json_path"]),
            "pose_eval_matches_csv_path": str(generated_paths["pose_eval_matches_csv_path"]),
            "normalization": (
                {
                    "sample_rate_hz": config.detector.target_sample_rate,
                    "channels": config.detector.target_channels,
                    "codec": "pcm_s16le",
                }
                if extract_normalized_audio
                else None
            ),
            "config_snapshot": config.to_dict(),
        },
        "probe": {
            "input_summary": _summarize_probe(original_probe),
            "normalized_audio_summary": _summarize_probe(normalized_audio_probe) if normalized_audio_probe else None,
            "input_full": original_probe,
            "normalized_audio_full": normalized_audio_probe,
        },
    }
    write_json(generated_paths["metadata_json_path"], metadata)

    return PreparedMedia(
        input_path=input_path,
        source_id=source_id,
        source_kind=source_kind,
        normalized_audio_path=resolved_normalized_audio_path,
        metadata_json_path=generated_paths["metadata_json_path"],
        beats_json_path=generated_paths["beats_json_path"],
        pose_summary_json_path=generated_paths["pose_summary_json_path"],
        pose_frames_jsonl_path=generated_paths["pose_frames_jsonl_path"],
        pose_punches_json_path=generated_paths["pose_punches_json_path"],
        pose_punch_states_jsonl_path=generated_paths["pose_punch_states_jsonl_path"],
        pose_punch_frames_dir=generated_paths["pose_punch_frames_dir"],
        pose_annotated_video_path=generated_paths["pose_annotated_video_path"],
        pose_eval_json_path=generated_paths["pose_eval_json_path"],
        pose_eval_matches_csv_path=generated_paths["pose_eval_matches_csv_path"],
        metadata=metadata,
    )


def resolve_prepared_media(input_path: Path, config: AppConfig) -> PreparedMedia:
    ensure_output_directories(config)

    if input_path.suffix.lower() not in SUPPORTED_INPUT_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {input_path.suffix}")

    original_probe = probe_media(input_path, config)
    source_kind = _detect_source_kind(original_probe)
    content_hash = _compute_sha256(input_path)
    source_id = f"{_sanitize_name(input_path.stem)}_{content_hash[:10]}"
    generated_paths = _build_generated_paths(source_id, config)

    metadata: dict[str, object] = {}
    if generated_paths["metadata_json_path"].exists():
        try:
            metadata = json.loads(generated_paths["metadata_json_path"].read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            metadata = {}

    resolved_normalized_audio_path = (
        generated_paths["normalized_audio_path"]
        if generated_paths["normalized_audio_path"].exists()
        else None
    )

    return PreparedMedia(
        input_path=input_path,
        source_id=source_id,
        source_kind=source_kind,
        normalized_audio_path=resolved_normalized_audio_path,
        metadata_json_path=generated_paths["metadata_json_path"],
        beats_json_path=generated_paths["beats_json_path"],
        pose_summary_json_path=generated_paths["pose_summary_json_path"],
        pose_frames_jsonl_path=generated_paths["pose_frames_jsonl_path"],
        pose_punches_json_path=generated_paths["pose_punches_json_path"],
        pose_punch_states_jsonl_path=generated_paths["pose_punch_states_jsonl_path"],
        pose_punch_frames_dir=generated_paths["pose_punch_frames_dir"],
        pose_annotated_video_path=generated_paths["pose_annotated_video_path"],
        pose_eval_json_path=generated_paths["pose_eval_json_path"],
        pose_eval_matches_csv_path=generated_paths["pose_eval_matches_csv_path"],
        metadata=metadata,
    )


def probe_media(path: Path, config: AppConfig) -> dict[str, object]:
    command = [
        config.ffprobe_binary,
        "-v",
        "error",
        "-show_error",
        "-show_format",
        "-show_streams",
        "-show_chapters",
        "-show_programs",
        "-show_private_data",
        "-print_format",
        "json",
        str(path),
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(completed.stdout or "{}")


def extract_audio_to_wav(input_path: Path, output_path: Path, config: AppConfig) -> None:
    if output_path.exists() and not config.overwrite_generated_files:
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        config.ffmpeg_binary,
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        str(config.detector.target_channels),
        "-ar",
        str(config.detector.target_sample_rate),
        "-c:a",
        "pcm_s16le",
        str(output_path),
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        stderr = completed.stderr.strip()
        raise RuntimeError(f"ffmpeg audio extraction failed for {input_path}: {stderr}")


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file_handle:
        json.dump(payload, file_handle, indent=2, ensure_ascii=True)


def write_jsonl(path: Path, rows: Iterable[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file_handle:
        for row in rows:
            file_handle.write(json.dumps(row, ensure_ascii=True))
            file_handle.write("\n")


def _build_generated_paths(source_id: str, config: AppConfig) -> dict[str, Path]:
    return {
        "normalized_audio_path": config.extracted_audio_dir / f"{source_id}.wav",
        "metadata_json_path": config.metadata_dir / f"{source_id}.metadata.json",
        "beats_json_path": config.beats_dir / f"{source_id}.beats.json",
        "pose_summary_json_path": config.pose_summary_dir / f"{source_id}.pose.summary.json",
        "pose_frames_jsonl_path": config.pose_frames_dir / f"{source_id}.pose.frames.jsonl",
        "pose_punches_json_path": config.pose_punches_dir / f"{source_id}.pose.punches.json",
        "pose_punch_states_jsonl_path": config.pose_punch_states_dir / f"{source_id}.pose.punch_states.jsonl",
        "pose_punch_frames_dir": config.pose_punch_frames_dir / source_id,
        "pose_annotated_video_path": config.pose_annotated_videos_dir / f"{source_id}.annotated.mp4",
        "pose_eval_json_path": config.pose_eval_dir / f"{source_id}.pose.eval.json",
        "pose_eval_matches_csv_path": config.pose_eval_dir / f"{source_id}.pose.matches.csv",
    }


def _build_input_section(input_path: Path, source_kind: str, content_hash: str) -> dict[str, object]:
    stats = input_path.stat()
    return {
        "absolute_path": str(input_path),
        "file_name": input_path.name,
        "stem": input_path.stem,
        "extension": input_path.suffix.lower(),
        "size_bytes": stats.st_size,
        "sha256": content_hash,
        "created_at": datetime.fromtimestamp(stats.st_ctime, tz=UTC).isoformat(),
        "modified_at": datetime.fromtimestamp(stats.st_mtime, tz=UTC).isoformat(),
        "source_kind": source_kind,
    }


def _detect_source_kind(probe: dict[str, object]) -> str:
    streams = probe.get("streams", [])
    audio_streams = [stream for stream in streams if stream.get("codec_type") == "audio"]
    video_streams = [stream for stream in streams if stream.get("codec_type") == "video"]

    if video_streams and audio_streams:
        return "video_with_audio"
    if video_streams:
        return "video"
    if audio_streams:
        return "audio"
    raise ValueError("The provided file does not contain a detectable audio or video stream.")


def _summarize_probe(probe: dict[str, object]) -> dict[str, object]:
    format_section = probe.get("format", {})
    streams = probe.get("streams", [])
    audio_stream = next((stream for stream in streams if stream.get("codec_type") == "audio"), None)
    video_stream = next((stream for stream in streams if stream.get("codec_type") == "video"), None)

    summary: dict[str, object] = {
        "format_name": format_section.get("format_name"),
        "format_long_name": format_section.get("format_long_name"),
        "duration_seconds": _maybe_float(format_section.get("duration")),
        "size_bytes": _maybe_int(format_section.get("size")),
        "bit_rate": _maybe_int(format_section.get("bit_rate")),
        "audio_stream_count": sum(stream.get("codec_type") == "audio" for stream in streams),
        "video_stream_count": sum(stream.get("codec_type") == "video" for stream in streams),
        "tags": format_section.get("tags", {}),
    }

    if audio_stream:
        summary["audio"] = {
            "codec_name": audio_stream.get("codec_name"),
            "codec_long_name": audio_stream.get("codec_long_name"),
            "sample_rate_hz": _maybe_int(audio_stream.get("sample_rate")),
            "channels": audio_stream.get("channels"),
            "channel_layout": audio_stream.get("channel_layout"),
            "bit_rate": _maybe_int(audio_stream.get("bit_rate")),
            "duration_seconds": _maybe_float(audio_stream.get("duration")),
        }

    if video_stream:
        summary["video"] = {
            "codec_name": video_stream.get("codec_name"),
            "codec_long_name": video_stream.get("codec_long_name"),
            "width": video_stream.get("width"),
            "height": video_stream.get("height"),
            "avg_frame_rate": video_stream.get("avg_frame_rate"),
            "duration_seconds": _maybe_float(video_stream.get("duration")),
        }

    return summary


def _compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sanitize_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return cleaned.strip("._") or "input"


def _maybe_float(value: object) -> float | None:
    if value in (None, ""):
        return None
    return float(value)


def _maybe_int(value: object) -> int | None:
    if value in (None, ""):
        return None
    return int(value)


def _utc_now() -> str:
    return datetime.now(tz=UTC).isoformat()
