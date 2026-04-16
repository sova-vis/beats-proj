from __future__ import annotations

import csv
import subprocess
from pathlib import Path

import cv2


_FRAME_KIND_FIELDS = {
    "start": ("start_frame", "start_time_seconds", "start_timestamp"),
    "trigger": ("trigger_frame", "trigger_time_seconds", "trigger_timestamp"),
    "peak": ("peak_frame", "peak_time_seconds", "peak_timestamp"),
    "end": ("end_frame", "end_time_seconds", "end_timestamp"),
}


def export_punch_debug_assets(
    video_path: Path,
    punch_payload: dict[str, object],
    output_dir: Path,
    frame_mode: str = "trigger",
    clip_padding_seconds: float = 0.60,
    ffmpeg_binary: str = "ffmpeg",
) -> dict[str, object]:
    punches = _validate_punches(punch_payload)
    output_dir.mkdir(parents=True, exist_ok=True)
    _clear_debug_outputs(output_dir)

    image_export = export_punch_frames(
        video_path=video_path,
        punch_payload=punch_payload,
        output_dir=output_dir,
        frame_mode=frame_mode,
    )
    clip_export = export_punch_clips(
        video_path=video_path,
        punch_payload=punch_payload,
        output_dir=output_dir / "clips",
        clip_padding_seconds=clip_padding_seconds,
        ffmpeg_binary=ffmpeg_binary,
    )
    manifest_path = write_punch_manifest_csv(
        output_dir=output_dir,
        punches=punches,
        image_entries=image_export["images"],
        clip_entries=clip_export["clips"],
    )

    return {
        "video_path": str(video_path),
        "output_dir": str(output_dir),
        "frame_mode": frame_mode,
        "clip_padding_seconds": round(clip_padding_seconds, 6),
        "requested_punch_count": len(punches),
        "exported_image_count": int(image_export["exported_image_count"]),
        "exported_clip_count": int(clip_export["exported_clip_count"]),
        "manifest_path": str(manifest_path),
        "images": image_export["images"],
        "clips": clip_export["clips"],
        "errors": image_export["errors"] + clip_export["errors"],
    }


def export_punch_frames(
    video_path: Path,
    punch_payload: dict[str, object],
    output_dir: Path,
    frame_mode: str = "trigger",
) -> dict[str, object]:
    punches = _validate_punches(punch_payload)
    frame_kinds = _resolve_frame_kinds(frame_mode)
    output_dir.mkdir(parents=True, exist_ok=True)
    _clear_frame_outputs(output_dir)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video for punch frame export: {video_path}")

    frame_cache: dict[int, object] = {}
    exported_images: list[dict[str, object]] = []
    errors: list[dict[str, object]] = []

    try:
        for punch in punches:
            for frame_kind in frame_kinds:
                frame_index, time_seconds, timestamp = _extract_frame_info(punch, frame_kind)
                image = frame_cache.get(frame_index)
                if image is None:
                    image = _read_frame(capture, frame_index)
                    if image is None:
                        errors.append(
                            {
                                "punch_index": int(punch.get("index", 0)),
                                "frame_kind": frame_kind,
                                "frame_index": frame_index,
                                "error": "Unable to read frame from video.",
                            }
                        )
                        continue
                    frame_cache[frame_index] = image

                annotated_image = _annotate_image(
                    image=image,
                    punch=punch,
                    frame_kind=frame_kind,
                    frame_index=frame_index,
                    time_seconds=time_seconds,
                    timestamp=timestamp,
                )
                output_path = output_dir / _build_image_name(
                    punch_index=int(punch.get("index", 0)),
                    side=str(punch.get("side", "unknown")),
                    frame_kind=frame_kind,
                    frame_index=frame_index,
                    time_seconds=time_seconds,
                )
                success = cv2.imwrite(
                    str(output_path),
                    annotated_image,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 95],
                )
                if not success:
                    errors.append(
                        {
                            "punch_index": int(punch.get("index", 0)),
                            "frame_kind": frame_kind,
                            "frame_index": frame_index,
                            "error": f"Failed to write image: {output_path}",
                        }
                    )
                    continue

                exported_images.append(
                    {
                        "punch_index": int(punch.get("index", 0)),
                        "side": str(punch.get("side", "unknown")),
                        "frame_kind": frame_kind,
                        "frame_index": frame_index,
                        "time_seconds": round(time_seconds, 6),
                        "timestamp": timestamp,
                        "image_path": str(output_path),
                    }
                )
    finally:
        capture.release()

    return {
        "video_path": str(video_path),
        "output_dir": str(output_dir),
        "frame_mode": frame_mode,
        "requested_punch_count": len(punches),
        "exported_image_count": len(exported_images),
        "images": exported_images,
        "errors": errors,
    }


def export_punch_clips(
    video_path: Path,
    punch_payload: dict[str, object],
    output_dir: Path,
    clip_padding_seconds: float = 0.60,
    ffmpeg_binary: str = "ffmpeg",
) -> dict[str, object]:
    punches = _validate_punches(punch_payload)
    output_dir.mkdir(parents=True, exist_ok=True)
    _clear_clip_outputs(output_dir)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video for punch clip export: {video_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    capture.release()
    duration_seconds = (frame_count / fps) if fps > 0 and frame_count > 0 else None

    exported_clips: list[dict[str, object]] = []
    errors: list[dict[str, object]] = []

    for punch in punches:
        start_time_seconds = max(0.0, float(punch["start_time_seconds"]) - clip_padding_seconds)
        end_time_seconds = float(punch["end_time_seconds"]) + clip_padding_seconds
        if duration_seconds is not None:
            end_time_seconds = min(duration_seconds, end_time_seconds)
        if end_time_seconds <= start_time_seconds:
            errors.append(
                {
                    "punch_index": int(punch.get("index", 0)),
                    "error": "Calculated clip duration is not positive.",
                }
            )
            continue

        output_path = output_dir / _build_clip_name(
            punch_index=int(punch.get("index", 0)),
            side=str(punch.get("side", "unknown")),
            trigger_time_seconds=float(punch["trigger_time_seconds"]),
        )
        command = [
            ffmpeg_binary,
            "-y",
            "-i",
            str(video_path),
            "-ss",
            f"{start_time_seconds:.6f}",
            "-to",
            f"{end_time_seconds:.6f}",
            "-map",
            "0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            errors.append(
                {
                    "punch_index": int(punch.get("index", 0)),
                    "error": completed.stderr.strip() or "ffmpeg clip export failed.",
                    "output_path": str(output_path),
                }
            )
            continue

        exported_clips.append(
            {
                "punch_index": int(punch.get("index", 0)),
                "side": str(punch.get("side", "unknown")),
                "clip_path": str(output_path),
                "clip_start_time_seconds": round(start_time_seconds, 6),
                "clip_start_timestamp": format_timestamp(start_time_seconds),
                "clip_end_time_seconds": round(end_time_seconds, 6),
                "clip_end_timestamp": format_timestamp(end_time_seconds),
                "clip_duration_seconds": round(end_time_seconds - start_time_seconds, 6),
            }
        )

    return {
        "video_path": str(video_path),
        "output_dir": str(output_dir),
        "clip_padding_seconds": round(clip_padding_seconds, 6),
        "requested_punch_count": len(punches),
        "exported_clip_count": len(exported_clips),
        "clips": exported_clips,
        "errors": errors,
    }


def write_punch_manifest_csv(
    output_dir: Path,
    punches: list[dict[str, object]],
    image_entries: list[dict[str, object]],
    clip_entries: list[dict[str, object]],
) -> Path:
    manifest_path = output_dir / "punch_manifest.csv"
    image_entries_by_punch: dict[int, list[dict[str, object]]] = {}
    for image_entry in image_entries:
        punch_index = int(image_entry["punch_index"])
        image_entries_by_punch.setdefault(punch_index, []).append(image_entry)

    clip_entries_by_punch = {
        int(clip_entry["punch_index"]): clip_entry
        for clip_entry in clip_entries
    }

    fieldnames = [
        "punch_index",
        "side",
        "frame_kind",
        "frame_index",
        "decoder_time_seconds",
        "decoder_timestamp",
        "image_path",
        "clip_path",
        "clip_start_time_seconds",
        "clip_end_time_seconds",
        "trigger_frame",
        "trigger_time_seconds",
        "trigger_timestamp",
        "start_frame",
        "start_time_seconds",
        "end_frame",
        "end_time_seconds",
        "confidence",
        "selection_reason",
    ]

    with manifest_path.open("w", encoding="utf-8", newline="") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=fieldnames)
        writer.writeheader()
        for punch in punches:
            punch_index = int(punch["index"])
            clip_entry = clip_entries_by_punch.get(punch_index)
            rows = image_entries_by_punch.get(punch_index)
            if not rows:
                rows = [
                    {
                        "frame_kind": "",
                        "frame_index": "",
                        "time_seconds": "",
                        "timestamp": "",
                        "image_path": "",
                    }
                ]

            for image_entry in rows:
                writer.writerow(
                    {
                        "punch_index": punch_index,
                        "side": str(punch["side"]),
                        "frame_kind": image_entry["frame_kind"],
                        "frame_index": image_entry["frame_index"],
                        "decoder_time_seconds": image_entry["time_seconds"],
                        "decoder_timestamp": image_entry["timestamp"],
                        "image_path": image_entry["image_path"],
                        "clip_path": "" if clip_entry is None else clip_entry["clip_path"],
                        "clip_start_time_seconds": "" if clip_entry is None else clip_entry["clip_start_time_seconds"],
                        "clip_end_time_seconds": "" if clip_entry is None else clip_entry["clip_end_time_seconds"],
                        "trigger_frame": int(punch["trigger_frame"]),
                        "trigger_time_seconds": float(punch["trigger_time_seconds"]),
                        "trigger_timestamp": str(punch["trigger_timestamp"]),
                        "start_frame": int(punch["start_frame"]),
                        "start_time_seconds": float(punch["start_time_seconds"]),
                        "end_frame": int(punch["end_frame"]),
                        "end_time_seconds": float(punch["end_time_seconds"]),
                        "confidence": float(punch["confidence"]),
                        "selection_reason": str(punch["selection_reason"]),
                    }
                )

    return manifest_path


def _validate_punches(punch_payload: dict[str, object]) -> list[dict[str, object]]:
    punches = punch_payload.get("punches")
    if not isinstance(punches, list):
        raise ValueError("punch_payload must include a 'punches' list.")
    return punches


def _clear_debug_outputs(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _clear_frame_outputs(output_dir)
    _clear_clip_outputs(output_dir / "clips")


def _clear_frame_outputs(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for file_path in output_dir.glob("*.jpg"):
        file_path.unlink(missing_ok=True)
    manifest_path = output_dir / "punch_manifest.csv"
    manifest_path.unlink(missing_ok=True)


def _clear_clip_outputs(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for file_path in output_dir.glob("*.mp4"):
        file_path.unlink(missing_ok=True)


def _resolve_frame_kinds(frame_mode: str) -> tuple[str, ...]:
    if frame_mode == "all":
        return ("start", "trigger", "peak", "end")
    if frame_mode not in _FRAME_KIND_FIELDS:
        raise ValueError(f"Unsupported punch frame mode: {frame_mode}")
    return (frame_mode,)


def _extract_frame_info(punch: dict[str, object], frame_kind: str) -> tuple[int, float, str]:
    frame_field, time_field, timestamp_field = _FRAME_KIND_FIELDS[frame_kind]
    return (
        int(punch[frame_field]),
        float(punch[time_field]),
        str(punch[timestamp_field]),
    )


def _read_frame(capture: cv2.VideoCapture, frame_index: int):
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    success, frame = capture.read()
    if not success:
        return None
    return frame


def _annotate_image(
    image: object,
    punch: dict[str, object],
    frame_kind: str,
    frame_index: int,
    time_seconds: float,
    timestamp: str,
):
    annotated = image.copy()
    text_lines = [
        f"Punch {int(punch.get('index', 0)):03d} | Side: {str(punch.get('side', 'unknown')).upper()} | {frame_kind.upper()}",
        f"Frame: {frame_index}",
        f"Time: {time_seconds:.3f}s | {timestamp}",
        f"Trigger: {int(punch['trigger_frame'])} @ {float(punch['trigger_time_seconds']):.3f}s",
    ]

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.68
    font_thickness = 2
    line_height = 30
    margin = 18
    box_height = margin * 2 + line_height * len(text_lines)
    overlay = annotated.copy()
    cv2.rectangle(
        overlay,
        (12, max(0, annotated.shape[0] - box_height - 12)),
        (annotated.shape[1] - 12, annotated.shape[0] - 12),
        (0, 0, 0),
        thickness=-1,
    )
    annotated = cv2.addWeighted(overlay, 0.55, annotated, 0.45, 0)

    y = annotated.shape[0] - box_height + margin
    for line in text_lines:
        cv2.putText(
            annotated,
            line,
            (24, y),
            font,
            font_scale,
            (255, 255, 255),
            font_thickness,
            lineType=cv2.LINE_AA,
        )
        y += line_height

    return annotated


def _build_image_name(
    punch_index: int,
    side: str,
    frame_kind: str,
    frame_index: int,
    time_seconds: float,
) -> str:
    time_token = f"{time_seconds:.3f}".replace(".", "p")
    return f"punch_{punch_index:03d}_{side}_{frame_kind}_frame_{frame_index:05d}_t_{time_token}s.jpg"


def _build_clip_name(
    punch_index: int,
    side: str,
    trigger_time_seconds: float,
) -> str:
    time_token = f"{trigger_time_seconds:.3f}".replace(".", "p")
    return f"punch_{punch_index:03d}_{side}_clip_t_{time_token}s.mp4"


def format_timestamp(total_seconds: float) -> str:
    total_milliseconds = int(round(total_seconds * 1000))
    hours, remainder = divmod(total_milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, milliseconds = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"
