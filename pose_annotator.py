from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from pose_detector import LANDMARK_NAMES


_LANDMARK_VISIBILITY_THRESHOLD = 0.15
_LANDMARK_PRESENCE_THRESHOLD = 0.15
_PUNCH_BEAT_ENDCARD_SECONDS = 2.0
_POSE_CONNECTION_NAMES = (
    ("nose", "left_eye_inner"),
    ("left_eye_inner", "left_eye"),
    ("left_eye", "left_eye_outer"),
    ("nose", "right_eye_inner"),
    ("right_eye_inner", "right_eye"),
    ("right_eye", "right_eye_outer"),
    ("left_eye_outer", "left_ear"),
    ("right_eye_outer", "right_ear"),
    ("mouth_left", "mouth_right"),
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("left_wrist", "left_thumb"),
    ("left_wrist", "left_index"),
    ("left_wrist", "left_pinky"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("right_wrist", "right_thumb"),
    ("right_wrist", "right_index"),
    ("right_wrist", "right_pinky"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("left_ankle", "left_heel"),
    ("left_ankle", "left_foot_index"),
    ("left_heel", "left_foot_index"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
    ("right_ankle", "right_heel"),
    ("right_ankle", "right_foot_index"),
    ("right_heel", "right_foot_index"),
)
_SCORE_COLORS = {
    "perfect": (0, 215, 255),
    "good": (70, 200, 70),
    "miss": (70, 70, 255),
}
DEFAULT_DISCLAIMER_SECONDS = 5.0
DEFAULT_DISCLAIMER_LINES = (
    "Tracking and scoring are estimates, not exact measurements.",
    "Low light, motion blur, and low-resolution video reduce pose accuracy.",
    "Multiple people in frame can make the tracker switch subjects.",
    "Fast camera motion, zooms, and club/outdoor lighting reduce reliability.",
    "Mixed speech and music can shift beat timing.",
)
DEFAULT_DISCLAIMER_FOOTER = (
    "Best results: bright indoor lighting, one visible subject, and a steady camera."
)


def render_annotated_video(
    video_path: Path,
    beat_json_path: Path,
    pose_frames_jsonl_path: Path,
    punch_json_path: Path,
    output_path: Path,
    ffmpeg_binary: str = "ffmpeg",
) -> dict[str, object]:
    beat_events = _load_beat_events(Path(beat_json_path).expanduser().resolve())
    punch_events = _load_punch_events(Path(punch_json_path).expanduser().resolve())
    pose_frames = _load_pose_frames(Path(pose_frames_jsonl_path).expanduser().resolve())
    disclaimer_seconds = DEFAULT_DISCLAIMER_SECONDS
    disclaimer_lines = list(DEFAULT_DISCLAIMER_LINES)
    return _render_video(
        video_path=Path(video_path).expanduser().resolve(),
        output_path=Path(output_path).expanduser().resolve(),
        beat_events=beat_events,
        punch_events=punch_events,
        pose_frames=pose_frames,
        ffmpeg_binary=ffmpeg_binary,
        score_events=None,
        score_overlay_hold_seconds=None,
        endcard_payload=None,
        mux_shortest=True,
        disclaimer_seconds=disclaimer_seconds,
        disclaimer_lines=disclaimer_lines,
    )


def render_punch_beat_video(
    video_path: Path,
    beat_json_path: Path,
    pose_frames_jsonl_path: Path,
    punch_json_path: Path,
    comparison_payload: dict[str, object],
    output_path: Path,
    ffmpeg_binary: str = "ffmpeg",
    disclaimer_seconds: float | None = None,
    disclaimer_lines: list[str] | None = None,
) -> dict[str, object]:
    beat_events = _load_beat_events(Path(beat_json_path).expanduser().resolve())
    punch_events = _load_punch_events(Path(punch_json_path).expanduser().resolve())
    pose_frames = _load_pose_frames(Path(pose_frames_jsonl_path).expanduser().resolve())
    score_events = _load_score_events(comparison_payload)
    endcard_payload = _build_punch_beat_endcard_payload(
        comparison_payload=comparison_payload,
        total_beats=len(beat_events),
        total_punches=len(punch_events),
    )
    thresholds = comparison_payload.get("thresholds")
    if not isinstance(thresholds, dict):
        raise ValueError("comparison_payload must include a 'thresholds' object.")
    score_overlay_hold_seconds = _maybe_float(thresholds.get("score_overlay_hold_seconds"))
    if score_overlay_hold_seconds is None or score_overlay_hold_seconds <= 0:
        raise ValueError("comparison_payload thresholds must include a positive score_overlay_hold_seconds value.")
    effective_disclaimer_seconds = float(disclaimer_seconds) if disclaimer_seconds is not None and disclaimer_seconds > 0 else 0.0
    effective_disclaimer_lines = disclaimer_lines if effective_disclaimer_seconds > 0 else None
    return _render_video(
        video_path=Path(video_path).expanduser().resolve(),
        output_path=Path(output_path).expanduser().resolve(),
        beat_events=beat_events,
        punch_events=punch_events,
        pose_frames=pose_frames,
        ffmpeg_binary=ffmpeg_binary,
        score_events=score_events,
        score_overlay_hold_seconds=score_overlay_hold_seconds,
        endcard_payload=endcard_payload,
        mux_shortest=False,
        disclaimer_seconds=effective_disclaimer_seconds,
        disclaimer_lines=effective_disclaimer_lines,
    )


def _render_video(
    video_path: Path,
    output_path: Path,
    beat_events: list[dict[str, object]],
    punch_events: list[dict[str, object]],
    pose_frames: dict[int, dict[str, object]],
    ffmpeg_binary: str,
    score_events: list[dict[str, object]] | None,
    score_overlay_hold_seconds: float | None,
    endcard_payload: dict[str, object] | None,
    mux_shortest: bool,
    disclaimer_seconds: float = 0.0,
    disclaimer_lines: list[str] | None = None,
) -> dict[str, object]:
    if not video_path.exists():
        raise FileNotFoundError(f"Video file was not found for annotation: {video_path}")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video for annotation: {video_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        capture.release()
        raise ValueError(f"Video FPS must be greater than zero for annotation: {video_path}")

    frame_width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    frame_height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    reported_frame_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"{output_path.stem}_", dir=str(output_path.parent)) as tmp_dir:
        silent_output_path = Path(tmp_dir) / f"{output_path.stem}.silent.mp4"
        writer = cv2.VideoWriter(
            str(silent_output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (frame_width, frame_height),
        )
        if not writer.isOpened():
            capture.release()
            raise RuntimeError(f"Unable to open temporary video writer for annotation: {silent_output_path}")

        previous_frame_time_seconds: float | None = None
        invalid_decoder_timestamp_count = 0
        rendered_frame_count = 0
        source_frame_index = 0
        beat_index = 0
        current_beat: dict[str, object] | None = None
        punch_index = 0
        current_punch: dict[str, object] | None = None
        score_index = 0
        current_score_event: dict[str, object] | None = None
        normalized_score_events = score_events or []
        endcard_frame_count = 0
        disclaimer_frame_count = 0

        try:
            if disclaimer_seconds > 0 and disclaimer_lines:
                disclaimer_frame_count = max(1, int(round(fps * disclaimer_seconds)))
                disclaimer_frame = _build_disclaimer_slate_frame(
                    frame_width=frame_width,
                    frame_height=frame_height,
                    disclaimer_lines=disclaimer_lines,
                )
                for _ in range(disclaimer_frame_count):
                    writer.write(disclaimer_frame)
                    rendered_frame_count += 1

            while True:
                success, frame = capture.read()
                if not success:
                    break

                frame_time_seconds, used_fallback_timestamp = _resolve_frame_time_seconds(
                    capture=capture,
                    frame_index=source_frame_index,
                    fps=fps,
                    previous_frame_time_seconds=previous_frame_time_seconds,
                )
                if used_fallback_timestamp:
                    invalid_decoder_timestamp_count += 1
                previous_frame_time_seconds = frame_time_seconds

                while beat_index < len(beat_events) and float(beat_events[beat_index]["time_seconds"]) <= frame_time_seconds + 1e-6:
                    current_beat = beat_events[beat_index]
                    beat_index += 1

                while (
                    punch_index < len(punch_events)
                    and float(punch_events[punch_index]["trigger_time_seconds"]) <= frame_time_seconds + 1e-6
                ):
                    current_punch = punch_events[punch_index]
                    punch_index += 1

                while (
                    score_index < len(normalized_score_events)
                    and float(normalized_score_events[score_index]["punch_time_seconds"]) <= frame_time_seconds + 1e-6
                ):
                    current_score_event = normalized_score_events[score_index]
                    score_index += 1

                pose_frame = pose_frames.get(source_frame_index)
                _draw_pose_skeleton(frame, pose_frame)
                _draw_punch_overlay(frame, current_punch)
                _draw_beat_overlay(frame, beat_count=beat_index, current_beat=current_beat)
                if current_score_event is not None and score_overlay_hold_seconds is not None:
                    score_start_time_seconds = float(current_score_event["punch_time_seconds"])
                    if frame_time_seconds <= score_start_time_seconds + score_overlay_hold_seconds + 1e-6:
                        _draw_score_overlay(
                            frame,
                            current_score_event,
                            event_age_seconds=max(0.0, frame_time_seconds - score_start_time_seconds),
                            hold_seconds=score_overlay_hold_seconds,
                        )

                writer.write(frame)
                rendered_frame_count += 1
                source_frame_index += 1

            if endcard_payload is not None:
                endcard_frame_count = max(1, int(round(fps * _PUNCH_BEAT_ENDCARD_SECONDS)))
                endcard_frame = _build_summary_endcard_frame(
                    frame_width=frame_width,
                    frame_height=frame_height,
                    endcard_payload=endcard_payload,
                )
                for _ in range(endcard_frame_count):
                    writer.write(endcard_frame)
                    rendered_frame_count += 1
        finally:
            writer.release()
            capture.release()

        _mux_original_audio(
            silent_video_path=silent_output_path,
            original_video_path=video_path,
            output_path=output_path,
            ffmpeg_binary=ffmpeg_binary,
            shortest=mux_shortest,
            audio_delay_seconds=disclaimer_seconds,
        )

    duration_seconds = (rendered_frame_count / fps) if rendered_frame_count > 0 else 0.0
    result: dict[str, object] = {
        "video_path": str(video_path),
        "annotated_video_path": str(output_path),
        "rendered_frame_count": rendered_frame_count,
        "reported_frame_count": reported_frame_count,
        "output_width": frame_width,
        "output_height": frame_height,
        "output_fps": round(fps, 6),
        "duration_seconds": round(duration_seconds, 6),
        "invalid_decoder_timestamp_count": invalid_decoder_timestamp_count,
        "beat_event_count": len(beat_events),
        "punch_event_count": len(punch_events),
        "score_event_count": len(normalized_score_events),
        "endcard_frame_count": endcard_frame_count,
        "audio_mux_succeeded": True,
    }
    if disclaimer_seconds > 0:
        result["disclaimer_seconds"] = disclaimer_seconds
        result["disclaimer_frame_count"] = disclaimer_frame_count
    return result


def _load_beat_events(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        raise FileNotFoundError(f"Beat JSON file was not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    beats = payload.get("beats")
    if isinstance(beats, list):
        return sorted(
            [
                {
                    "time_seconds": round(float(beat["time_seconds"]), 6),
                    "timestamp": str(beat["timestamp"]),
                }
                for beat in beats
                if "time_seconds" in beat and "timestamp" in beat
            ],
            key=lambda beat: float(beat["time_seconds"]),
        )

    beat_times = payload.get("beat_times")
    if isinstance(beat_times, list):
        return sorted(
            [
                {
                    "time_seconds": round(float(beat["time_seconds"]), 6),
                    "timestamp": str(beat["timestamp"]),
                }
                for beat in beat_times
                if "time_seconds" in beat and "timestamp" in beat
            ],
            key=lambda beat: float(beat["time_seconds"]),
        )

    raise ValueError(f"Beat JSON does not contain a usable beats list: {path}")


def _load_punch_events(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        raise FileNotFoundError(f"Punch JSON file was not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    punches = payload.get("punches")
    if not isinstance(punches, list):
        raise ValueError(f"Punch JSON does not contain a usable punches list: {path}")
    return sorted(
        [dict(punch) for punch in punches if "trigger_time_seconds" in punch and "trigger_timestamp" in punch],
        key=lambda punch: float(punch["trigger_time_seconds"]),
    )


def _load_pose_frames(path: Path) -> dict[int, dict[str, object]]:
    if not path.exists():
        raise FileNotFoundError(f"Pose frames JSONL file was not found: {path}")
    frames_by_index: dict[int, dict[str, object]] = {}
    with path.open("r", encoding="utf-8") as file_handle:
        for raw_line in file_handle:
            line = raw_line.strip()
            if not line:
                continue
            frame_payload = json.loads(line)
            frame_index = frame_payload.get("frame_index")
            if frame_index is None:
                continue
            frames_by_index[int(frame_index)] = frame_payload
    return frames_by_index


def _load_score_events(comparison_payload: dict[str, object]) -> list[dict[str, object]]:
    comparisons = comparison_payload.get("comparisons")
    if not isinstance(comparisons, list):
        raise ValueError("comparison_payload must include a 'comparisons' list.")

    score_events: list[dict[str, object]] = []
    for comparison in comparisons:
        score_label = comparison.get("score_label")
        if score_label not in _SCORE_COLORS:
            continue
        score_events.append(
            {
                "window_index": int(comparison["window_index"]),
                "punch_index": int(comparison["punch_index"]),
                "punch_side": str(comparison["punch_side"]),
                "punch_time_seconds": round(float(comparison["punch_time_seconds"]), 6),
                "punch_timestamp": str(comparison["punch_timestamp"]),
                "score_label": str(score_label),
            }
        )
    score_events.sort(key=lambda event: float(event["punch_time_seconds"]))
    return score_events


def _build_punch_beat_endcard_payload(
    comparison_payload: dict[str, object],
    total_beats: int,
    total_punches: int,
) -> dict[str, object]:
    summary = comparison_payload.get("summary")
    if not isinstance(summary, dict):
        raise ValueError("comparison_payload must include a 'summary' object for endcard rendering.")

    windows = comparison_payload.get("windows")
    if not isinstance(windows, list):
        raise ValueError("comparison_payload must include a 'windows' list for endcard rendering.")

    window_lines: list[str] = []
    max_window_lines = 5
    for index, window in enumerate(windows[:max_window_lines], start=1):
        if not isinstance(window, dict):
            continue
        start_timestamp = str(window.get("start_timestamp", "--"))
        end_timestamp = str(window.get("end_timestamp", "--"))
        window_lines.append(f"{index}. {start_timestamp} -> {end_timestamp}")
    if len(windows) > max_window_lines:
        window_lines.append(f"... +{len(windows) - max_window_lines} more window(s)")

    return {
        "title": "Punch-Beat Summary",
        "score_fraction": str(summary.get("final_score_fraction", "0/0")),
        "score_ratio": summary.get("final_score_ratio"),
        "perfect_count": int(summary.get("perfect_count", 0)),
        "good_count": int(summary.get("good_count", 0)),
        "miss_count": int(summary.get("miss_count", 0)),
        "compared_punch_count": int(summary.get("total_punch_count", 0)),
        "total_beats": total_beats,
        "total_punches": total_punches,
        "window_lines": window_lines,
    }


def _measure_text(text: str, font_scale: float, thickness: int) -> tuple[int, int, int]:
    (width, height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, font_scale, thickness)
    return width, height, baseline


def _wrap_text(text: str, max_width: int, font_scale: float, thickness: int) -> list[str]:
    if max_width <= 0:
        return [text] if text else []
    words = [token for token in text.split(" ") if token]
    if not words:
        return []

    lines = [words[0]]
    for word in words[1:]:
        candidate = f"{lines[-1]} {word}"
        candidate_width, _, _ = _measure_text(candidate, font_scale, thickness)
        if candidate_width <= max_width:
            lines[-1] = candidate
        else:
            lines.append(word)
    return lines


def _line_box_height(font_scale: float, thickness: int) -> int:
    _, text_height, baseline = _measure_text("Ag", font_scale, thickness)
    return max(1, text_height + baseline)


def _measure_wrapped_groups(
    groups: list[list[str]],
    font_scale: float,
    thickness: int,
    line_gap: int,
    group_gap: int,
) -> tuple[int, int]:
    visible_groups = [group for group in groups if group]
    line_box = _line_box_height(font_scale, thickness)
    total_height = 0

    for group_index, group in enumerate(visible_groups):
        total_height += line_box * len(group)
        if len(group) > 1:
            total_height += line_gap * (len(group) - 1)
        if group_index < len(visible_groups) - 1:
            total_height += group_gap

    return total_height, line_box


def _fit_single_line(
    text: str,
    max_width: int,
    start_scale: float,
    min_scale: float,
    base_thickness: float,
    *,
    step: float = 0.03,
) -> tuple[float, int]:
    scale = start_scale
    best_scale = start_scale
    best_thickness = max(1, int(round(base_thickness)))

    while True:
        ratio = scale / max(start_scale, 1e-6)
        thickness = max(1, int(round(base_thickness * max(ratio, 0.75))))
        best_scale = scale
        best_thickness = thickness
        width, _, _ = _measure_text(text, scale, thickness)
        if width <= max_width or scale <= min_scale + 1e-6:
            return best_scale, best_thickness
        scale = max(min_scale, round(scale - step, 4))


def _fit_wrapped_groups(
    texts: list[str],
    max_width: int,
    max_height: int,
    start_scale: float,
    min_scale: float,
    base_thickness: float,
    *,
    line_gap_ratio: float = 0.18,
    group_gap_ratio: float = 0.42,
    step: float = 0.03,
) -> tuple[float, int, list[list[str]], int, int, int]:
    if max_width <= 0:
        thickness = max(1, int(round(base_thickness)))
        return min_scale, thickness, [[] for _ in texts], 0, 0, 0

    scale = start_scale
    last_layout = None
    while True:
        ratio = scale / max(start_scale, 1e-6)
        thickness = max(1, int(round(base_thickness * max(ratio, 0.75))))
        groups = [_wrap_text(str(text), max_width, scale, thickness) for text in texts]
        line_box = _line_box_height(scale, thickness)
        line_gap = max(4, int(round(line_box * line_gap_ratio)))
        group_gap = max(line_gap + 2, int(round(line_box * group_gap_ratio)))
        total_height, _ = _measure_wrapped_groups(groups, scale, thickness, line_gap, group_gap)
        last_layout = (scale, thickness, groups, line_gap, group_gap, total_height)
        if total_height <= max_height or scale <= min_scale + 1e-6:
            return last_layout
        scale = max(min_scale, round(scale - step, 4))


def _trim_groups_to_height(
    groups: list[list[str]],
    max_height: int,
    font_scale: float,
    thickness: int,
    line_gap: int,
    group_gap: int,
    *,
    preserve_last_group: bool = False,
) -> list[list[str]]:
    visible_groups = [list(group) for group in groups if group]
    if not visible_groups:
        return []

    preserved_group = visible_groups[-1] if preserve_last_group and len(visible_groups) > 1 else None
    candidate = visible_groups[:-1] if preserved_group is not None else visible_groups[:]
    if preserved_group is not None:
        candidate.append(preserved_group)

    while candidate:
        total_height, _ = _measure_wrapped_groups(candidate, font_scale, thickness, line_gap, group_gap)
        if total_height <= max_height:
            return candidate
        drop_index = -2 if preserved_group is not None and len(candidate) > 1 else -1
        candidate.pop(drop_index)

    return [preserved_group] if preserved_group is not None else []


def _draw_wrapped_groups(
    frame: np.ndarray,
    groups: list[list[str]],
    x: int,
    top: int,
    width: int,
    font_scale: float,
    thickness: int,
    color: tuple[int, int, int],
    line_gap: int,
    group_gap: int,
    *,
    align: str = "left",
) -> int:
    visible_groups = [group for group in groups if group]
    line_box = _line_box_height(font_scale, thickness)
    cursor_top = top

    for group_index, group in enumerate(visible_groups):
        for line_index, line in enumerate(group):
            line_width, line_height, _ = _measure_text(line, font_scale, thickness)
            if align == "center":
                draw_x = x + max(0, (width - line_width) // 2)
            elif align == "right":
                draw_x = x + max(0, width - line_width)
            else:
                draw_x = x

            cv2.putText(
                frame,
                line,
                (draw_x, cursor_top + line_height),
                cv2.FONT_HERSHEY_DUPLEX,
                font_scale,
                color,
                thickness,
                lineType=cv2.LINE_AA,
            )
            cursor_top += line_box
            if line_index < len(group) - 1:
                cursor_top += line_gap

        if group_index < len(visible_groups) - 1:
            cursor_top += group_gap

    return cursor_top


def _build_disclaimer_slate_frame(
    frame_width: int,
    frame_height: int,
    disclaimer_lines: list[str],
) -> np.ndarray:
    frame = np.full((frame_height, frame_width, 3), (16, 17, 20), dtype=np.uint8)
    cv2.rectangle(frame, (0, 0), (frame_width, int(round(frame_height * 0.13))), (28, 30, 36), thickness=-1)
    cv2.rectangle(
        frame,
        (0, int(round(frame_height * 0.13))),
        (frame_width, int(round(frame_height * 0.135))),
        (0, 180, 255),
        thickness=-1,
    )

    base_scale = max(0.84, min(frame_width, frame_height) / 760.0)
    panel_radius = max(14, int(round(18 * base_scale)))
    panel_padding = max(20, int(round(24 * base_scale)))
    panel_width = min(frame_width - max(28, int(round(36 * base_scale))), int(round(frame_width * 0.88)))
    panel_x = (frame_width - panel_width) // 2
    panel_y = max(int(round(frame_height * 0.17)), int(round(112 * base_scale)))
    panel_height = min(
        frame_height - panel_y - max(28, int(round(34 * base_scale))),
        int(round(frame_height * 0.72)),
    )

    _draw_round_rect(frame, panel_x, panel_y, panel_width, panel_height, color=(24, 26, 32), radius=panel_radius)
    _draw_round_rect_border(
        frame,
        panel_x,
        panel_y,
        panel_width,
        panel_height,
        color=(0, 180, 255),
        radius=panel_radius,
        thickness=max(2, int(round(2 * base_scale))),
    )

    title_text = "Disclaimer"
    tag_text = "MAY BE INACCURATE"
    content_width = panel_width - (panel_padding * 2)
    chosen_layout: dict[str, object] | None = None
    last_layout: dict[str, object] | None = None
    shrink = 1.0

    while shrink >= 0.68:
        title_scale = 1.06 * base_scale * shrink
        tag_scale = 0.60 * base_scale * shrink
        body_start_scale = 0.68 * base_scale * shrink
        footer_start_scale = 0.54 * base_scale * shrink
        title_thickness = max(1, int(round(2.6 * base_scale * shrink)))
        tag_thickness = max(1, int(round(2.0 * base_scale * shrink)))
        title_width, title_height, _ = _measure_text(title_text, title_scale, title_thickness)
        tag_width, tag_height, _ = _measure_text(tag_text, tag_scale, tag_thickness)
        title_line_box = _line_box_height(title_scale, title_thickness)
        pill_padding_x = max(12, int(round(14 * base_scale * shrink)))
        pill_padding_y = max(6, int(round(8 * base_scale * shrink)))
        pill_width = tag_width + (pill_padding_x * 2)
        pill_height = tag_height + (pill_padding_y * 2)
        row_gap = max(10, int(round(12 * base_scale * shrink)))
        section_gap = max(14, int(round(16 * base_scale * shrink)))
        same_row = title_width + row_gap + pill_width <= content_width
        header_height = max(title_line_box, pill_height) if same_row else title_line_box + row_gap + pill_height

        footer_scale, footer_thickness, footer_groups, footer_line_gap, footer_group_gap, footer_total_height = (
            _fit_wrapped_groups(
                [DEFAULT_DISCLAIMER_FOOTER],
                content_width,
                max(40, int(round(panel_height * 0.18))),
                footer_start_scale,
                0.40 * base_scale,
                2.0,
                line_gap_ratio=0.10,
                group_gap_ratio=0.10,
                step=0.02,
            )
        )
        footer_margin_top = max(12, int(round(16 * base_scale * shrink)))
        body_available_height = (
            panel_height
            - (panel_padding * 2)
            - header_height
            - section_gap
            - footer_margin_top
            - footer_total_height
        )
        bullet_indent = max(22, int(round(28 * base_scale * shrink)))
        body_scale, body_thickness, body_groups, body_line_gap, body_group_gap, body_total_height = _fit_wrapped_groups(
            disclaimer_lines,
            content_width - bullet_indent,
            max(24, body_available_height),
            body_start_scale,
            0.46 * base_scale,
            2.2,
            line_gap_ratio=0.08,
            group_gap_ratio=0.28,
            step=0.02,
        )

        layout = {
            "title_scale": title_scale,
            "title_thickness": title_thickness,
            "title_height": title_height,
            "title_line_box": title_line_box,
            "tag_scale": tag_scale,
            "tag_thickness": tag_thickness,
            "tag_height": tag_height,
            "pill_padding_x": pill_padding_x,
            "pill_padding_y": pill_padding_y,
            "pill_width": pill_width,
            "pill_height": pill_height,
            "same_row": same_row,
            "row_gap": row_gap,
            "section_gap": section_gap,
            "header_height": header_height,
            "bullet_indent": bullet_indent,
            "body_scale": body_scale,
            "body_thickness": body_thickness,
            "body_groups": body_groups,
            "body_line_gap": body_line_gap,
            "body_group_gap": body_group_gap,
            "body_total_height": body_total_height,
            "body_available_height": body_available_height,
            "footer_scale": footer_scale,
            "footer_thickness": footer_thickness,
            "footer_groups": footer_groups,
            "footer_line_gap": footer_line_gap,
            "footer_group_gap": footer_group_gap,
            "footer_total_height": footer_total_height,
            "shrink": shrink,
        }
        last_layout = layout

        if body_total_height <= body_available_height and pill_width <= content_width:
            chosen_layout = layout
            break

        shrink = round(shrink - 0.04, 4)

    layout = chosen_layout or last_layout
    if layout is None:
        return frame

    header_top = panel_y + panel_padding
    title_x = panel_x + panel_padding
    if bool(layout["same_row"]):
        title_top = header_top + max(0, (int(layout["header_height"]) - int(layout["title_line_box"])) // 2)
    else:
        title_top = header_top
    cv2.putText(
        frame,
        title_text,
        (title_x, title_top + int(layout["title_height"])),
        cv2.FONT_HERSHEY_DUPLEX,
        float(layout["title_scale"]),
        (245, 245, 245),
        int(layout["title_thickness"]),
        lineType=cv2.LINE_AA,
    )

    if bool(layout["same_row"]):
        pill_x = panel_x + panel_width - panel_padding - int(layout["pill_width"])
        pill_y = header_top + max(0, (int(layout["header_height"]) - int(layout["pill_height"])) // 2)
    else:
        pill_x = title_x
        pill_y = header_top + int(layout["title_line_box"]) + int(layout["row_gap"])
    _draw_round_rect(
        frame,
        pill_x,
        pill_y,
        int(layout["pill_width"]),
        int(layout["pill_height"]),
        color=(0, 180, 255),
        radius=max(10, int(round(12 * base_scale * float(layout["shrink"])))),
    )
    cv2.putText(
        frame,
        tag_text,
        (
            pill_x + int(layout["pill_padding_x"]),
            pill_y + int(layout["pill_padding_y"]) + int(layout["tag_height"]),
        ),
        cv2.FONT_HERSHEY_DUPLEX,
        float(layout["tag_scale"]),
        (10, 10, 10),
        int(layout["tag_thickness"]),
        lineType=cv2.LINE_AA,
    )

    body_top = panel_y + panel_padding + int(layout["header_height"]) + int(layout["section_gap"])
    body_text_x = panel_x + panel_padding + int(layout["bullet_indent"])
    body_text_width = content_width - int(layout["bullet_indent"])
    body_line_box = _line_box_height(float(layout["body_scale"]), int(layout["body_thickness"]))
    dot_radius = max(3, int(round(4 * base_scale * float(layout["shrink"]))))
    dot_x = panel_x + panel_padding + max(dot_radius, int(round(int(layout["bullet_indent"]) * 0.30)))
    cursor_top = body_top
    visible_body_groups = [group for group in layout["body_groups"] if group]
    for group_index, group in enumerate(visible_body_groups):
        dot_y = cursor_top + (body_line_box // 2)
        cv2.circle(frame, (dot_x, dot_y), dot_radius, (220, 220, 220), thickness=-1, lineType=cv2.LINE_AA)
        cursor_top = _draw_wrapped_groups(
            frame,
            [group],
            body_text_x,
            cursor_top,
            body_text_width,
            float(layout["body_scale"]),
            int(layout["body_thickness"]),
            (220, 220, 220),
            int(layout["body_line_gap"]),
            0,
        )
        if group_index < len(visible_body_groups) - 1:
            cursor_top += int(layout["body_group_gap"])

    footer_top = panel_y + panel_height - panel_padding - int(layout["footer_total_height"])
    _draw_wrapped_groups(
        frame,
        layout["footer_groups"],
        panel_x + panel_padding,
        footer_top,
        content_width,
        float(layout["footer_scale"]),
        int(layout["footer_thickness"]),
        (180, 180, 180),
        int(layout["footer_line_gap"]),
        int(layout["footer_group_gap"]),
    )

    return frame


def _build_summary_endcard_frame(
    frame_width: int,
    frame_height: int,
    endcard_payload: dict[str, object],
) -> np.ndarray:
    frame = np.full((frame_height, frame_width, 3), (16, 17, 20), dtype=np.uint8)
    cv2.rectangle(frame, (0, 0), (frame_width, int(round(frame_height * 0.13))), (28, 30, 36), thickness=-1)
    cv2.rectangle(
        frame,
        (0, int(round(frame_height * 0.13))),
        (frame_width, int(round(frame_height * 0.135))),
        (0, 180, 255),
        thickness=-1,
    )

    base_scale = max(0.82, min(frame_width, frame_height) / 760.0)
    margin_x = max(20, int(round(24 * base_scale)))
    panel_gap = max(14, int(round(18 * base_scale)))
    panel_radius = max(12, int(round(14 * base_scale)))

    title = str(endcard_payload["title"])
    score_fraction = str(endcard_payload["score_fraction"])
    score_ratio = endcard_payload.get("score_ratio")
    accuracy_text = "Accuracy: --" if score_ratio is None else f"Accuracy: {float(score_ratio) * 100:.1f}%"

    title_scale, title_thickness = _fit_single_line(
        title,
        frame_width - (margin_x * 2),
        1.14 * base_scale,
        0.76 * base_scale,
        3.0,
        step=0.02,
    )
    title_width, _, _ = _measure_text(title, title_scale, title_thickness)
    title_x = (frame_width - title_width) // 2
    title_y = max(30, int(round(64 * base_scale)))
    cv2.putText(
        frame,
        title,
        (title_x, title_y),
        cv2.FONT_HERSHEY_DUPLEX,
        title_scale,
        (245, 245, 245),
        title_thickness,
        lineType=cv2.LINE_AA,
    )

    score_panel_x = margin_x
    score_panel_y = max(int(round(frame_height * 0.12)), int(round(116 * base_scale)))
    score_panel_width = frame_width - (margin_x * 2)
    score_panel_height = max(150, int(round(frame_height * 0.17)))
    _draw_round_rect(frame, score_panel_x, score_panel_y, score_panel_width, score_panel_height, color=(24, 26, 32), radius=panel_radius)
    _draw_round_rect_border(
        frame,
        score_panel_x,
        score_panel_y,
        score_panel_width,
        score_panel_height,
        color=(0, 180, 255),
        radius=panel_radius,
        thickness=max(2, int(round(2 * base_scale))),
    )

    score_padding = max(18, int(round(22 * base_scale)))
    score_content_width = score_panel_width - (score_padding * 2)
    score_content_height = score_panel_height - (score_padding * 2)
    shrink = 1.0
    chosen_score_layout: dict[str, object] | None = None
    last_score_layout: dict[str, object] | None = None
    while shrink >= 0.68:
        score_title_scale = 0.66 * base_scale * shrink
        fraction_scale = 1.52 * base_scale * shrink
        accuracy_scale = 0.62 * base_scale * shrink
        score_title_thickness = max(1, int(round(2.0 * base_scale * shrink)))
        fraction_thickness = max(2, int(round(3.4 * base_scale * shrink)))
        accuracy_thickness = max(1, int(round(1.8 * base_scale * shrink)))
        title_width_px, _, _ = _measure_text("Final Score", score_title_scale, score_title_thickness)
        fraction_width_px, _, _ = _measure_text(score_fraction, fraction_scale, fraction_thickness)
        accuracy_width_px, _, _ = _measure_text(accuracy_text, accuracy_scale, accuracy_thickness)
        title_line_box = _line_box_height(score_title_scale, score_title_thickness)
        fraction_line_box = _line_box_height(fraction_scale, fraction_thickness)
        accuracy_line_box = _line_box_height(accuracy_scale, accuracy_thickness)
        gap_small = max(8, int(round(10 * base_scale * shrink)))
        gap_large = max(10, int(round(12 * base_scale * shrink)))
        total_height = title_line_box + gap_small + fraction_line_box + gap_large + accuracy_line_box
        layout = {
            "score_title_scale": score_title_scale,
            "score_title_thickness": score_title_thickness,
            "fraction_scale": fraction_scale,
            "fraction_thickness": fraction_thickness,
            "accuracy_scale": accuracy_scale,
            "accuracy_thickness": accuracy_thickness,
            "gap_small": gap_small,
            "gap_large": gap_large,
            "total_height": total_height,
            "max_width": max(title_width_px, fraction_width_px, accuracy_width_px),
        }
        last_score_layout = layout
        if int(layout["max_width"]) <= score_content_width and total_height <= score_content_height:
            chosen_score_layout = layout
            break
        shrink = round(shrink - 0.04, 4)

    score_layout = chosen_score_layout or last_score_layout
    if score_layout is not None:
        stack_top = score_panel_y + score_padding + max(0, (score_content_height - int(score_layout["total_height"])) // 2)
        cursor_top = stack_top
        cursor_top = _draw_wrapped_groups(
            frame,
            [["Final Score"]],
            score_panel_x + score_padding,
            cursor_top,
            score_content_width,
            float(score_layout["score_title_scale"]),
            int(score_layout["score_title_thickness"]),
            (210, 210, 210),
            0,
            int(score_layout["gap_small"]),
            align="center",
        )
        cursor_top = _draw_wrapped_groups(
            frame,
            [[score_fraction]],
            score_panel_x + score_padding,
            cursor_top,
            score_content_width,
            float(score_layout["fraction_scale"]),
            int(score_layout["fraction_thickness"]),
            (0, 215, 255),
            0,
            int(score_layout["gap_large"]),
            align="center",
        )
        _draw_wrapped_groups(
            frame,
            [[accuracy_text]],
            score_panel_x + score_padding,
            cursor_top,
            score_content_width,
            float(score_layout["accuracy_scale"]),
            int(score_layout["accuracy_thickness"]),
            (240, 240, 240),
            0,
            0,
            align="center",
        )

    body_top = score_panel_y + score_panel_height + panel_gap
    stat_panel_width = (frame_width - (margin_x * 2) - panel_gap) // 2
    stat_panel_height = max(140, int(round(frame_height * 0.16)))
    left_panel_x = margin_x
    right_panel_x = left_panel_x + stat_panel_width + panel_gap

    _draw_endcard_text_panel(
        frame,
        left_panel_x,
        body_top,
        stat_panel_width,
        stat_panel_height,
        title="Session Stats",
        body_lines=[
            f"Total Beats: {int(endcard_payload['total_beats'])}",
            f"Detected Punches: {int(endcard_payload['total_punches'])}",
            f"Compared Punches: {int(endcard_payload['compared_punch_count'])}",
        ],
        base_scale=base_scale,
        panel_radius=panel_radius,
    )
    _draw_endcard_text_panel(
        frame,
        right_panel_x,
        body_top,
        stat_panel_width,
        stat_panel_height,
        title="Scoring Breakdown",
        body_lines=[
            f"Perfect: {int(endcard_payload['perfect_count'])}",
            f"Good: {int(endcard_payload['good_count'])}",
            f"Miss: {int(endcard_payload['miss_count'])}",
        ],
        base_scale=base_scale,
        panel_radius=panel_radius,
    )

    windows_panel_y = body_top + stat_panel_height + panel_gap
    windows_panel_height = max(1, frame_height - windows_panel_y - max(20, int(round(24 * base_scale))))
    window_lines = [str(line) for line in (endcard_payload.get("window_lines") or ["1. Full duration"])]
    _draw_endcard_text_panel(
        frame,
        margin_x,
        windows_panel_y,
        frame_width - (margin_x * 2),
        windows_panel_height,
        title="Windows Used",
        body_lines=window_lines,
        base_scale=base_scale,
        panel_radius=panel_radius,
        body_start_scale=0.56 * base_scale,
        body_min_scale=0.38 * base_scale,
        preserve_last_group=True,
    )

    return frame


def _draw_endcard_text_panel(
    frame: np.ndarray,
    panel_x: int,
    panel_y: int,
    panel_width: int,
    panel_height: int,
    *,
    title: str,
    body_lines: list[str],
    base_scale: float,
    panel_radius: int,
    title_start_scale: float | None = None,
    title_min_scale: float | None = None,
    body_start_scale: float | None = None,
    body_min_scale: float | None = None,
    preserve_last_group: bool = False,
) -> None:
    _draw_round_rect(frame, panel_x, panel_y, panel_width, panel_height, (24, 26, 32), panel_radius)

    padding = max(16, int(round(18 * base_scale)))
    section_gap = max(8, int(round(10 * base_scale)))
    content_x = panel_x + padding
    content_y = panel_y + padding
    content_width = max(1, panel_width - (padding * 2))
    content_height = max(1, panel_height - (padding * 2))

    resolved_title_start_scale = title_start_scale if title_start_scale is not None else 0.60 * base_scale
    resolved_title_min_scale = title_min_scale if title_min_scale is not None else 0.42 * base_scale
    title_scale, title_thickness, title_groups, title_line_gap, title_group_gap, _ = _fit_wrapped_groups(
        [title],
        content_width,
        max(24, int(round(content_height * 0.32))),
        resolved_title_start_scale,
        resolved_title_min_scale,
        2.4,
        line_gap_ratio=0.10,
        group_gap_ratio=0.10,
        step=0.02,
    )
    title_total_height, _ = _measure_wrapped_groups(
        title_groups,
        title_scale,
        title_thickness,
        title_line_gap,
        title_group_gap,
    )

    resolved_body_start_scale = body_start_scale if body_start_scale is not None else 0.62 * base_scale
    resolved_body_min_scale = body_min_scale if body_min_scale is not None else 0.40 * base_scale
    body_available_height = max(24, content_height - title_total_height - section_gap)
    body_scale, body_thickness, body_groups, body_line_gap, body_group_gap, body_total_height = _fit_wrapped_groups(
        body_lines,
        content_width,
        body_available_height,
        resolved_body_start_scale,
        resolved_body_min_scale,
        2.1,
        line_gap_ratio=0.10,
        group_gap_ratio=0.34,
        step=0.02,
    )
    if body_total_height > body_available_height:
        body_groups = _trim_groups_to_height(
            body_groups,
            body_available_height,
            body_scale,
            body_thickness,
            body_line_gap,
            body_group_gap,
            preserve_last_group=preserve_last_group,
        )

    cursor_top = content_y
    cursor_top = _draw_wrapped_groups(
        frame,
        title_groups,
        content_x,
        cursor_top,
        content_width,
        title_scale,
        title_thickness,
        (245, 245, 245),
        title_line_gap,
        title_group_gap,
    )
    cursor_top += section_gap
    _draw_wrapped_groups(
        frame,
        body_groups,
        content_x,
        cursor_top,
        content_width,
        body_scale,
        body_thickness,
        (220, 220, 220),
        body_line_gap,
        body_group_gap,
    )


def _draw_round_rect(
    frame: np.ndarray,
    x: int,
    y: int,
    width: int,
    height: int,
    color: tuple[int, int, int],
    radius: int,
) -> None:
    radius = max(1, min(radius, width // 2, height // 2))
    cv2.rectangle(frame, (x + radius, y), (x + width - radius, y + height), color, thickness=-1)
    cv2.rectangle(frame, (x, y + radius), (x + width, y + height - radius), color, thickness=-1)
    cv2.circle(frame, (x + radius, y + radius), radius, color, thickness=-1, lineType=cv2.LINE_AA)
    cv2.circle(frame, (x + width - radius, y + radius), radius, color, thickness=-1, lineType=cv2.LINE_AA)
    cv2.circle(frame, (x + radius, y + height - radius), radius, color, thickness=-1, lineType=cv2.LINE_AA)
    cv2.circle(frame, (x + width - radius, y + height - radius), radius, color, thickness=-1, lineType=cv2.LINE_AA)


def _draw_round_rect_border(
    frame: np.ndarray,
    x: int,
    y: int,
    width: int,
    height: int,
    color: tuple[int, int, int],
    radius: int,
    thickness: int,
) -> None:
    radius = max(1, min(radius, width // 2, height // 2))
    cv2.line(frame, (x + radius, y), (x + width - radius, y), color, thickness=thickness, lineType=cv2.LINE_AA)
    cv2.line(frame, (x + radius, y + height), (x + width - radius, y + height), color, thickness=thickness, lineType=cv2.LINE_AA)
    cv2.line(frame, (x, y + radius), (x, y + height - radius), color, thickness=thickness, lineType=cv2.LINE_AA)
    cv2.line(frame, (x + width, y + radius), (x + width, y + height - radius), color, thickness=thickness, lineType=cv2.LINE_AA)
    cv2.ellipse(frame, (x + radius, y + radius), (radius, radius), 180, 0, 90, color, thickness=thickness, lineType=cv2.LINE_AA)
    cv2.ellipse(frame, (x + width - radius, y + radius), (radius, radius), 270, 0, 90, color, thickness=thickness, lineType=cv2.LINE_AA)
    cv2.ellipse(frame, (x + radius, y + height - radius), (radius, radius), 90, 0, 90, color, thickness=thickness, lineType=cv2.LINE_AA)
    cv2.ellipse(frame, (x + width - radius, y + height - radius), (radius, radius), 0, 0, 90, color, thickness=thickness, lineType=cv2.LINE_AA)


def _draw_pose_skeleton(frame: object, pose_frame: dict[str, object] | None) -> None:
    if not pose_frame or not bool(pose_frame.get("pose_detected")):
        return
    landmarks = pose_frame.get("landmarks")
    if not isinstance(landmarks, dict):
        return

    frame_height, frame_width = frame.shape[:2]
    line_thickness = max(2, int(round(min(frame_width, frame_height) / 360)))
    dot_radius = max(3, int(round(min(frame_width, frame_height) / 240)))

    for start_name, end_name in _POSE_CONNECTION_NAMES:
        start_point = _landmark_point(landmarks, start_name, frame_width, frame_height)
        end_point = _landmark_point(landmarks, end_name, frame_width, frame_height)
        if start_point is None or end_point is None:
            continue
        cv2.line(frame, start_point, end_point, (0, 220, 255), line_thickness, lineType=cv2.LINE_AA)

    for landmark_name in LANDMARK_NAMES:
        point = _landmark_point(landmarks, landmark_name, frame_width, frame_height)
        if point is None:
            continue
        cv2.circle(frame, point, dot_radius, (20, 120, 255), thickness=-1, lineType=cv2.LINE_AA)
        cv2.circle(frame, point, max(1, dot_radius // 2), (255, 255, 255), thickness=-1, lineType=cv2.LINE_AA)


def _landmark_point(
    landmarks: dict[str, dict[str, float | None]],
    landmark_name: str,
    frame_width: int,
    frame_height: int,
) -> tuple[int, int] | None:
    landmark = landmarks.get(landmark_name)
    if not isinstance(landmark, dict):
        return None

    x_px = _maybe_float(landmark.get("x_px"))
    y_px = _maybe_float(landmark.get("y_px"))
    if x_px is None or y_px is None:
        return None

    visibility = _maybe_float(landmark.get("visibility"))
    presence = _maybe_float(landmark.get("presence"))
    if visibility is not None and visibility < _LANDMARK_VISIBILITY_THRESHOLD:
        return None
    if presence is not None and presence < _LANDMARK_PRESENCE_THRESHOLD:
        return None

    x = int(round(x_px))
    y = int(round(y_px))
    if x < 0 or x >= frame_width or y < 0 or y >= frame_height:
        return None
    return (x, y)


def _draw_punch_overlay(frame: object, current_punch: dict[str, object] | None) -> None:
    if current_punch is None:
        lines = ("Move: --", "Time: --")
    else:
        lines = (
            f"Move: {str(current_punch['side'])}",
            f"Time: {str(current_punch['trigger_timestamp'])}",
        )
    _draw_info_box(frame, lines=lines, corner="top_left")


def _draw_beat_overlay(frame: object, beat_count: int, current_beat: dict[str, object] | None) -> None:
    beat_time = "--" if current_beat is None else str(current_beat["timestamp"])
    lines = (
        f"Beat Count: {beat_count}",
        f"Time: {beat_time}",
    )
    _draw_info_box(frame, lines=lines, corner="top_right")


def _draw_score_overlay(
    frame: object,
    current_score_event: dict[str, object],
    event_age_seconds: float,
    hold_seconds: float,
) -> None:
    frame_height, frame_width = frame.shape[:2]
    label = str(current_score_event["score_label"]).capitalize()
    color = _SCORE_COLORS[str(current_score_event["score_label"])]
    normalized_hold = max(hold_seconds, 1e-6)
    progress = min(max(event_age_seconds / normalized_hold, 0.0), 1.0)
    pop_window_seconds = min(0.12, normalized_hold)
    pop_progress = min(event_age_seconds / max(pop_window_seconds, 1e-6), 1.0)
    pop_boost = 1.0 - pop_progress

    base_scale = max(0.95, min(frame_width, frame_height) / 680.0)
    font_scale = (1.00 + (0.22 * pop_boost)) * base_scale
    thickness = max(2, int(round((2.5 + (0.8 * pop_boost)) * base_scale)))
    padding_x = max(14, int(round((18 + (4 * pop_boost)) * base_scale)))
    padding_y = max(10, int(round((12 + (2 * pop_boost)) * base_scale)))
    text_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, font_scale, thickness)
    box_width = text_size[0] + (padding_x * 2)
    box_height = text_size[1] + baseline + (padding_y * 2)
    x = (frame_width - box_width) // 2
    y = max(
        0,
        frame_height
        - box_height
        - max(32, int(round((40 + (8 * pop_boost)) * base_scale))),
    )

    overlay = frame.copy()
    glow_padding = max(4, int(round(10 * pop_boost * base_scale)))
    glow_alpha = 0.10 + (0.12 * pop_boost)
    if glow_padding > 0:
        cv2.rectangle(
            overlay,
            (x - glow_padding, y - glow_padding),
            (x + box_width + glow_padding, y + box_height + glow_padding),
            color,
            thickness=-1,
        )
        frame[:] = cv2.addWeighted(overlay, glow_alpha, frame, 1.0 - glow_alpha, 0)
        overlay = frame.copy()

    background_alpha = 0.58 - (0.08 * progress)
    cv2.rectangle(overlay, (x, y), (x + box_width, y + box_height), (18, 18, 18), thickness=-1)
    frame[:] = cv2.addWeighted(overlay, background_alpha, frame, 1.0 - background_alpha, 0)

    border_thickness = max(3, int(round((3.0 + (1.2 * pop_boost)) * base_scale)))
    cv2.rectangle(frame, (x, y), (x + box_width, y + box_height), color, thickness=border_thickness)
    cv2.putText(
        frame,
        label,
        (x + padding_x, y + padding_y + text_size[1]),
        cv2.FONT_HERSHEY_DUPLEX,
        font_scale,
        color,
        thickness,
        lineType=cv2.LINE_AA,
    )


def _draw_info_box(frame: object, lines: tuple[str, str], corner: str) -> None:
    frame_height, frame_width = frame.shape[:2]
    base_scale = max(0.85, min(frame_width, frame_height) / 720.0)
    primary_font_scale = 0.85 * base_scale
    secondary_font_scale = 0.62 * base_scale
    primary_thickness = max(1, int(round(2 * base_scale)))
    secondary_thickness = max(1, int(round(1.5 * base_scale)))
    margin = max(14, int(round(16 * base_scale)))
    padding = max(10, int(round(12 * base_scale)))
    line_gap = max(6, int(round(8 * base_scale)))

    text_specs = [
        (lines[0], primary_font_scale, primary_thickness, (255, 255, 255)),
        (lines[1], secondary_font_scale, secondary_thickness, (220, 220, 220)),
    ]
    text_sizes = [
        cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, font_scale, thickness)[0]
        for text, font_scale, thickness, _ in text_specs
    ]

    box_width = max(text_size[0] for text_size in text_sizes) + (padding * 2)
    box_height = sum(text_size[1] for text_size in text_sizes) + line_gap + (padding * 2)
    x = margin if corner == "top_left" else frame_width - box_width - margin
    y = margin

    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (x, y),
        (x + box_width, y + box_height),
        (18, 18, 18),
        thickness=-1,
    )
    frame[:] = cv2.addWeighted(overlay, 0.62, frame, 0.38, 0)
    cv2.rectangle(frame, (x, y), (x + box_width, y + box_height), (70, 70, 70), thickness=2)

    cursor_y = y + padding
    for (text, font_scale, thickness, color), text_size in zip(text_specs, text_sizes, strict=True):
        cursor_y += text_size[1]
        cv2.putText(
            frame,
            text,
            (x + padding, cursor_y),
            cv2.FONT_HERSHEY_DUPLEX,
            font_scale,
            color,
            thickness,
            lineType=cv2.LINE_AA,
        )
        cursor_y += line_gap


def _resolve_frame_time_seconds(
    capture: cv2.VideoCapture,
    frame_index: int,
    fps: float,
    previous_frame_time_seconds: float | None,
) -> tuple[float, bool]:
    fallback_time_seconds = frame_index / fps
    decoder_time_msec = float(capture.get(cv2.CAP_PROP_POS_MSEC))
    decoder_time_seconds = decoder_time_msec / 1000.0 if decoder_time_msec >= 0 else fallback_time_seconds

    if decoder_time_seconds < 0:
        return fallback_time_seconds, True
    if previous_frame_time_seconds is not None and decoder_time_seconds + 1e-6 < previous_frame_time_seconds:
        return fallback_time_seconds, True
    return decoder_time_seconds, False


def _mux_original_audio(
    silent_video_path: Path,
    original_video_path: Path,
    output_path: Path,
    ffmpeg_binary: str,
    shortest: bool,
    audio_delay_seconds: float = 0.0,
) -> None:
    command = [ffmpeg_binary, "-y", "-i", str(silent_video_path)]
    command.extend(["-i", str(original_video_path)])
    command.extend([
        "-map", "0:v:0",
        "-map", "1:a?",
        "-c:v", "copy",
        "-c:a", "aac",
        "-movflags", "+faststart",
    ])
    if audio_delay_seconds > 0:
        delay_ms = max(0, int(round(float(audio_delay_seconds) * 1000.0)))
        # Delay audio in-stream to avoid timestamp discontinuities from input-level offsets.
        command.extend(["-af", f"adelay={delay_ms}:all=1"])
    command.append(str(output_path))
    if shortest:
        command.insert(-1, "-shortest")
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        stderr = completed.stderr.strip()
        raise RuntimeError(f"ffmpeg audio mux failed for {original_video_path}: {stderr}")


def _maybe_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
