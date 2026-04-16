from __future__ import annotations

import math
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    PoseLandmark,
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)

from config import SUPPORTED_VIDEO_EXTENSIONS

if TYPE_CHECKING:
    from mediapipe.tasks.python.components.containers import Landmark, NormalizedLandmark
    from mediapipe.tasks.python.vision.pose_landmarker import PoseLandmarkerResult


LANDMARK_NAMES = tuple(landmark.name.lower() for landmark in sorted(PoseLandmark, key=lambda item: item.value))


@dataclass(frozen=True)
class PoseDetectionConfig:
    model_asset_path: Path
    min_pose_detection_confidence: float = 0.5
    min_pose_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    output_world_landmarks: bool = True

    def to_dict(self) -> dict[str, object]:
        return {
            "model_asset_path": str(self.model_asset_path),
            "min_pose_detection_confidence": self.min_pose_detection_confidence,
            "min_pose_presence_confidence": self.min_pose_presence_confidence,
            "min_tracking_confidence": self.min_tracking_confidence,
            "output_world_landmarks": self.output_world_landmarks,
        }


def detect_video_pose(video_path: Path, config: PoseDetectionConfig) -> dict[str, object]:
    resolved_video_path = Path(video_path).expanduser().resolve()
    if not resolved_video_path.exists():
        raise FileNotFoundError(f"Video file does not exist: {resolved_video_path}")
    if not resolved_video_path.is_file():
        raise ValueError(f"Expected a file path for video input: {resolved_video_path}")
    if resolved_video_path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported video file type: {resolved_video_path.suffix}")

    model_asset_path = Path(config.model_asset_path).expanduser().resolve()
    if not model_asset_path.exists():
        raise FileNotFoundError(f"Pose model asset was not found: {model_asset_path}")
    if not model_asset_path.is_file():
        raise ValueError(f"Pose model asset must be a file: {model_asset_path}")
    if model_asset_path.suffix.lower() != ".task":
        raise ValueError(f"Pose model asset must be a .task file: {model_asset_path}")

    capture = cv2.VideoCapture(str(resolved_video_path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open the video file: {resolved_video_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        capture.release()
        raise ValueError(f"Video FPS must be greater than zero: {resolved_video_path}")

    frame_width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    frame_height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    reported_frame_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    if reported_frame_count <= 0:
        reported_frame_count = 0

    frames: list[dict[str, object]] = []
    warnings: list[str] = []
    frames_with_pose = 0
    frames_without_pose = 0
    failed_frame_count = 0
    processing_start = time.perf_counter()

    previous_wrist_positions: dict[str, tuple[tuple[float, float], float] | None] = {
        "left": None,
        "right": None,
    }
    invalid_decoder_timestamp_count = 0
    previous_frame_time_seconds: float | None = None

    try:
        with _create_landmarker(model_asset_path, config) as landmarker:
            frame_index = 0
            while True:
                success, frame_bgr = capture.read()
                if not success:
                    break

                frame_time_seconds, used_fallback_timestamp = _resolve_frame_time_seconds(
                    capture=capture,
                    frame_index=frame_index,
                    fps=fps,
                    previous_frame_time_seconds=previous_frame_time_seconds,
                )
                if used_fallback_timestamp:
                    invalid_decoder_timestamp_count += 1
                previous_frame_time_seconds = frame_time_seconds
                timestamp_ms = int(round(frame_time_seconds * 1000.0))
                try:
                    frame_payload = _detect_frame_pose(
                        frame_bgr=frame_bgr,
                        frame_index=frame_index,
                        frame_time_seconds=frame_time_seconds,
                        landmarker=landmarker,
                        timestamp_ms=timestamp_ms,
                        frame_width=frame_width,
                        frame_height=frame_height,
                        output_world_landmarks=config.output_world_landmarks,
                        previous_wrist_positions=previous_wrist_positions,
                    )
                except Exception as exc:  # noqa: BLE001
                    failed_frame_count += 1
                    warnings.append(f"Frame {frame_index}: pose detection failed with {type(exc).__name__}: {exc}")
                    frame_payload = _build_empty_frame_payload(
                        frame_index=frame_index,
                        frame_time_seconds=frame_time_seconds,
                        note="Pose detection failed for this frame.",
                    )

                if frame_payload["pose_detected"]:
                    frames_with_pose += 1
                else:
                    frames_without_pose += 1

                frames.append(frame_payload)
                frame_index += 1
    finally:
        capture.release()

    processed_frame_count = len(frames)
    duration_seconds = float(processed_frame_count / fps) if processed_frame_count else 0.0
    processing_time_seconds = float(time.perf_counter() - processing_start)

    if reported_frame_count and reported_frame_count != processed_frame_count:
        warnings.append(
            "OpenCV reported "
            f"{reported_frame_count} frames but {processed_frame_count} frames were processed."
        )

    return {
        "schema_version": 1,
        "generated_at": _utc_now(),
        "task": "pose_detection",
        "video": {
            "video_path": str(resolved_video_path),
            "fps": round(fps, 6),
            "frame_count": processed_frame_count,
            "duration_seconds": round(duration_seconds, 6),
            "width": frame_width,
            "height": frame_height,
        },
        "pose_model": {
            "library": "mediapipe",
            "running_mode": RunningMode.VIDEO.name,
            "model_asset_path": str(model_asset_path),
            "num_poses": 1,
            "min_pose_detection_confidence": config.min_pose_detection_confidence,
            "min_pose_presence_confidence": config.min_pose_presence_confidence,
            "min_tracking_confidence": config.min_tracking_confidence,
            "output_world_landmarks": config.output_world_landmarks,
        },
        "summary": {
            "processed_frame_count": processed_frame_count,
            "frames_with_pose": frames_with_pose,
            "frames_without_pose": frames_without_pose,
        },
        "frames": frames,
        "diagnostics": {
            "warnings": warnings,
            "failed_frame_count": failed_frame_count,
            "reported_frame_count": reported_frame_count,
            "processing_time_seconds": round(processing_time_seconds, 6),
            "average_frame_processing_seconds": (
                round(processing_time_seconds / processed_frame_count, 6)
                if processed_frame_count
                else None
            ),
            "timing_source": "opencv_pos_msec_with_frame_index_fallback",
            "invalid_decoder_timestamp_count": invalid_decoder_timestamp_count,
            "config_snapshot": config.to_dict(),
        },
    }


def _create_landmarker(model_asset_path: Path, config: PoseDetectionConfig) -> PoseLandmarker:
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_asset_path)),
        running_mode=RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=config.min_pose_detection_confidence,
        min_pose_presence_confidence=config.min_pose_presence_confidence,
        min_tracking_confidence=config.min_tracking_confidence,
        output_segmentation_masks=False,
    )
    return PoseLandmarker.create_from_options(options)


def _detect_frame_pose(
    frame_bgr: object,
    frame_index: int,
    frame_time_seconds: float,
    landmarker: PoseLandmarker,
    timestamp_ms: int,
    frame_width: int,
    frame_height: int,
    output_world_landmarks: bool,
    previous_wrist_positions: dict[str, tuple[tuple[float, float], float] | None],
) -> dict[str, object]:
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    result = landmarker.detect_for_video(mp_image, timestamp_ms)

    if not result.pose_landmarks:
        return _build_empty_frame_payload(frame_index=frame_index, fps=fps)

    pose_landmarks = result.pose_landmarks[0]
    pose_world_landmarks = result.pose_world_landmarks[0] if result.pose_world_landmarks else []

    serialized_landmarks = _serialize_normalized_landmarks(
        pose_landmarks,
        frame_width=frame_width,
        frame_height=frame_height,
    )
    serialized_world_landmarks = (
        _serialize_world_landmarks(pose_world_landmarks) if output_world_landmarks else None
    )
    derived = _build_derived_metrics(
        landmarks=serialized_landmarks,
        previous_wrist_positions=previous_wrist_positions,
        frame_time_seconds=frame_time_seconds,
    )
    quality = _build_quality_metrics(pose_landmarks)

    return {
        "frame_index": frame_index,
        "time_seconds": round(frame_time_seconds, 6),
        "timestamp": format_timestamp(frame_time_seconds),
        "time_source": "decoder",
        "pose_detected": True,
        "landmarks": serialized_landmarks,
        "world_landmarks": serialized_world_landmarks,
        "derived": derived,
        "quality": quality,
    }


def _build_empty_frame_payload(frame_index: int, frame_time_seconds: float, note: str | None = None) -> dict[str, object]:
    payload = {
        "frame_index": frame_index,
        "time_seconds": round(frame_time_seconds, 6),
        "timestamp": format_timestamp(frame_time_seconds),
        "time_source": "decoder",
        "pose_detected": False,
        "landmarks": {},
        "world_landmarks": None,
        "derived": {
            "left_wrist_above_left_shoulder": None,
            "right_wrist_above_right_shoulder": None,
            "left_wrist_shoulder_delta_px": None,
            "right_wrist_shoulder_delta_px": None,
            "left_elbow_angle_deg": None,
            "right_elbow_angle_deg": None,
            "left_wrist_velocity_px_per_sec": None,
            "right_wrist_velocity_px_per_sec": None,
        },
        "quality": {
            "tracked_landmark_count": 0,
            "mean_visibility": None,
            "min_visibility": None,
            "mean_presence": None,
            "min_presence": None,
        },
    }
    if note is not None:
        payload["note"] = note
    return payload


def _serialize_normalized_landmarks(
    pose_landmarks: list["NormalizedLandmark"],
    frame_width: int,
    frame_height: int,
) -> dict[str, dict[str, float | None]]:
    serialized: dict[str, dict[str, float | None]] = {}
    for index, landmark in enumerate(pose_landmarks):
        landmark_name = LANDMARK_NAMES[index]
        serialized[landmark_name] = {
            "x_norm": _round_or_none(landmark.x),
            "y_norm": _round_or_none(landmark.y),
            "z_norm": _round_or_none(landmark.z),
            "x_px": _round_or_none(landmark.x * frame_width),
            "y_px": _round_or_none(landmark.y * frame_height),
            "visibility": _round_or_none(getattr(landmark, "visibility", None)),
            "presence": _round_or_none(getattr(landmark, "presence", None)),
        }
    return serialized


def _serialize_world_landmarks(
    pose_world_landmarks: list["Landmark"],
) -> dict[str, dict[str, float | None]]:
    serialized: dict[str, dict[str, float | None]] = {}
    for index, landmark in enumerate(pose_world_landmarks):
        landmark_name = LANDMARK_NAMES[index]
        serialized[landmark_name] = {
            "x": _round_or_none(landmark.x),
            "y": _round_or_none(landmark.y),
            "z": _round_or_none(landmark.z),
            "visibility": _round_or_none(getattr(landmark, "visibility", None)),
            "presence": _round_or_none(getattr(landmark, "presence", None)),
        }
    return serialized


def _build_derived_metrics(
    landmarks: dict[str, dict[str, float | None]],
    previous_wrist_positions: dict[str, tuple[tuple[float, float], float] | None],
    frame_time_seconds: float,
) -> dict[str, float | bool | None]:
    left_shoulder = _point_from_landmarks(landmarks, "left_shoulder")
    right_shoulder = _point_from_landmarks(landmarks, "right_shoulder")
    left_elbow = _point_from_landmarks(landmarks, "left_elbow")
    right_elbow = _point_from_landmarks(landmarks, "right_elbow")
    left_wrist = _point_from_landmarks(landmarks, "left_wrist")
    right_wrist = _point_from_landmarks(landmarks, "right_wrist")

    left_velocity = _compute_velocity(
        current_point=left_wrist,
        frame_time_seconds=frame_time_seconds,
        previous_state=previous_wrist_positions["left"],
    )
    right_velocity = _compute_velocity(
        current_point=right_wrist,
        frame_time_seconds=frame_time_seconds,
        previous_state=previous_wrist_positions["right"],
    )

    if left_wrist is not None:
        previous_wrist_positions["left"] = (left_wrist, frame_time_seconds)
    if right_wrist is not None:
        previous_wrist_positions["right"] = (right_wrist, frame_time_seconds)

    left_delta = _vertical_delta(shoulder=left_shoulder, wrist=left_wrist)
    right_delta = _vertical_delta(shoulder=right_shoulder, wrist=right_wrist)

    return {
        "left_wrist_above_left_shoulder": (left_delta > 0) if left_delta is not None else None,
        "right_wrist_above_right_shoulder": (right_delta > 0) if right_delta is not None else None,
        "left_wrist_shoulder_delta_px": _round_or_none(left_delta),
        "right_wrist_shoulder_delta_px": _round_or_none(right_delta),
        "left_elbow_angle_deg": _round_or_none(
            _compute_angle(shoulder=left_shoulder, elbow=left_elbow, wrist=left_wrist)
        ),
        "right_elbow_angle_deg": _round_or_none(
            _compute_angle(shoulder=right_shoulder, elbow=right_elbow, wrist=right_wrist)
        ),
        "left_wrist_velocity_px_per_sec": _round_or_none(left_velocity),
        "right_wrist_velocity_px_per_sec": _round_or_none(right_velocity),
    }


def _build_quality_metrics(
    pose_landmarks: list["NormalizedLandmark"],
) -> dict[str, float | int | None]:
    visibility_values = [float(landmark.visibility) for landmark in pose_landmarks]
    presence_values = [float(landmark.presence) for landmark in pose_landmarks]
    return {
        "tracked_landmark_count": len(pose_landmarks),
        "mean_visibility": _round_or_none(sum(visibility_values) / len(visibility_values)),
        "min_visibility": _round_or_none(min(visibility_values) if visibility_values else None),
        "mean_presence": _round_or_none(sum(presence_values) / len(presence_values)),
        "min_presence": _round_or_none(min(presence_values) if presence_values else None),
    }


def _point_from_landmarks(
    landmarks: dict[str, dict[str, float | None]],
    landmark_name: str,
) -> tuple[float, float] | None:
    landmark = landmarks.get(landmark_name)
    if landmark is None:
        return None
    x_px = landmark.get("x_px")
    y_px = landmark.get("y_px")
    if x_px is None or y_px is None:
        return None
    return float(x_px), float(y_px)


def _compute_velocity(
    current_point: tuple[float, float] | None,
    frame_time_seconds: float,
    previous_state: tuple[tuple[float, float], float] | None,
) -> float | None:
    if current_point is None or previous_state is None:
        return None

    previous_point, previous_time_seconds = previous_state
    delta_time = frame_time_seconds - previous_time_seconds
    if delta_time <= 1e-9:
        return None

    delta_x = current_point[0] - previous_point[0]
    delta_y = current_point[1] - previous_point[1]
    return math.hypot(delta_x, delta_y) / delta_time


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


def _vertical_delta(
    shoulder: tuple[float, float] | None,
    wrist: tuple[float, float] | None,
) -> float | None:
    if shoulder is None or wrist is None:
        return None
    return shoulder[1] - wrist[1]


def _compute_angle(
    shoulder: tuple[float, float] | None,
    elbow: tuple[float, float] | None,
    wrist: tuple[float, float] | None,
) -> float | None:
    if shoulder is None or elbow is None or wrist is None:
        return None

    upper_arm = (shoulder[0] - elbow[0], shoulder[1] - elbow[1])
    forearm = (wrist[0] - elbow[0], wrist[1] - elbow[1])

    upper_norm = math.hypot(*upper_arm)
    forearm_norm = math.hypot(*forearm)
    if upper_norm <= 1e-9 or forearm_norm <= 1e-9:
        return None

    dot_product = upper_arm[0] * forearm[0] + upper_arm[1] * forearm[1]
    cosine = max(-1.0, min(1.0, dot_product / (upper_norm * forearm_norm)))
    return math.degrees(math.acos(cosine))


def format_timestamp(total_seconds: float) -> str:
    total_milliseconds = int(round(total_seconds * 1000))
    hours, remainder = divmod(total_milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, milliseconds = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


def _round_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    return round(float(value), 6)


def _utc_now() -> str:
    return datetime.now(tz=UTC).isoformat()
