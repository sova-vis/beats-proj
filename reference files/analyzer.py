"""
Video analyzer for frame extraction and pose inference.

This module handles:
1. Video file loading and validation
2. Frame extraction at target FPS
3. Pose estimation using MediaPipe Tasks API (0.10.30+)
4. Move classification per frame
5. Storage of frame metadata (no images stored)
6. Annotated video export with pose visualization

The analyzer processes videos in a single pass, extracting frames
at approximately the target FPS while maintaining timestamp accuracy.
"""

import cv2
import numpy as np
import math
import copy
from typing import List, Optional, NamedTuple, Generator, Tuple, Dict, Any, TYPE_CHECKING
from pathlib import Path

if TYPE_CHECKING:
    from .debug_manager import DebugContext

# MediaPipe Tasks API (new API for MediaPipe 0.10.30+)
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from .config import (
    PROCESSING_FPS,
    POSE_MODEL_COMPLEXITY,
    POSE_MIN_DETECTION_CONFIDENCE,
    POSE_MIN_TRACKING_CONFIDENCE,
    LandmarkIndex,
    MoveLabel,
    MIN_FRAMES_REQUIRED,
    BEAT_WINDOWS,
    DetectionThresholds,
    DEFAULT_THRESHOLDS,
    RELAXED_THRESHOLDS,
    ADAPTIVE_THRESHOLDS_ENABLED,
    PROBE_FRAMES,
    PROBE_POSE_SUCCESS_RATE_THRESHOLD,
    PROBE_AVG_CONFIDENCE_THRESHOLD,
    PROBE_SAMPLING_STRATEGY,
    PROBE_SCORING_WINDOW_FRACTION,
    ANNOTATION_FLASH_DURATION,
    PERFECT_HIT_THRESHOLD,
    CONSECUTIVE_PERFECT_INTERVAL,
    CONSECUTIVE_GOOD_INTERVAL,
    TEMPORAL_SMOOTHING_ENABLED,
    TEMPORAL_SMOOTHING_MAX_CONSECUTIVE,
    TEMPORAL_SMOOTHING_MAX_HOLD_SECONDS,
    TEMPORAL_FILL_MAX_CONFIDENCE,
    VIDEO_QUALITY_CHECK_ENABLED,
    VIDEO_QUALITY_MIN_WIDTH,
    VIDEO_QUALITY_MIN_HEIGHT,
    VIDEO_QUALITY_MIN_BRIGHTNESS,
    VIDEO_QUALITY_MAX_BRIGHTNESS,
    VIDEO_QUALITY_MIN_CONTRAST,
    VIDEO_QUALITY_SAMPLE_FRAMES,
    PREPROCESS_VIDEO_MODE,
    PREPROCESS_GAMMA_DARK,
    PREPROCESS_CONTRAST_CLIP_PERCENT,
    POSE_MODEL_PATH,
    POSE_VIDEO_MODE_ENABLED,
    POSE_REACQUIRE_ENABLED,
    POSE_REACQUIRE_AFTER_CONSECUTIVE_FAILURES,
    POSE_REACQUIRE_RETRY_EVERY_FRAMES,
    STATS_MIN_CONF,
    STATS_TELEPORT_PX,
    STATS_FRAME_STRIDE,
    STATS_MAX_FRAMES,
    LANDMARK_STABILIZATION_ENABLED,
    LANDMARK_CONF_MIN_UPDATE,
    LANDMARK_SMOOTHING_ALPHA_BASE,
    LANDMARK_SMOOTHING_ALPHA_FAST,
    LANDMARK_SPEED_PX_FAST,
    LANDMARK_SPEED_PX_VERY_FAST,
    LANDMARK_WRIST_ALPHA_BASE,
    LANDMARK_WRIST_ALPHA_FAST,
    LANDMARK_TELEPORT_PX,
    LANDMARK_TELEPORT_PX_DEFAULT,
    LANDMARK_TELEPORT_PX_WRIST,
    LANDMARK_TELEPORT_PX_ELBOW,
    LANDMARK_TELEPORT_PX_SHOULDER,
    LANDMARK_TELEPORT_PX_HIP,
    LANDMARK_CLAMP_TELEPORTS,
    LANDMARK_TELEPORT_REJECT_ONLY_IF_LOW_CONF,
    LANDMARK_TELEPORT_REJECT_CONF_MAX,
    LANDMARK_MAX_HOLD_FRAMES,
    LANDMARK_HIDE_AFTER_MISS_FRAMES,
    LANDMARK_REACQUIRE_AFTER_HIDE,
    LANDMARK_CONF_MODE,
    STABILIZATION_DEBUG,
    STABILIZATION_DEBUG_EVERY_N_FRAMES,
    STAB_ENABLED,
    STAB_POSE_MISSING_HOLD_FRAMES,
    STAB_POSE_MISSING_HIDE_AFTER,
    STAB_REACQUIRE_BLEND_FRAMES,
    STAB_REACQUIRE_MAX_JUMP_PX,
    STAB_CONF_MIN_UPDATE,
    STAB_TELEPORT_PX_DEFAULT,
    STAB_TELEPORT_PX_WRIST,
    STAB_TELEPORT_PX_ELBOW,
    STAB_TELEPORT_PX_SHOULDER,
    STAB_TELEPORT_PX_HIP,
    STAB_TELEPORT_REJECT_ONLY_IF_LOW_CONF,
    STAB_TELEPORT_REJECT_CONF_MAX,
    STAB_DEBUG,
    STAB_DEBUG_EVERY_N_FRAMES,
    POSE_CONTINUITY_ENABLED,
    POSE_CENTER_JUMP_PX,
    POSE_CENTER_JUMP_PX_REACQUIRE,
    POSE_SIZE_RATIO_MIN,
    POSE_SIZE_RATIO_MAX,
    POSE_ACCEPT_MIN_KEYPOINTS,
    POSE_LOCK_BETA,
    POSE_REACQUIRE_STREAK,
    POSE_UNLOCK_BAD_STREAK,
    POSE_CONTINUITY_DEBUG,
    POSE_CONTINUITY_DEBUG_EVERY_N,
    MIN_TIMING_SCORE,
    ANNOTATION_END_SUMMARY_ENABLED,
    ANNOTATION_END_SUMMARY_DURATION_SEC,
    ANNOTATION_SHOW_BODY,
)
from .pose_utils import (
    Landmark,
    NormalizedPose,
    normalize_pose,
)
from .move_classifier import classify_move, ClassificationResult


# Path to the pose landmarker model file
MODEL_PATH = str(POSE_MODEL_PATH)


def conf(lm) -> float:
    """
    Unified confidence helper for MediaPipe Tasks landmarks.

    Uses presence when available (preferred for Tasks API), falls back
    to visibility, and finally 1.0 if neither exists. This helper is
    used by both stats instrumentation and landmark stabilization, but
    never changes how scoring or classification thresholds are applied.
    """
    if lm is None:
        return 0.0
    # Optional mode hook if we ever want alternatives
    if LANDMARK_CONF_MODE == "presence_first":
        if hasattr(lm, "presence") and lm.presence is not None:
            return float(lm.presence)
        if hasattr(lm, "visibility") and lm.visibility is not None:
            return float(lm.visibility)
        return 1.0
    # Fallback: old-style visibility-only
    if hasattr(lm, "visibility") and lm.visibility is not None:
        return float(lm.visibility)
    return 1.0


class FrameData(NamedTuple):
    """Metadata for a single processed frame."""
    timestamp: float              # Time in seconds from video start
    frame_number: int             # Original frame number in video
    move: str                     # Detected move label
    confidence: float             # Classification confidence (0..1)
    classification_details: dict  # Detailed breakdown for debugging


class VideoInfo(NamedTuple):
    """Basic information about a video file."""
    path: str
    filename: str
    fps: float
    frame_count: int
    duration: float  # in seconds
    width: int
    height: int


class LandmarksWrapper:
    """
    Wrapper to make new MediaPipe Tasks landmarks compatible with old API.

    The new Tasks API returns landmarks in a different format than the old
    solutions API. This wrapper provides a compatible interface.
    """
    def __init__(self, pose_landmarks):
        """
        Args:
            pose_landmarks: List of NormalizedLandmark from PoseLandmarkerResult
        """
        self.landmark = pose_landmarks


def extract_landmark_from_tasks(landmarks_wrapper, index: int) -> Optional[Landmark]:
    """
    Extract a landmark from MediaPipe Tasks pose results.

    The new Tasks API has both 'visibility' (not occluded) and 'presence'
    (landmark is in frame). We use presence as confidence since it's more
    reliable for dance pose detection.

    Args:
        landmarks_wrapper: LandmarksWrapper containing pose landmarks
        index: Landmark index (use LandmarkIndex constants)

    Returns:
        Landmark object or None if extraction fails
    """
    try:
        if landmarks_wrapper is None or landmarks_wrapper.landmark is None:
            return None
        lm = landmarks_wrapper.landmark[index]

        # Tasks API has both visibility and presence
        # presence = confidence landmark is in frame (more reliable)
        # visibility = confidence landmark is not occluded
        # Use presence as primary confidence, fall back to visibility
        if hasattr(lm, 'presence') and lm.presence is not None:
            confidence = lm.presence
        elif hasattr(lm, 'visibility') and lm.visibility is not None:
            confidence = lm.visibility
        else:
            confidence = 1.0  # Default to high confidence if not available

        return Landmark(
            x=lm.x,
            y=lm.y,
            visibility=confidence
        )
    except (IndexError, AttributeError):
        return None


class VideoAnalyzer:
    """
    Analyzes dance videos for pose estimation and move classification.

    This class encapsulates the video processing pipeline:
    1. Load video and extract metadata
    2. Initialize MediaPipe Pose Landmarker (Tasks API)
    3. Process frames at target FPS
    4. Classify moves for each frame
    5. Return structured frame data

    Usage:
        analyzer = VideoAnalyzer()
        video_info, frames, extra_info = analyzer.analyze_video("video1.mp4")
    """

    def __init__(self):
        """Initialize the video analyzer with MediaPipe Pose Landmarker."""
        # Check if model file exists
        model_path = Path(MODEL_PATH)
        if not model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe model not found: {MODEL_PATH}\n"
                "Download it with:\n"
                "curl -L -o pose_landmarker.task "
                "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
            )

        # Create Pose Landmarker options
        base_options = python.BaseOptions(model_asset_path=str(model_path))
        running_mode = (
            vision.RunningMode.VIDEO
            if POSE_VIDEO_MODE_ENABLED
            else vision.RunningMode.IMAGE
        )
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=running_mode,
            num_poses=1,
            min_pose_detection_confidence=POSE_MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=POSE_MIN_TRACKING_CONFIDENCE,
            output_segmentation_masks=False
        )

        self.landmarker = vision.PoseLandmarker.create_from_options(options)
        self._video_mode_enabled = running_mode == vision.RunningMode.VIDEO
        self._last_video_timestamp_ms = -1
        self._pose_fail_streak = 0
        self.landmarker_reacquire = None
        if self._video_mode_enabled and POSE_REACQUIRE_ENABLED:
            reacquire_options = vision.PoseLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                num_poses=1,
                min_pose_detection_confidence=POSE_MIN_DETECTION_CONFIDENCE,
                min_tracking_confidence=POSE_MIN_TRACKING_CONFIDENCE,
                output_segmentation_masks=False,
            )
            self.landmarker_reacquire = vision.PoseLandmarker.create_from_options(
                reacquire_options
            )

    def __del__(self):
        """Clean up MediaPipe resources."""
        if hasattr(self, 'landmarker'):
            self.landmarker.close()
        if hasattr(self, "landmarker_reacquire") and self.landmarker_reacquire is not None:
            self.landmarker_reacquire.close()

    def _reset_pose_runtime_state(self) -> None:
        """Reset runtime state used by VIDEO-mode inference and reacquire logic."""
        self._last_video_timestamp_ms = -1
        self._pose_fail_streak = 0

    # ------------------------------------------------------------------
    # Internal helpers for stats / instrumentation
    # ------------------------------------------------------------------

    def _detect_pose_landmarks(self, frame):
        """
        Detect raw pose landmarks from a frame using the MediaPipe Tasks API.

        This helper is used only for stats collection and does not change
        the detection or classification behavior used elsewhere.
        """
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Detect pose
        if self._video_mode_enabled:
            timestamp_ms = max(0, self._last_video_timestamp_ms + 1)
            result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
            self._last_video_timestamp_ms = timestamp_ms
        else:
            result = self.landmarker.detect(mp_image)

        if not result.pose_landmarks or len(result.pose_landmarks) == 0:
            return None

        # Return first person's landmarks (NormalizedLandmark list)
        return result.pose_landmarks[0]

    def get_video_info(self, video_path: str) -> Optional[VideoInfo]:
        """
        Get basic information about a video file.

        Args:
            video_path: Path to the video file

        Returns:
            VideoInfo object or None if video cannot be opened
        """
        path = Path(video_path)
        if not path.exists():
            print(f"Error: Video file not found: {video_path}")
            return None

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            print(f"Error: Cannot open video file: {video_path}")
            return None

        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            # Calculate duration
            duration = frame_count / fps if fps > 0 else 0

            return VideoInfo(
                path=str(path),
                filename=path.name,
                fps=fps,
                frame_count=frame_count,
                duration=duration,
                width=width,
                height=height
            )
        finally:
            cap.release()

    def collect_pose_stats(
        self,
        video_path: str,
        frame_stride: int = STATS_FRAME_STRIDE,
        max_frames: int = STATS_MAX_FRAMES,
        min_conf: float = STATS_MIN_CONF,
        teleport_px: float = STATS_TELEPORT_PX,
    ) -> Optional[Dict[str, Any]]:
        """
        Collect lightweight pose/landmark baseline stats for a video.

        This method is used by the stats-only CLI mode and is intentionally
        isolated from the scoring / beat / annotation pipeline. It runs pose
        extraction with the same MediaPipe Tasks model but only records
        aggregate and per-frame statistics.
        """
        self._reset_pose_runtime_state()
        video_info = self.get_video_info(video_path)
        if video_info is None:
            return None

        path = Path(video_path)

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            print(f"Error: Cannot open video file for stats: {video_path}")
            return None

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or video_info.width
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or video_info.height

        # Keypoints to track (MediaPipe Pose indices)
        keypoints = {
            "NOSE": 0,
            "LEFT_SHOULDER": 11,
            "RIGHT_SHOULDER": 12,
            "LEFT_ELBOW": 13,
            "RIGHT_ELBOW": 14,
            "LEFT_WRIST": 15,
            "RIGHT_WRIST": 16,
            "LEFT_HIP": 23,
            "RIGHT_HIP": 24,
        }

        # Per-keypoint accumulators
        per_kp: Dict[str, Dict[str, float]] = {}
        for name in keypoints.keys():
            per_kp[name] = {
                "count": 0.0,
                "conf_sum": 0.0,
                "low_conf_count": 0.0,
                "delta_sum": 0.0,
                "delta_count": 0.0,
                "max_delta_px": 0.0,
                "teleport_count": 0.0,
            }

        # Previous high-confidence positions (per keypoint)
        prev_points: Dict[str, Tuple[float, float, float]] = {}

        frames_stats: List[Dict[str, Any]] = []
        processed_indices: List[int] = []

        processed_frames = 0
        pose_detected_frames = 0
        pose_missing_frames = 0

        sum_motion_over_detected = 0.0
        motion_frames_over_detected = 0
        max_motion_px_global = 0.0
        teleport_like_frames_count = 0

        frame_idx = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_stride <= 0:
                    stride = 1
                else:
                    stride = frame_stride

                if frame_idx % stride != 0:
                    frame_idx += 1
                    continue

                if max_frames > 0 and processed_frames >= max_frames:
                    break

                pose_landmarks = self._detect_pose_landmarks(frame)
                pose_detected = pose_landmarks is not None

                avg_conf_vals: List[float] = []
                per_frame_deltas: List[float] = []
                max_delta_this_frame = 0.0

                if pose_detected:
                    pose_detected_frames += 1

                    for name, idx in keypoints.items():
                        try:
                            lm = pose_landmarks[idx]
                        except (IndexError, TypeError):
                            continue

                        c = conf(lm)
                        avg_conf_vals.append(c)

                        kp_stats = per_kp[name]
                        kp_stats["count"] += 1.0
                        kp_stats["conf_sum"] += c
                        if c < min_conf:
                            kp_stats["low_conf_count"] += 1.0

                        x_px = float(lm.x) * frame_w
                        y_px = float(lm.y) * frame_h

                        prev = prev_points.get(name)
                        if prev is not None:
                            prev_x, prev_y, prev_c = prev
                            if prev_c >= min_conf and c >= min_conf:
                                dx = x_px - prev_x
                                dy = y_px - prev_y
                                dist = math.hypot(dx, dy)
                                kp_stats["delta_sum"] += dist
                                kp_stats["delta_count"] += 1.0
                                if dist > kp_stats["max_delta_px"]:
                                    kp_stats["max_delta_px"] = dist
                                if dist > teleport_px:
                                    kp_stats["teleport_count"] += 1.0
                                per_frame_deltas.append(dist)
                                if dist > max_delta_this_frame:
                                    max_delta_this_frame = dist

                        prev_points[name] = (x_px, y_px, c)

                else:
                    pose_missing_frames += 1

                avg_conf_keypoints = (
                    sum(avg_conf_vals) / len(avg_conf_vals) if avg_conf_vals else 0.0
                )
                motion_px = (
                    sum(per_frame_deltas) / len(per_frame_deltas)
                    if per_frame_deltas
                    else 0.0
                )

                if pose_detected and per_frame_deltas:
                    sum_motion_over_detected += motion_px
                    motion_frames_over_detected += 1

                if max_delta_this_frame > max_motion_px_global:
                    max_motion_px_global = max_delta_this_frame

                teleport_like = max_delta_this_frame > teleport_px
                if teleport_like:
                    teleport_like_frames_count += 1

                frames_stats.append(
                    {
                        "frame_idx": frame_idx,
                        "pose_detected": bool(pose_detected),
                        "frame_w": frame_w,
                        "frame_h": frame_h,
                        "avg_conf_keypoints": avg_conf_keypoints,
                        "motion_px": motion_px,
                        "max_motion_px": max_delta_this_frame,
                        "teleport_like": teleport_like,
                    }
                )
                processed_indices.append(frame_idx)

                processed_frames += 1
                frame_idx += 1
        finally:
            cap.release()

        detect_rate = (
            float(pose_detected_frames) / float(processed_frames)
            if processed_frames > 0
            else 0.0
        )
        avg_motion_over_detected = (
            sum_motion_over_detected / float(motion_frames_over_detected)
            if motion_frames_over_detected > 0
            else 0.0
        )

        # Finalize per-keypoint stats
        per_keypoint_output: Dict[str, Dict[str, float]] = {}
        for name, accum in per_kp.items():
            count = accum["count"]
            delta_count = accum["delta_count"]
            per_keypoint_output[name] = {
                "avg_conf": (accum["conf_sum"] / count) if count > 0 else 0.0,
                "low_conf_rate": (accum["low_conf_count"] / count)
                if count > 0
                else 0.0,
                "avg_delta_px": (accum["delta_sum"] / delta_count)
                if delta_count > 0
                else 0.0,
                "max_delta_px": accum["max_delta_px"],
                "teleport_count": accum["teleport_count"],
            }

        stats_payload: Dict[str, Any] = {
            "video_info": {
                "path": video_info.path,
                "filename": video_info.filename,
                "fps": video_info.fps,
                "frame_count": video_info.frame_count,
                "duration": video_info.duration,
                "width": video_info.width,
                "height": video_info.height,
            },
            "config_used": {
                "STATS_MIN_CONF": min_conf,
                "STATS_TELEPORT_PX": teleport_px,
                "STATS_FRAME_STRIDE": frame_stride,
                "STATS_MAX_FRAMES": max_frames,
            },
            "summary": {
                "processed_frames": processed_frames,
                "total_frames": total_frames,
                "pose_detected_frames": pose_detected_frames,
                "pose_missing_frames": pose_missing_frames,
                "detect_rate": detect_rate,
                "avg_motion_px_over_detected": avg_motion_over_detected,
                "max_motion_px_global": max_motion_px_global,
                "teleport_like_frames_count": teleport_like_frames_count,
            },
            "per_keypoint": per_keypoint_output,
            "processed_frame_indices": processed_indices,
            "frames": frames_stats,
        }

        return stats_payload

    def _extract_pose(
        self,
        frame,
        timestamp_s: Optional[float] = None,
    ) -> Tuple[Optional[NormalizedPose], Optional[LandmarksWrapper], Optional[str]]:
        """
        Extract normalized pose from a video frame.

        Args:
            frame: BGR image from OpenCV
            timestamp_s: Optional frame timestamp in seconds (used in VIDEO mode)

        Returns:
            Tuple of (NormalizedPose, LandmarksWrapper, extraction_failure_reason).
            On success: (pose, wrapper, None). On failure: (None, None or wrapper, "no_pose_detected" or "missing_landmarks").
        """
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        try:
            # Detect pose. In VIDEO mode, gracefully fallback to IMAGE-mode detect
            # when detect_for_video errors so we do not hard-fail entire windows.
            if self._video_mode_enabled:
                if timestamp_s is None:
                    timestamp_ms = max(0, self._last_video_timestamp_ms + 1)
                else:
                    timestamp_ms = int(round(float(timestamp_s) * 1000.0))
                if timestamp_ms <= self._last_video_timestamp_ms:
                    timestamp_ms = self._last_video_timestamp_ms + 1
                try:
                    result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
                    self._last_video_timestamp_ms = timestamp_ms
                except Exception:
                    # Fallback path for unstable VIDEO-mode inference on some clips.
                    # Prefer dedicated IMAGE-mode detector when configured.
                    if self.landmarker_reacquire is not None:
                        result = self.landmarker_reacquire.detect(mp_image)
                    else:
                        result = self.landmarker.detect(mp_image)
            else:
                result = self.landmarker.detect(mp_image)

            # Check if pose was detected
            if not result.pose_landmarks or len(result.pose_landmarks) == 0:
                self._pose_fail_streak += 1
                if (
                    self._video_mode_enabled
                    and POSE_REACQUIRE_ENABLED
                    and self.landmarker_reacquire is not None
                    and self._pose_fail_streak >= POSE_REACQUIRE_AFTER_CONSECUTIVE_FAILURES
                    and (
                        (self._pose_fail_streak - POSE_REACQUIRE_AFTER_CONSECUTIVE_FAILURES)
                        % max(1, POSE_REACQUIRE_RETRY_EVERY_FRAMES)
                        == 0
                    )
                ):
                    reacquire_result = self.landmarker_reacquire.detect(mp_image)
                    if reacquire_result.pose_landmarks and len(reacquire_result.pose_landmarks) > 0:
                        result = reacquire_result
                    else:
                        return None, None, "no_pose_detected"
                else:
                    return None, None, "no_pose_detected"
            self._pose_fail_streak = 0

            # Get first person's landmarks
            pose_landmarks = result.pose_landmarks[0]
            landmarks_wrapper = LandmarksWrapper(pose_landmarks)

            # Extract required landmarks
            left_shoulder = extract_landmark_from_tasks(landmarks_wrapper, LandmarkIndex.LEFT_SHOULDER)
            right_shoulder = extract_landmark_from_tasks(landmarks_wrapper, LandmarkIndex.RIGHT_SHOULDER)
            left_elbow = extract_landmark_from_tasks(landmarks_wrapper, LandmarkIndex.LEFT_ELBOW)
            right_elbow = extract_landmark_from_tasks(landmarks_wrapper, LandmarkIndex.RIGHT_ELBOW)
            left_wrist = extract_landmark_from_tasks(landmarks_wrapper, LandmarkIndex.LEFT_WRIST)
            right_wrist = extract_landmark_from_tasks(landmarks_wrapper, LandmarkIndex.RIGHT_WRIST)

            # Check all landmarks were extracted
            if any(lm is None for lm in [
                left_shoulder, right_shoulder,
                left_elbow, right_elbow,
                left_wrist, right_wrist
            ]):
                return None, landmarks_wrapper, "missing_landmarks"

            # Normalize pose
            normalized = normalize_pose(
                left_shoulder, right_shoulder,
                left_elbow, right_elbow,
                left_wrist, right_wrist
            )

            return normalized, landmarks_wrapper, None
        except Exception:
            return None, None, "landmarker_error"

    def _landmarks_wrapper_to_pose(
        self, landmarks_wrapper: "LandmarksWrapper"
    ) -> Optional[NormalizedPose]:
        """
        Extract NormalizedPose from an existing LandmarksWrapper (no detection).
        Used by temporal smoothing to classify from last valid pose when current frame fails.
        Returns None if any required landmark is missing.
        """
        if landmarks_wrapper is None:
            return None
        left_shoulder = extract_landmark_from_tasks(
            landmarks_wrapper, LandmarkIndex.LEFT_SHOULDER
        )
        right_shoulder = extract_landmark_from_tasks(
            landmarks_wrapper, LandmarkIndex.RIGHT_SHOULDER
        )
        left_elbow = extract_landmark_from_tasks(
            landmarks_wrapper, LandmarkIndex.LEFT_ELBOW
        )
        right_elbow = extract_landmark_from_tasks(
            landmarks_wrapper, LandmarkIndex.RIGHT_ELBOW
        )
        left_wrist = extract_landmark_from_tasks(
            landmarks_wrapper, LandmarkIndex.LEFT_WRIST
        )
        right_wrist = extract_landmark_from_tasks(
            landmarks_wrapper, LandmarkIndex.RIGHT_WRIST
        )
        if any(
            lm is None
            for lm in [
                left_shoulder,
                right_shoulder,
                left_elbow,
                right_elbow,
                left_wrist,
                right_wrist,
            ]
        ):
            return None
        return normalize_pose(
            left_shoulder,
            right_shoulder,
            left_elbow,
            right_elbow,
            left_wrist,
            right_wrist,
        )

    def _looks_out_of_frame_failure(
        self,
        landmarks_wrapper: Optional["LandmarksWrapper"],
    ) -> bool:
        """
        Heuristic for pose failures caused by the subject moving out of frame.

        Uses raw required-landmark coordinates plus confidence to distinguish
        edge-of-frame failures from generic low-confidence failures.
        """
        if landmarks_wrapper is None or getattr(landmarks_wrapper, "landmark", None) is None:
            return False
        lms = landmarks_wrapper.landmark or []
        if not lms:
            return False

        required = [
            LandmarkIndex.LEFT_SHOULDER,
            LandmarkIndex.RIGHT_SHOULDER,
            LandmarkIndex.LEFT_ELBOW,
            LandmarkIndex.RIGHT_ELBOW,
            LandmarkIndex.LEFT_WRIST,
            LandmarkIndex.RIGHT_WRIST,
        ]
        edge_margin = 0.03
        low_conf_threshold = 0.25

        valid = 0
        edge_like = 0
        low_conf = 0
        for idx in required:
            if idx >= len(lms):
                continue
            lm = lms[idx]
            if lm is None:
                continue
            valid += 1
            c = conf(lm)
            if c < low_conf_threshold:
                low_conf += 1
            x = float(getattr(lm, "x", 0.0))
            y = float(getattr(lm, "y", 0.0))
            out_of_bounds = (x < 0.0 or x > 1.0 or y < 0.0 or y > 1.0)
            near_edge = (
                x <= edge_margin or x >= (1.0 - edge_margin)
                or y <= edge_margin or y >= (1.0 - edge_margin)
            )
            if out_of_bounds or (near_edge and c < 0.35):
                edge_like += 1

        if valid == 0:
            return False
        if edge_like >= 2 and low_conf >= 1:
            return True
        return edge_like == valid and valid >= 1

    def _infer_pose_failure_reason(
        self,
        extraction_failure_reason: Optional[str],
        landmarks_wrapper: Optional["LandmarksWrapper"],
        classification: ClassificationResult,
    ) -> Optional[str]:
        """Normalize pose failure reasons used by debug and blackout policy."""
        if classification.move != MoveLabel.UNKNOWN:
            return None
        details = classification.details or {}
        if details.get("temporal_fill"):
            return None

        if extraction_failure_reason == "no_pose_detected":
            return "no_pose_detected"
        if extraction_failure_reason == "landmarker_error":
            return "landmarker_error"
        if extraction_failure_reason == "missing_landmarks":
            return "out_of_frame" if self._looks_out_of_frame_failure(landmarks_wrapper) else "low_confidence"

        reason = details.get("reason")
        if reason == "low_landmark_confidence":
            return "out_of_frame" if self._looks_out_of_frame_failure(landmarks_wrapper) else "low_confidence"
        if reason == "pose_extraction_failed":
            if extraction_failure_reason in {"no_pose_detected", "landmarker_error"}:
                return extraction_failure_reason
            return "low_confidence"
        return None

    def _attach_pose_failure_reason(
        self,
        classification: ClassificationResult,
        extraction_failure_reason: Optional[str],
        landmarks_wrapper: Optional["LandmarksWrapper"],
    ) -> ClassificationResult:
        """Add normalized pose_failure_reason to UNKNOWN frame details (additive)."""
        pose_failure_reason = self._infer_pose_failure_reason(
            extraction_failure_reason,
            landmarks_wrapper,
            classification,
        )
        if pose_failure_reason is None:
            return classification
        details = dict(classification.details or {})
        details.setdefault("pose_failure_reason", pose_failure_reason)
        return ClassificationResult(
            move=classification.move,
            confidence=classification.confidence,
            details=details,
        )

    def _in_scoring_window(
        self,
        timestamp: float,
        beat_windows: Optional[List[Tuple[float, float]]] = None,
    ) -> bool:
        """Return True if timestamp falls inside any beat window. Uses config BEAT_WINDOWS when beat_windows is None."""
        use = beat_windows if beat_windows is not None else BEAT_WINDOWS
        return any(
            start <= timestamp <= end
            for start, end in use
        )

    def _probe_video_quality(
        self,
        video_path: str,
        beat_windows: Optional[List[Tuple[float, float]]] = None,
    ) -> dict:
        """
        Sample frames according to PROBE_SAMPLING_STRATEGY to estimate pose quality.
        Used to choose default vs relaxed detection thresholds (adaptive thresholds).

        When strategy is scoring_window or start_and_scoring, uses beat_windows if
        provided, else config BEAT_WINDOWS, so probe and scoring use the same windows.

        Strategies:
          start - first PROBE_FRAMES from start of video
          spread - PROBE_FRAMES evenly spread across full duration
          scoring_window - PROBE_FRAMES only within beat windows
          start_and_scoring - mix of start + scoring window (PROBE_SCORING_WINDOW_FRACTION)

        Returns:
            Dict with pose_success_count, probe_frame_count, pose_success_rate,
            avg_min_confidence, sampling_strategy, and optionally probe_windows_used.
        """
        self._reset_pose_runtime_state()
        strategy = (PROBE_SAMPLING_STRATEGY or "start").strip().lower()
        if strategy not in ("start", "spread", "scoring_window", "start_and_scoring"):
            strategy = "start"

        use_windows = beat_windows if beat_windows is not None else BEAT_WINDOWS
        if strategy in ("scoring_window", "start_and_scoring"):
            print(f"  Probe windows used: {use_windows}")

        success_count = 0
        min_confidences: List[float] = []
        frame_count = 0

        video_info = self.get_video_info(video_path)
        duration = video_info.duration if video_info else 0.0

        if strategy == "start":
            for frame, _ts, _num in self._frames_generator(video_path, PROCESSING_FPS):
                if frame_count >= PROBE_FRAMES:
                    break
                pose, _, _ = self._extract_pose(frame, timestamp_s=_ts)
                if pose is not None:
                    success_count += 1
                    min_confidences.append(pose.min_confidence)
                frame_count += 1
            rate = success_count / frame_count if frame_count else 0.0
            avg_conf = (
                sum(min_confidences) / len(min_confidences)
                if min_confidences else 0.0
            )
            return self._probe_result(
                success_count, frame_count, rate, avg_conf, "start"
            )

        elif strategy == "spread" and duration > 0:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return self._probe_result(0, 0, 0.0, 0.0, "spread")
            try:
                for i in range(PROBE_FRAMES):
                    pos_sec = duration * (i + 0.5) / PROBE_FRAMES
                    cap.set(cv2.CAP_PROP_POS_MSEC, pos_sec * 1000)
                    ret, frame = cap.read()
                    if not ret:
                        continue
                    frame_count += 1
                    pose, _, _ = self._extract_pose(frame, timestamp_s=pos_sec)
                    if pose is not None:
                        success_count += 1
                        min_confidences.append(pose.min_confidence)
            finally:
                cap.release()
            rate = success_count / frame_count if frame_count else 0.0
            avg_conf = (
                sum(min_confidences) / len(min_confidences)
                if min_confidences else 0.0
            )
            return self._probe_result(
                success_count, frame_count, rate, avg_conf, "spread"
            )

        elif strategy == "scoring_window":
            for frame, ts, _num in self._frames_generator(video_path, PROCESSING_FPS):
                if frame_count >= PROBE_FRAMES:
                    break
                if not self._in_scoring_window(ts, use_windows):
                    continue
                frame_count += 1
                pose, _, _ = self._extract_pose(frame, timestamp_s=ts)
                if pose is not None:
                    success_count += 1
                    min_confidences.append(pose.min_confidence)
            rate = success_count / frame_count if frame_count else 0.0
            avg_conf = (
                sum(min_confidences) / len(min_confidences)
                if min_confidences else 0.0
            )
            return self._probe_result(
                success_count, frame_count, rate, avg_conf, "scoring_window",
                probe_windows_used=use_windows,
            )

        else:
            # start_and_scoring
            n_start = max(0, int(PROBE_FRAMES * (1.0 - PROBE_SCORING_WINDOW_FRACTION)))
            n_window = max(0, PROBE_FRAMES - n_start)

            # Pass 1: first n_start frames from start
            for frame, _ts, _num in self._frames_generator(video_path, PROCESSING_FPS):
                if frame_count >= n_start:
                    break
                pose, _, _ = self._extract_pose(frame, timestamp_s=_ts)
                if pose is not None:
                    success_count += 1
                    min_confidences.append(pose.min_confidence)
                frame_count += 1

            # Pass 2: up to n_window frames inside scoring window
            window_count = 0
            for frame, ts, _num in self._frames_generator(video_path, PROCESSING_FPS):
                if window_count >= n_window:
                    break
                if not self._in_scoring_window(ts, use_windows):
                    continue
                window_count += 1
                frame_count += 1
                pose, _, _ = self._extract_pose(frame, timestamp_s=ts)
                if pose is not None:
                    success_count += 1
                    min_confidences.append(pose.min_confidence)

            rate = success_count / frame_count if frame_count else 0.0
            avg_conf = (
                sum(min_confidences) / len(min_confidences)
                if min_confidences else 0.0
            )
            return self._probe_result(
                success_count, frame_count, rate, avg_conf, "start_and_scoring",
                probe_windows_used=use_windows,
            )

    def _probe_result(
        self,
        success_count: int,
        frame_count: int,
        rate: float,
        avg_conf: float,
        sampling_strategy: str,
        probe_windows_used: Optional[List[Tuple[float, float]]] = None,
    ) -> dict:
        """Build probe stats dict with optional sampling_strategy and probe_windows_used."""
        out = {
            "pose_success_count": success_count,
            "probe_frame_count": frame_count,
            "pose_success_rate": round(rate, 4),
            "avg_min_confidence": round(avg_conf, 4),
            "sampling_strategy": sampling_strategy,
        }
        if probe_windows_used is not None:
            out["probe_windows_used"] = [[w[0], w[1]] for w in probe_windows_used]
        return out

    def _select_thresholds(self, probe_stats: dict) -> Tuple[DetectionThresholds, str]:
        """
        Choose default or relaxed thresholds based on probe stats.
        Returns (thresholds, "default" | "relaxed").
        """
        rate = probe_stats.get("pose_success_rate", 0.0)
        avg_conf = probe_stats.get("avg_min_confidence", 0.0)
        if rate < PROBE_POSE_SUCCESS_RATE_THRESHOLD or avg_conf < PROBE_AVG_CONFIDENCE_THRESHOLD:
            return RELAXED_THRESHOLDS, "relaxed"
        return DEFAULT_THRESHOLDS, "default"

    def _threshold_semantics_warning(
        self,
        thresholds: DetectionThresholds,
        mode: str,
    ) -> Optional[str]:
        """
        Warn when selected profile unexpectedly tightens punch gating semantics.
        """
        if mode != "relaxed":
            return None
        warnings_list: List[str] = []
        if thresholds.wrist_height_threshold > DEFAULT_THRESHOLDS.wrist_height_threshold:
            warnings_list.append(
                "relaxed.wrist_height_threshold is stricter than default"
            )
        if thresholds.arm_extension_threshold > DEFAULT_THRESHOLDS.arm_extension_threshold:
            warnings_list.append(
                "relaxed.arm_extension_threshold is stricter than default"
            )
        if thresholds.elbow_angle_threshold > DEFAULT_THRESHOLDS.elbow_angle_threshold:
            warnings_list.append(
                "relaxed.elbow_angle_threshold is stricter than default"
            )
        if not warnings_list:
            return None
        return "; ".join(warnings_list)

    def _frames_generator(
        self,
        video_path: str,
        target_fps: float
    ) -> Generator[tuple, None, None]:
        """
        Generate frames from video at approximately target FPS.

        This generator yields frames at regular time intervals based on
        the target FPS, rather than processing every frame. This reduces
        computation while maintaining temporal coverage.

        Args:
            video_path: Path to video file
            target_fps: Desired processing frame rate

        Yields:
            Tuple of (frame, timestamp, frame_number)
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return

        video_fps = cap.get(cv2.CAP_PROP_FPS)
        if video_fps <= 0:
            cap.release()
            return

        # Calculate frame skip interval
        # e.g., if video is 30 FPS and target is 15 FPS, skip every other frame
        frame_interval = video_fps / target_fps

        frame_number = 0
        next_process_frame = 0.0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Check if this frame should be processed
                if frame_number >= next_process_frame:
                    timestamp = frame_number / video_fps
                    yield frame, timestamp, frame_number
                    next_process_frame += frame_interval

                frame_number += 1
        finally:
            cap.release()

    def analyze_video(
        self,
        video_path: str,
        progress_callback=None,
        beat_windows: Optional[List[Tuple[float, float]]] = None,
    ) -> tuple:
        """
        Analyze a video and return frame data with move classifications.

        This is the main analysis function that processes the entire video
        and returns structured data about each processed frame.

        Args:
            video_path: Path to the video file
            progress_callback: Optional callback(current, total) for progress
            beat_windows: Optional windows for probe (scoring_window strategies); None = config BEAT_WINDOWS

        Returns:
            Tuple of (VideoInfo, List[FrameData], extra_info) or (None, [], None) on error
        """
        self._reset_pose_runtime_state()
        # Get video info
        video_info = self.get_video_info(video_path)
        if video_info is None:
            return None, [], None

        print(f"\nAnalyzing: {video_info.filename}")
        print(f"  Duration: {video_info.duration:.2f}s")
        print(f"  Video FPS: {video_info.fps:.2f}")
        print(f"  Processing at: {PROCESSING_FPS} FPS")

        # Video quality check (1.3): warn if quality may cause high UNKNOWN rates
        preprocess_mode = "none"
        quality_result: Optional[dict] = None
        if VIDEO_QUALITY_CHECK_ENABLED:
            from .video_quality import check_video_quality, print_quality_warnings
            quality_result = check_video_quality(
                video_path,
                min_width=VIDEO_QUALITY_MIN_WIDTH,
                min_height=VIDEO_QUALITY_MIN_HEIGHT,
                min_brightness=VIDEO_QUALITY_MIN_BRIGHTNESS,
                max_brightness=VIDEO_QUALITY_MAX_BRIGHTNESS,
                min_contrast=VIDEO_QUALITY_MIN_CONTRAST,
                sample_frames=VIDEO_QUALITY_SAMPLE_FRAMES,
            )
            print_quality_warnings(quality_result)
            if PREPROCESS_VIDEO_MODE and PREPROCESS_VIDEO_MODE.strip().lower() != "off":
                if PREPROCESS_VIDEO_MODE.strip().lower() == "auto":
                    preprocess_mode = quality_result.get("preprocess_suggest") or "none"
                elif PREPROCESS_VIDEO_MODE.strip().lower() in ("dark", "flat"):
                    preprocess_mode = PREPROCESS_VIDEO_MODE.strip().lower()
                if preprocess_mode != "none":
                    print(f"  Pre-processing: {preprocess_mode} (applied to each frame)")

        # Adaptive thresholds: probe then select default or relaxed
        thresholds: Optional[DetectionThresholds] = None
        extra_info: Optional[dict] = None
        if ADAPTIVE_THRESHOLDS_ENABLED:
            probe_stats = self._probe_video_quality(video_path, beat_windows=beat_windows)
            thresholds, mode = self._select_thresholds(probe_stats)
            semantics_warning = self._threshold_semantics_warning(thresholds, mode)
            extra_info = {
                "thresholds_used": {
                    "mode": mode,
                    "min_landmark_confidence": thresholds.min_landmark_confidence,
                    "arm_extension_threshold": thresholds.arm_extension_threshold,
                    "elbow_angle_threshold": thresholds.elbow_angle_threshold,
                    "wrist_height_threshold": thresholds.wrist_height_threshold,
                },
                "probe_stats": probe_stats,
            }
            if semantics_warning:
                extra_info["thresholds_used"]["semantics_warning"] = semantics_warning
            if quality_result is not None:
                extra_info["video_quality"] = quality_result
                extra_info["preprocess_mode"] = preprocess_mode
            sampling = probe_stats.get("sampling_strategy", "start")
            print(f"  Adaptive thresholds: {mode} (sampling={sampling}, pose_success_rate={probe_stats['pose_success_rate']:.2f}, avg_conf={probe_stats['avg_min_confidence']:.2f})")
            if semantics_warning:
                print(f"  Warning: adaptive threshold semantics changed ({semantics_warning})")
        elif quality_result is not None:
            extra_info = {
                "video_quality": quality_result,
                "preprocess_mode": preprocess_mode,
            }

        # Calculate expected number of frames
        expected_frames = int(video_info.duration * PROCESSING_FPS)
        print(f"  Expected frames: ~{expected_frames}")

        frame_data_list: List[FrameData] = []
        processed_count = 0
        last_valid_pose: Optional[NormalizedPose] = None
        last_valid_timestamp: Optional[float] = None
        consecutive_fill = 0

        # Process frames
        for frame, timestamp, frame_num in self._frames_generator(
            video_path, PROCESSING_FPS
        ):
            # Optional pre-processing (1.3) for dark or flat video
            if preprocess_mode != "none":
                from .video_quality import preprocess_frame
                frame = preprocess_frame(
                    frame,
                    preprocess_mode,
                    gamma=PREPROCESS_GAMMA_DARK,
                    contrast_clip_percent=PREPROCESS_CONTRAST_CLIP_PERCENT,
                )
            # Extract pose and classify move (with optional adaptive thresholds)
            pose, landmarks_wrapper, extraction_failure_reason = self._extract_pose(frame, timestamp_s=timestamp)

            # Temporal smoothing (1.2): fill from last valid pose when current fails (short gaps only)
            if pose is not None:
                last_valid_pose = pose
                last_valid_timestamp = timestamp
                consecutive_fill = 0
                classification = classify_move(pose, thresholds=thresholds)
            elif (
                TEMPORAL_SMOOTHING_ENABLED
                and last_valid_pose is not None
                and last_valid_timestamp is not None
                and (timestamp - last_valid_timestamp) <= TEMPORAL_SMOOTHING_MAX_HOLD_SECONDS
                and consecutive_fill < TEMPORAL_SMOOTHING_MAX_CONSECUTIVE
            ):
                consecutive_fill += 1
                classification = classify_move(last_valid_pose, thresholds=thresholds)
                confidence = min(classification.confidence, TEMPORAL_FILL_MAX_CONFIDENCE)
                classification = ClassificationResult(
                    move=classification.move,
                    confidence=confidence,
                    details={**classification.details, "temporal_fill": True},
                )
            else:
                classification = classify_move(None, thresholds=thresholds)
                if extraction_failure_reason is not None:
                    classification = ClassificationResult(
                        move=classification.move,
                        confidence=classification.confidence,
                        details={**classification.details, "extraction_reason": extraction_failure_reason},
                    )
            classification = self._attach_pose_failure_reason(
                classification,
                extraction_failure_reason,
                landmarks_wrapper,
            )

            # Store frame data (no image data stored)
            frame_data = FrameData(
                timestamp=timestamp,
                frame_number=frame_num,
                move=classification.move,
                confidence=classification.confidence,
                classification_details=classification.details
            )
            frame_data_list.append(frame_data)

            processed_count += 1

            # Progress callback
            if progress_callback and processed_count % 50 == 0:
                progress_callback(processed_count, expected_frames)

        print(f"  Processed frames: {len(frame_data_list)}")

        # Sanity check
        if len(frame_data_list) < MIN_FRAMES_REQUIRED:
            print(f"  Warning: Too few frames processed!")

        return video_info, frame_data_list, extra_info

    def analyze_video_with_progress(
        self,
        video_path: str,
        beat_windows: Optional[List[Tuple[float, float]]] = None,
    ) -> tuple:
        """
        Analyze video with tqdm progress bar (if available).

        Args:
            video_path: Path to video file
            beat_windows: Optional windows for probe (scoring_window strategies); None = config BEAT_WINDOWS

        Returns:
            Tuple of (VideoInfo, List[FrameData], extra_info or None)
        """
        self._reset_pose_runtime_state()
        try:
            from tqdm import tqdm

            video_info = self.get_video_info(video_path)
            if video_info is None:
                return None, [], None

            expected_frames = int(video_info.duration * PROCESSING_FPS)

            print(f"\nAnalyzing: {video_info.filename}")
            print(f"  Duration: {video_info.duration:.2f}s | FPS: {video_info.fps:.2f}")

            # Video quality check (1.3)
            preprocess_mode = "none"
            quality_result = None
            if VIDEO_QUALITY_CHECK_ENABLED:
                from .video_quality import check_video_quality, print_quality_warnings
                quality_result = check_video_quality(
                    video_path,
                    min_width=VIDEO_QUALITY_MIN_WIDTH,
                    min_height=VIDEO_QUALITY_MIN_HEIGHT,
                    min_brightness=VIDEO_QUALITY_MIN_BRIGHTNESS,
                    max_brightness=VIDEO_QUALITY_MAX_BRIGHTNESS,
                    min_contrast=VIDEO_QUALITY_MIN_CONTRAST,
                    sample_frames=VIDEO_QUALITY_SAMPLE_FRAMES,
                )
                print_quality_warnings(quality_result)
                if PREPROCESS_VIDEO_MODE and PREPROCESS_VIDEO_MODE.strip().lower() != "off":
                    if PREPROCESS_VIDEO_MODE.strip().lower() == "auto":
                        preprocess_mode = quality_result.get("preprocess_suggest") or "none"
                    elif PREPROCESS_VIDEO_MODE.strip().lower() in ("dark", "flat"):
                        preprocess_mode = PREPROCESS_VIDEO_MODE.strip().lower()
                    if preprocess_mode != "none":
                        print(f"  Pre-processing: {preprocess_mode} (applied to each frame)")

            # Adaptive thresholds: probe then select
            thresholds: Optional[DetectionThresholds] = None
            extra_info: Optional[dict] = None
            if ADAPTIVE_THRESHOLDS_ENABLED:
                probe_stats = self._probe_video_quality(video_path, beat_windows=beat_windows)
                thresholds, mode = self._select_thresholds(probe_stats)
                semantics_warning = self._threshold_semantics_warning(thresholds, mode)
                extra_info = {
                    "thresholds_used": {
                        "mode": mode,
                        "min_landmark_confidence": thresholds.min_landmark_confidence,
                        "arm_extension_threshold": thresholds.arm_extension_threshold,
                        "elbow_angle_threshold": thresholds.elbow_angle_threshold,
                        "wrist_height_threshold": thresholds.wrist_height_threshold,
                    },
                    "probe_stats": probe_stats,
                }
                if semantics_warning:
                    extra_info["thresholds_used"]["semantics_warning"] = semantics_warning
                if quality_result is not None:
                    extra_info["video_quality"] = quality_result
                    extra_info["preprocess_mode"] = preprocess_mode
                sampling = probe_stats.get("sampling_strategy", "start")
                print(f"  Adaptive thresholds: {mode} (sampling={sampling}, pose_success_rate={probe_stats['pose_success_rate']:.2f}, avg_conf={probe_stats['avg_min_confidence']:.2f})")
                if semantics_warning:
                    print(f"  Warning: adaptive threshold semantics changed ({semantics_warning})")
            elif quality_result is not None:
                extra_info = {
                    "video_quality": quality_result,
                    "preprocess_mode": preprocess_mode,
                }

            frame_data_list: List[FrameData] = []
            last_valid_pose = None
            last_valid_timestamp: Optional[float] = None
            consecutive_fill = 0

            with tqdm(total=expected_frames, desc="Processing", unit="frame") as pbar:
                for frame, timestamp, frame_num in self._frames_generator(
                    video_path, PROCESSING_FPS
                ):
                    if preprocess_mode != "none":
                        from .video_quality import preprocess_frame
                        frame = preprocess_frame(
                            frame,
                            preprocess_mode,
                            gamma=PREPROCESS_GAMMA_DARK,
                            contrast_clip_percent=PREPROCESS_CONTRAST_CLIP_PERCENT,
                        )
                    pose, landmarks_wrapper, extraction_failure_reason = self._extract_pose(frame, timestamp_s=timestamp)

                    if pose is not None:
                        last_valid_pose = pose
                        last_valid_timestamp = timestamp
                        consecutive_fill = 0
                        classification = classify_move(pose, thresholds=thresholds)
                    elif (
                        TEMPORAL_SMOOTHING_ENABLED
                        and last_valid_pose is not None
                        and last_valid_timestamp is not None
                        and (timestamp - last_valid_timestamp) <= TEMPORAL_SMOOTHING_MAX_HOLD_SECONDS
                        and consecutive_fill < TEMPORAL_SMOOTHING_MAX_CONSECUTIVE
                    ):
                        consecutive_fill += 1
                        classification = classify_move(
                            last_valid_pose, thresholds=thresholds
                        )
                        confidence = min(classification.confidence, TEMPORAL_FILL_MAX_CONFIDENCE)
                        classification = ClassificationResult(
                            move=classification.move,
                            confidence=confidence,
                            details={
                                **classification.details,
                                "temporal_fill": True,
                            },
                        )
                    else:
                        classification = classify_move(None, thresholds=thresholds)
                        if extraction_failure_reason is not None:
                            classification = ClassificationResult(
                                move=classification.move,
                                confidence=classification.confidence,
                                details={
                                    **classification.details,
                                    "extraction_reason": extraction_failure_reason,
                                },
                            )
                    classification = self._attach_pose_failure_reason(
                        classification,
                        extraction_failure_reason,
                        landmarks_wrapper,
                    )

                    frame_data = FrameData(
                        timestamp=timestamp,
                        frame_number=frame_num,
                        move=classification.move,
                        confidence=classification.confidence,
                        classification_details=classification.details
                    )
                    frame_data_list.append(frame_data)
                    pbar.update(1)

            print(f"  Processed: {len(frame_data_list)} frames")
            return video_info, frame_data_list, extra_info

        except ImportError:
            # Fall back to simple progress (returns 3-tuple)
            return self.analyze_video(video_path, beat_windows=beat_windows)


def time_to_frame(seconds: float, fps: float, frame_count: int) -> int:
    """
    Convert a timestamp (seconds) to a display frame index.

    Display frame for a given time: round(seconds * fps) then clamp to valid range.
    Used for overlay label timing so labels appear on the intended frame.
    """
    if frame_count <= 0 or fps <= 0:
        return 0
    frame_index = int(round(seconds * fps))
    return max(0, min(frame_index, frame_count - 1))


def _advance_beats_elapsed_count(
    frame_number: int,
    beat_display_frames: Optional[List[int]],
    beats_elapsed_count: int,
) -> int:
    """
    Advance the live beat counter once playback reaches each beat display frame.

    This uses the same frame-clamped timing semantics as the rest of the overlay,
    so a beat that lands at the exact video end still counts on the last frame.
    """
    if not beat_display_frames:
        return 0

    total_beats = len(beat_display_frames)
    next_index = max(0, min(int(beats_elapsed_count), total_beats))
    while next_index < total_beats and frame_number >= int(beat_display_frames[next_index]):
        next_index += 1
    return next_index


def get_frames_in_time_range(
    frames: List[FrameData],
    start_time: float,
    end_time: float
) -> List[FrameData]:
    """
    Get all frames within a time range.

    Uses binary search for efficiency: O(log n + k) where k is the number
    of frames in range. Frames must be sorted by timestamp.

    Args:
        frames: Sorted list of FrameData (by timestamp)
        start_time: Start of time range (inclusive)
        end_time: End of time range (inclusive)

    Returns:
        List of frames within the time range
    """
    if not frames:
        return []
    # First index where frames[i].timestamp >= start_time
    lo, hi = 0, len(frames) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if frames[mid].timestamp < start_time:
            lo = mid + 1
        else:
            hi = mid
    start_idx = lo if frames[lo].timestamp >= start_time else len(frames)
    if start_idx >= len(frames):
        return []
    # Last index where frames[i].timestamp <= end_time (search from start_idx)
    lo, hi = start_idx, len(frames) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if frames[mid].timestamp > end_time:
            hi = mid - 1
        else:
            lo = mid
    end_idx = lo if frames[lo].timestamp <= end_time else start_idx - 1
    if end_idx < start_idx:
        return []
    return frames[start_idx : end_idx + 1]


class AnnotatedVideoExporter:
    """
    Exports videos with pose annotations and move detection overlays.

    This class processes videos frame-by-frame, drawing:
    - MediaPipe pose skeleton
    - Landmark points with labels
    - Detected move label and confidence
    - Beat timing indicators
    - Debug information (arm status)

    Usage:
        exporter = AnnotatedVideoExporter()
        exporter.export_annotated_video(
            "input.mp4",
            "output_annotated.mp4",
            beat_times=[35.0, 35.5, 36.0, ...]
        )
    """

    def __init__(self):
        """Initialize the exporter with MediaPipe Pose Landmarker."""
        # Check if model file exists
        model_path = Path(MODEL_PATH)
        if not model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe model not found: {MODEL_PATH}\n"
                "Download it with:\n"
                "curl -L -o pose_landmarker.task "
                "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
            )

        # Create Pose Landmarker options
        base_options = python.BaseOptions(model_asset_path=str(model_path))
        running_mode = (
            vision.RunningMode.VIDEO
            if POSE_VIDEO_MODE_ENABLED
            else vision.RunningMode.IMAGE
        )
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=running_mode,
            num_poses=1,
            min_pose_detection_confidence=POSE_MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=POSE_MIN_TRACKING_CONFIDENCE,
            output_segmentation_masks=False
        )

        self.landmarker = vision.PoseLandmarker.create_from_options(options)
        self._video_mode_enabled = running_mode == vision.RunningMode.VIDEO
        self._last_video_timestamp_ms = -1

        # Per-landmark stabilization state for annotation-only smoothing.
        # This is intentionally decoupled from scoring / classification and
        # only affects the landmarks passed to the annotator.
        self._stab_smoothed = None  # type: Optional[List[Optional[Tuple[float, float, float]]]]
        self._stab_bad_frames = 0
        self._stab_init_count = 0
        self._stab_reset_count = 0
        self._stab_last_wrapper: Optional[LandmarksWrapper] = None
        self._stab_last_debug_frame = -1
        
        # Robust stabilization state (dropout + reacquire)
        self._stab_missing_streak = 0
        self._stab_reacquire_remaining = 0
        self._stab_reacquire_start: Optional[LandmarksWrapper] = None
        
        # Pose continuity filter state (target lock)
        self._target_center: Optional[Tuple[float, float]] = None
        self._target_area: Optional[float] = None
        self._reacquire_ok_streak: int = 0
        self._cont_bad_streak: int = 0
        self._cont_last_debug_frame: int = -1

    def __del__(self):
        """Clean up MediaPipe resources."""
        if hasattr(self, 'landmarker'):
            self.landmarker.close()

    def _process_frame_with_landmarks(
        self,
        frame,
        timestamp_s: Optional[float] = None,
    ) -> Tuple[Optional[LandmarksWrapper], str, float, dict]:
        """
        Process a frame and return landmarks with classification.

        Args:
            frame: BGR image from OpenCV

        Returns:
            Tuple of (landmarks_wrapper, move, confidence, details)
        """
        from .pose_utils import normalize_pose
        from .move_classifier import classify_move
        from .config import LandmarkIndex

        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Detect pose
        if self._video_mode_enabled:
            timestamp_ms = (
                int(round(float(timestamp_s) * 1000.0))
                if timestamp_s is not None
                else max(0, self._last_video_timestamp_ms + 1)
            )
            if timestamp_ms <= self._last_video_timestamp_ms:
                timestamp_ms = self._last_video_timestamp_ms + 1
            result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
            self._last_video_timestamp_ms = timestamp_ms
        else:
            result = self.landmarker.detect(mp_image)

        # Check if pose was detected
        if not result.pose_landmarks or len(result.pose_landmarks) == 0:
            return None, "UNKNOWN", 0.0, {"reason": "no_pose_detected"}

        # Get first person's landmarks
        pose_landmarks = result.pose_landmarks[0]
        landmarks_wrapper = LandmarksWrapper(pose_landmarks)

        # Extract and normalize pose for classification
        left_shoulder = extract_landmark_from_tasks(landmarks_wrapper, LandmarkIndex.LEFT_SHOULDER)
        right_shoulder = extract_landmark_from_tasks(landmarks_wrapper, LandmarkIndex.RIGHT_SHOULDER)
        left_elbow = extract_landmark_from_tasks(landmarks_wrapper, LandmarkIndex.LEFT_ELBOW)
        right_elbow = extract_landmark_from_tasks(landmarks_wrapper, LandmarkIndex.RIGHT_ELBOW)
        left_wrist = extract_landmark_from_tasks(landmarks_wrapper, LandmarkIndex.LEFT_WRIST)
        right_wrist = extract_landmark_from_tasks(landmarks_wrapper, LandmarkIndex.RIGHT_WRIST)

        if any(lm is None for lm in [
            left_shoulder, right_shoulder,
            left_elbow, right_elbow,
            left_wrist, right_wrist
        ]):
            return landmarks_wrapper, "UNKNOWN", 0.0, {"reason": "missing_landmarks"}

        normalized_pose = normalize_pose(
            left_shoulder, right_shoulder,
            left_elbow, right_elbow,
            left_wrist, right_wrist
        )

        classification = classify_move(normalized_pose)

        return landmarks_wrapper, classification.move, classification.confidence, classification.details

    def _landmarks_wrapper_to_pose(
        self, landmarks_wrapper: Optional[LandmarksWrapper]
    ) -> Optional[NormalizedPose]:
        """
        Extract NormalizedPose from an existing LandmarksWrapper (no detection).
        Used by temporal smoothing in export when current frame fails pose detection.
        Returns None if any required landmark is missing.
        """
        if landmarks_wrapper is None:
            return None
        left_shoulder = extract_landmark_from_tasks(
            landmarks_wrapper, LandmarkIndex.LEFT_SHOULDER
        )
        right_shoulder = extract_landmark_from_tasks(
            landmarks_wrapper, LandmarkIndex.RIGHT_SHOULDER
        )
        left_elbow = extract_landmark_from_tasks(
            landmarks_wrapper, LandmarkIndex.LEFT_ELBOW
        )
        right_elbow = extract_landmark_from_tasks(
            landmarks_wrapper, LandmarkIndex.RIGHT_ELBOW
        )
        left_wrist = extract_landmark_from_tasks(
            landmarks_wrapper, LandmarkIndex.LEFT_WRIST
        )
        right_wrist = extract_landmark_from_tasks(
            landmarks_wrapper, LandmarkIndex.RIGHT_WRIST
        )
        if any(
            lm is None
            for lm in [
                left_shoulder,
                right_shoulder,
                left_elbow,
                right_elbow,
                left_wrist,
                right_wrist,
            ]
        ):
            return None
        return normalize_pose(
            left_shoulder,
            right_shoulder,
            left_elbow,
            right_elbow,
            left_wrist,
            right_wrist,
        )

    def _get_teleport_threshold(self, landmark_idx: int) -> float:
        """
        Get per-joint teleport threshold for a landmark index.
        
        Wrists and elbows get higher thresholds since they can legitimately
        move more during fast overhead motions.
        """
        if landmark_idx in (LandmarkIndex.LEFT_WRIST, LandmarkIndex.RIGHT_WRIST):
            return LANDMARK_TELEPORT_PX_WRIST
        elif landmark_idx in (LandmarkIndex.LEFT_ELBOW, LandmarkIndex.RIGHT_ELBOW):
            return LANDMARK_TELEPORT_PX_ELBOW
        elif landmark_idx in (LandmarkIndex.LEFT_SHOULDER, LandmarkIndex.RIGHT_SHOULDER):
            return LANDMARK_TELEPORT_PX_SHOULDER
        elif landmark_idx in (23, 24):  # LEFT_HIP, RIGHT_HIP
            return LANDMARK_TELEPORT_PX_HIP
        else:
            return LANDMARK_TELEPORT_PX_DEFAULT

    def _stab_teleport_thresh(self, landmark_idx: int) -> float:
        """
        Get per-joint teleport threshold using STAB_* config values.
        Used by robust stabilization for hard regimes (Video1).
        """
        if landmark_idx in (LandmarkIndex.LEFT_WRIST, LandmarkIndex.RIGHT_WRIST):
            return STAB_TELEPORT_PX_WRIST
        elif landmark_idx in (LandmarkIndex.LEFT_ELBOW, LandmarkIndex.RIGHT_ELBOW):
            return STAB_TELEPORT_PX_ELBOW
        elif landmark_idx in (LandmarkIndex.LEFT_SHOULDER, LandmarkIndex.RIGHT_SHOULDER):
            return STAB_TELEPORT_PX_SHOULDER
        elif landmark_idx in (23, 24):  # LEFT_HIP, RIGHT_HIP
            return STAB_TELEPORT_PX_HIP
        else:
            return STAB_TELEPORT_PX_DEFAULT

    def _lm_conf_stab(self, lm) -> float:
        """
        Confidence helper for STAB stabilization (presence-first).
        """
        if lm is None:
            return 0.0
        if hasattr(lm, "presence") and lm.presence is not None:
            return float(lm.presence)
        if hasattr(lm, "visibility") and lm.visibility is not None:
            return float(lm.visibility)
        return 1.0

    def _lerp_landmarks(
        self,
        start_wrapper: Optional[LandmarksWrapper],
        end_wrapper: Optional[LandmarksWrapper],
        t: float
    ) -> Optional[LandmarksWrapper]:
        """
        Linear interpolation between two landmark wrappers.
        
        Args:
            start_wrapper: Starting landmarks (or None)
            end_wrapper: Ending landmarks (or None)
            t: Blend factor [0, 1] where 0 = start, 1 = end
        
        Returns:
            Blended LandmarksWrapper or None if both inputs are None
        """
        if start_wrapper is None and end_wrapper is None:
            return None
        if start_wrapper is None:
            return end_wrapper
        if end_wrapper is None:
            return start_wrapper
        
        start_lms = start_wrapper.landmark
        end_lms = end_wrapper.landmark
        
        if not start_lms or not end_lms:
            return end_wrapper if t >= 0.5 else start_wrapper
        
        n = min(len(start_lms), len(end_lms))
        blended_lms = []
        
        for i in range(n):
            try:
                start_lm = start_lms[i]
                end_lm = end_lms[i]
                
                # Create a new landmark with interpolated values
                # MediaPipe landmarks are mutable, so we need to copy
                blended_lm = copy.deepcopy(start_lm)
                blended_lm.x = start_lm.x + t * (end_lm.x - start_lm.x)
                blended_lm.y = start_lm.y + t * (end_lm.y - start_lm.y)
                if hasattr(start_lm, "z") and hasattr(end_lm, "z"):
                    blended_lm.z = start_lm.z + t * (end_lm.z - start_lm.z)
                if hasattr(start_lm, "visibility") and hasattr(end_lm, "visibility"):
                    blended_lm.visibility = start_lm.visibility + t * (end_lm.visibility - start_lm.visibility)
                if hasattr(start_lm, "presence") and hasattr(end_lm, "presence"):
                    blended_lm.presence = start_lm.presence + t * (end_lm.presence - start_lm.presence)
                
                blended_lms.append(blended_lm)
            except (AttributeError, IndexError):
                # Fallback: use end landmark if interpolation fails
                blended_lms.append(end_lm if t >= 0.5 else start_lm)
        
        # Pad to match longer list if needed
        if len(end_lms) > n:
            blended_lms.extend(end_lms[n:])
        
        return LandmarksWrapper(blended_lms)

    def _extract_signature(
        self,
        landmarks_wrapper: Optional[LandmarksWrapper],
        frame_w: int,
        frame_h: int
    ) -> Optional[Dict[str, Any]]:
        """
        Extract pose signature (center and area) from landmarks.
        
        Args:
            landmarks_wrapper: Landmarks wrapper (or None)
            frame_w: Frame width in pixels
            frame_h: Frame height in pixels
        
        Returns:
            Dict with 'center' (x, y) and 'area' (pixels^2), or None if insufficient keypoints
        """
        if landmarks_wrapper is None or getattr(landmarks_wrapper, "landmark", None) is None:
            return None
        
        lms = landmarks_wrapper.landmark
        if not lms:
            return None
        
        # Collect keypoints with sufficient confidence
        w = float(frame_w)
        h = float(frame_h)
        valid_points = []
        
        for i, lm in enumerate(lms):
            c = self._lm_conf_stab(lm)
            if c >= STAB_CONF_MIN_UPDATE:
                x_px = float(lm.x) * w
                y_px = float(lm.y) * h
                valid_points.append((x_px, y_px))
        
        if len(valid_points) < POSE_ACCEPT_MIN_KEYPOINTS:
            return None
        
        # Compute bounding box
        xs = [p[0] for p in valid_points]
        ys = [p[1] for p in valid_points]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        
        # Compute area and center
        area = max(1.0, (x_max - x_min) * (y_max - y_min))
        center = ((x_min + x_max) / 2.0, (y_min + y_max) / 2.0)
        
        return {"center": center, "area": area}

    def _is_consistent(
        self,
        sig: Dict[str, Any],
        target_center: Tuple[float, float],
        target_area: float,
        center_jump_threshold: float,
        size_ratio_min: float,
        size_ratio_max: float
    ) -> Tuple[bool, float, float]:
        """
        Check if pose signature is consistent with locked target.
        
        Args:
            sig: Current pose signature (from _extract_signature)
            target_center: Locked target center (x, y)
            target_area: Locked target area
            center_jump_threshold: Maximum allowed center jump (pixels)
            size_ratio_min: Minimum size ratio threshold
            size_ratio_max: Maximum size ratio threshold
        
        Returns:
            Tuple of (is_consistent, center_jump_px, size_ratio)
        """
        sig_center = sig["center"]
        sig_area = sig["area"]
        
        # Compute center jump
        dx = sig_center[0] - target_center[0]
        dy = sig_center[1] - target_center[1]
        center_jump = math.hypot(dx, dy)
        
        # Compute size ratio
        size_ratio = sig_area / target_area if target_area > 0 else 1.0
        
        # Check consistency with provided thresholds
        is_consistent = (
            center_jump <= center_jump_threshold and
            size_ratio_min <= size_ratio <= size_ratio_max
        )
        
        return is_consistent, center_jump, size_ratio

    def _check_pose_continuity(
        self,
        landmarks_wrapper: Optional[LandmarksWrapper],
        frame_number: int,
        frame_w: int,
        frame_h: int
    ) -> Tuple[Optional[LandmarksWrapper], Dict[str, Any]]:
        """
        Apply pose continuity filter to prevent target switching.
        
        This layer runs BEFORE stabilization and rejects inconsistent poses
        (treats them as missing) to prevent teleporting to wrong subjects.
        
        Uses different thresholds when locked vs reacquiring, and implements
        hysteresis to prevent flickering lock/unlock.
        
        Args:
            landmarks_wrapper: Raw detected landmarks (or None)
            frame_number: Current frame number
            frame_w: Frame width
            frame_h: Frame height
        
        Returns:
            Tuple of (filtered_landmarks_or_none, debug_dict)
        """
        is_locked = self._target_center is not None
        dbg: Dict[str, Any] = {
            "sig_ok": False,
            "center_jump": 0.0,
            "size_ratio": 1.0,
            "reacq_streak": self._reacquire_ok_streak,
            "bad_streak": self._cont_bad_streak,
            "locked": int(is_locked),
            "rejected": False,
        }
        
        if not POSE_CONTINUITY_ENABLED:
            dbg["sig_ok"] = landmarks_wrapper is not None
            return landmarks_wrapper, dbg
        
        # If no raw pose, treat as missing
        if landmarks_wrapper is None:
            if is_locked:
                # Increment bad streak when locked
                self._cont_bad_streak += 1
                dbg["bad_streak"] = self._cont_bad_streak
                if self._cont_bad_streak >= POSE_UNLOCK_BAD_STREAK:
                    # Unlock target after too many bad frames
                    self._target_center = None
                    self._target_area = None
                    self._reacquire_ok_streak = 0
                    self._cont_bad_streak = 0
                    dbg["locked"] = 0
                    dbg["reacq_streak"] = 0
            dbg["rejected"] = True
            return None, dbg
        
        # Extract signature
        sig = self._extract_signature(landmarks_wrapper, frame_w, frame_h)
        
        if sig is None:
            # Too few keypoints - treat as missing
            if is_locked:
                self._cont_bad_streak += 1
                dbg["bad_streak"] = self._cont_bad_streak
                if self._cont_bad_streak >= POSE_UNLOCK_BAD_STREAK:
                    self._target_center = None
                    self._target_area = None
                    self._reacquire_ok_streak = 0
                    self._cont_bad_streak = 0
                    dbg["locked"] = 0
                    dbg["reacq_streak"] = 0
            dbg["rejected"] = True
            return None, dbg
        
        # No target locked yet - accept any valid signature and build reacquire streak
        if not is_locked:
            # During reacquire, we accept any valid signature (already passed extract_signature)
            # and build a streak to prevent immediate snapping to wrong person
            self._reacquire_ok_streak += 1
            self._cont_bad_streak = 0
            dbg["reacq_streak"] = self._reacquire_ok_streak
            dbg["center_jump"] = 0.0  # No target to compare against
            dbg["size_ratio"] = 1.0   # No target to compare against
            
            if self._reacquire_ok_streak >= POSE_REACQUIRE_STREAK:
                # Lock target after required streak
                self._target_center = sig["center"]
                self._target_area = sig["area"]
                dbg["locked"] = 1
                dbg["sig_ok"] = True
                return landmarks_wrapper, dbg
            else:
                # Don't snap immediately - treat as missing until streak completes
                dbg["rejected"] = True
                return None, dbg
        
        # Target is locked - use normal thresholds
        is_consistent, center_jump, size_ratio = self._is_consistent(
            sig,
            self._target_center,
            self._target_area,
            POSE_CENTER_JUMP_PX,
            POSE_SIZE_RATIO_MIN,
            POSE_SIZE_RATIO_MAX
        )
        
        dbg["center_jump"] = center_jump
        dbg["size_ratio"] = size_ratio
        
        if is_consistent:
            # Accept and update target slowly (EMA to allow gradual camera motion)
            beta = POSE_LOCK_BETA
            self._target_center = (
                self._target_center[0] * (1.0 - beta) + sig["center"][0] * beta,
                self._target_center[1] * (1.0 - beta) + sig["center"][1] * beta
            )
            self._target_area = self._target_area * (1.0 - beta) + sig["area"] * beta
            self._reacquire_ok_streak = POSE_REACQUIRE_STREAK
            self._cont_bad_streak = 0  # Reset bad streak on acceptance
            dbg["sig_ok"] = True
            dbg["reacq_streak"] = self._reacquire_ok_streak
            dbg["bad_streak"] = 0
            return landmarks_wrapper, dbg
        else:
            # Inconsistent while locked - use hysteresis
            self._cont_bad_streak += 1
            dbg["bad_streak"] = self._cont_bad_streak
            
            if self._cont_bad_streak < POSE_UNLOCK_BAD_STREAK:
                # Hysteresis: treat as missing but keep target locked
                # This prevents flickering lock/unlock due to single-frame chaos
                self._reacquire_ok_streak = 0
                dbg["rejected"] = True
                dbg["reacq_streak"] = 0
                return None, dbg
            else:
                # Too many bad frames - unlock target
                self._target_center = None
                self._target_area = None
                self._reacquire_ok_streak = 0
                self._cont_bad_streak = 0
                dbg["locked"] = 0
                dbg["rejected"] = True
                dbg["reacq_streak"] = 0
                dbg["bad_streak"] = 0
                return None, dbg

    def _stabilize_for_annotation(
        self,
        landmarks_wrapper: Optional[LandmarksWrapper],
        frame_number: int,
        frame_w: int,
        frame_h: int,
    ) -> Tuple[Optional[LandmarksWrapper], Dict[str, Any]]:
        """
        Apply robust per-landmark stabilization with dropout handling and reacquisition blending.

        This operates entirely on landmark geometry used for drawing and
        never feeds back into scoring, beat detection, or classification.

        Returns:
            Tuple of (stabilized_landmarks_or_none, debug_dict)
        """
        # Initialize debug dict
        dbg: Dict[str, Any] = {
            "pose_detected": False,
            "pose_missing_streak": self._stab_missing_streak,
            "reacquire_blend_remaining": self._stab_reacquire_remaining,
            "outliers_rejected": 0,
            "clamp_count": 0,
            "reject_count": 0,
            "held_pose": False,
            "hidden": False,
        }

        if not LANDMARK_STABILIZATION_ENABLED:
            dbg["pose_detected"] = landmarks_wrapper is not None
            return landmarks_wrapper, dbg

        # Use robust STAB system if enabled, otherwise fall back to legacy behavior
        use_stab = STAB_ENABLED and LANDMARK_STABILIZATION_ENABLED
        
        if not use_stab:
            # Legacy behavior (for Video3 compatibility)
            return self._stabilize_legacy(landmarks_wrapper, frame_number, frame_w, frame_h), dbg

        # =====================================================================
        # ROBUST STAB SYSTEM: 3-state dropout/reacquire handling
        # =====================================================================

        # STATE 1: Pose NOT detected or low confidence
        if landmarks_wrapper is None or getattr(landmarks_wrapper, "landmark", None) is None:
            self._stab_missing_streak += 1
            dbg["pose_detected"] = False
            dbg["pose_missing_streak"] = self._stab_missing_streak

            if self._stab_smoothed is None or self._stab_last_wrapper is None:
                # No previous pose to hold
                dbg["held_pose"] = False
                dbg["hidden"] = True
                return None, dbg

            if self._stab_missing_streak <= LANDMARK_MAX_HOLD_FRAMES:
                # Hold last stable pose (increased threshold for strobe/misses)
                dbg["held_pose"] = True
                dbg["hidden"] = False
                return self._stab_last_wrapper, dbg

            if self._stab_missing_streak <= LANDMARK_HIDE_AFTER_MISS_FRAMES:
                # Keep held landmarks but mark as held (no hiding yet)
                dbg["held_pose"] = True
                dbg["hidden"] = False
                return self._stab_last_wrapper, dbg

            # After hide threshold: hide overlay
            dbg["held_pose"] = False
            dbg["hidden"] = True
            return None, dbg

        # STATE 2: Pose detected
        dbg["pose_detected"] = True
        lms = landmarks_wrapper.landmark
        n = len(lms) if lms else 0

        # Check if we were hidden and should reacquire immediately
        was_hidden = self._stab_missing_streak > LANDMARK_HIDE_AFTER_MISS_FRAMES
        
        # Start reacquire blend if we were missing
        if self._stab_missing_streak > 0:
            # If hidden and reacquire enabled, reinitialize immediately
            if was_hidden and LANDMARK_REACQUIRE_AFTER_HIDE:
                # Reinitialize smoothed state immediately
                self._stab_smoothed = None
                self._stab_missing_streak = 0
                dbg["pose_missing_streak"] = 0
            else:
                # Normal reacquire blend
                self._stab_reacquire_remaining = STAB_REACQUIRE_BLEND_FRAMES
                self._stab_reacquire_start = (
                    copy.deepcopy(self._stab_last_wrapper) if self._stab_last_wrapper else None
                )
                self._stab_missing_streak = 0
                dbg["reacquire_blend_remaining"] = self._stab_reacquire_remaining

        # Initialize smoothed state if needed
        if self._stab_smoothed is None:
            # Count confident core landmarks
            core_indices = [0, 11, 12, 23, 24, 15, 16]  # NOSE, SHOULDERS, HIPS, WRISTS
            good_core = sum(
                1 for idx in core_indices
                if idx < n and self._lm_conf_stab(lms[idx]) >= STAB_CONF_MIN_UPDATE
            )
            if good_core >= 5:
                # Initialize from current frame
                w = float(frame_w)
                h = float(frame_h)
                new_smoothed: List[Optional[Tuple[float, float, float]]] = [None] * n
                for i, lm in enumerate(lms):
                    c = self._lm_conf_stab(lm)
                    x_px = float(lm.x) * w
                    y_px = float(lm.y) * h
                    new_smoothed[i] = (x_px, y_px, c)
                self._stab_smoothed = new_smoothed
                self._stab_last_wrapper = copy.deepcopy(landmarks_wrapper)
                self._stab_init_count += 1
            else:
                # Not enough confident points; pass through raw
                dbg["outliers_rejected"] = 0
                return landmarks_wrapper, dbg

        # Update smoothed pose per landmark
        smoothed = self._stab_smoothed
        self._stab_last_wrapper = copy.deepcopy(landmarks_wrapper)
        w = float(frame_w)
        h = float(frame_h)
        clamp_count = 0
        reject_count = 0

        # Get elbow positions for kinematic sanity check
        elbow_positions = {}
        for elbow_idx in (LandmarkIndex.LEFT_ELBOW, LandmarkIndex.RIGHT_ELBOW):
            try:
                if elbow_idx < n:
                    elbow_lm = lms[elbow_idx]
                    elbow_positions[elbow_idx] = (
                        float(elbow_lm.x) * w,
                        float(elbow_lm.y) * h
                    )
            except (IndexError, AttributeError):
                pass

        # Update each landmark
        for idx, lm in enumerate(lms):
            if idx >= len(smoothed):
                # Extend smoothed list if needed
                smoothed.extend([None] * (idx + 1 - len(smoothed)))

            prev = smoothed[idx]
            c = self._lm_conf_stab(lm)

            # Skip low-confidence landmarks (hold previous, increment missing streak)
            if c < STAB_CONF_MIN_UPDATE:
                if prev is not None:
                    # Keep previous smoothed position
                    prev_x, prev_y, _ = prev
                    lm.x = prev_x / w
                    lm.y = prev_y / h
                # Note: missing streak is tracked per-frame, not per-landmark
                continue

            cur_x_px = float(lm.x) * w
            cur_y_px = float(lm.y) * h

            # Bootstrap if no previous state
            if prev is None:
                smoothed[idx] = (cur_x_px, cur_y_px, c)
                continue

            prev_x, prev_y, prev_c = prev

            # Compute pixel delta
            dx = cur_x_px - prev_x
            dy = cur_y_px - prev_y
            delta_px = math.hypot(dx, dy)

            # Get per-joint teleport threshold (step cap)
            if idx in (LandmarkIndex.LEFT_WRIST, LandmarkIndex.RIGHT_WRIST):
                teleport_px = LANDMARK_TELEPORT_PX_WRIST
            elif idx in (LandmarkIndex.LEFT_ELBOW, LandmarkIndex.RIGHT_ELBOW):
                teleport_px = LANDMARK_TELEPORT_PX_ELBOW
            else:
                teleport_px = LANDMARK_TELEPORT_PX

            # During reacquire, allow larger jumps
            allow_due_to_reacquire = (
                self._stab_reacquire_remaining > 0 and delta_px < STAB_REACQUIRE_MAX_JUMP_PX
            )

            # Handle large jumps: clamp instead of reject (prevents "sticking")
            if delta_px > teleport_px and not allow_due_to_reacquire:
                if STAB_TELEPORT_REJECT_ONLY_IF_LOW_CONF and c >= STAB_TELEPORT_REJECT_CONF_MAX:
                    # High confidence + large delta: accept as legitimate fast motion
                    pass
                elif LANDMARK_CLAMP_TELEPORTS:
                    # Clamp step instead of rejecting (prevents sticking)
                    # Move toward new detection but limit step size
                    if delta_px > 0:
                        step = teleport_px
                        clamped_x = prev_x + (dx / delta_px) * step
                        clamped_y = prev_y + (dy / delta_px) * step
                        cur_x_px = clamped_x
                        cur_y_px = clamped_y
                        clamp_count += 1
                    else:
                        # Fallback if delta is somehow 0
                        cur_x_px = prev_x
                        cur_y_px = prev_y
                else:
                    # Reject as outlier -> keep previous (old behavior)
                    lm.x = prev_x / w
                    lm.y = prev_y / h
                    reject_count += 1
                    continue

            # Kinematic sanity override for wrists
            is_wrist = idx in (LandmarkIndex.LEFT_WRIST, LandmarkIndex.RIGHT_WRIST)
            if is_wrist:
                elbow_idx = LandmarkIndex.LEFT_ELBOW if idx == LandmarkIndex.LEFT_WRIST else LandmarkIndex.RIGHT_ELBOW
                if elbow_idx in elbow_positions:
                    elbow_x, elbow_y = elbow_positions[elbow_idx]
                    curr_forearm_len = math.hypot(cur_x_px - elbow_x, cur_y_px - elbow_y)
                    held_forearm_len = math.hypot(prev_x - elbow_x, prev_y - elbow_y)
                    if (held_forearm_len > curr_forearm_len * 1.6) or (held_forearm_len > 200.0):
                        # Accept current wrist to avoid unrealistic forearm
                        smoothed[idx] = (cur_x_px, cur_y_px, c)
                        lm.x = cur_x_px / w
                        lm.y = cur_y_px / h
                        continue

            # EMA update (gentle smoothing)
            alpha = 0.85 if delta_px > 50.0 else 0.70
            new_x = alpha * cur_x_px + (1.0 - alpha) * prev_x
            new_y = alpha * cur_y_px + (1.0 - alpha) * prev_y
            smoothed[idx] = (new_x, new_y, c)
            lm.x = new_x / w
            lm.y = new_y / h

        dbg["outliers_rejected"] = reject_count  # Legacy name for compatibility
        dbg["clamp_count"] = clamp_count
        dbg["reject_count"] = reject_count

        # Reacquire blending: blend from last stable to current smoothed
        if self._stab_reacquire_remaining > 0 and self._stab_reacquire_start is not None:
            t = float(STAB_REACQUIRE_BLEND_FRAMES - self._stab_reacquire_remaining + 1) / float(STAB_REACQUIRE_BLEND_FRAMES)
            blended = self._lerp_landmarks(self._stab_reacquire_start, landmarks_wrapper, t)
            self._stab_reacquire_remaining -= 1
            dbg["reacquire_blend_remaining"] = self._stab_reacquire_remaining
            return blended, dbg

        # Normal tracking: return smoothed landmarks
        return landmarks_wrapper, dbg

    def _stabilize_legacy(
        self,
        landmarks_wrapper: Optional[LandmarksWrapper],
        frame_number: int,
        frame_w: int,
        frame_h: int,
    ) -> Optional[LandmarksWrapper]:
        """
        Legacy stabilization behavior (for Video3 compatibility when STAB_ENABLED=False).
        Preserves the original per-landmark smoothing without dropout/reacquire handling.
        """
        # This is a simplified version that just returns the wrapper as-is
        # when STAB is disabled. The old complex logic is preserved in the
        # main _stabilize_for_annotation when STAB_ENABLED=False.
        return landmarks_wrapper

    def export_annotated_video(
        self,
        input_path: str,
        output_path: str,
        beat_times: List[float] = None,
        move_pattern: List[str] = None,
        show_labels: bool = False,
        show_debug: bool = False,
        output_fps: float = None,
        beat_tolerance: Optional[float] = None,
        beat_windows: Optional[List[Tuple[float, float]]] = None,
        summary_data: Optional[Dict[str, Any]] = None,
        show_body: Optional[bool] = None,
        debug_ctx: Optional["DebugContext"] = None,
        canonical_beat_matches: Optional[List[Dict[str, Any]]] = None,
    ) -> bool:
        """
        Export an annotated version of the input video.

        Processes every frame (not downsampled) for smooth output.

        Args:
            input_path: Path to input video
            output_path: Path for output annotated video
            beat_times: List of beat timestamps for beat indicator
            move_pattern: Expected move pattern for beat display
            show_labels: Show landmark labels on skeleton
            show_debug: Show debug arm status info
            output_fps: Output FPS (None = same as input)
            beat_tolerance: Optional tolerance in seconds for hit/miss (e.g. tempo-based); None = config default
            beat_windows: Optional scoring windows used for this run (for end summary text)
            summary_data: Optional pre-computed summary
                {
                    "score": float,
                    "total_beats": int,
                    "missed_beats": int,
                    "good_count": int,
                    "perfect_count": int
                }
            show_body: When True, draw skeleton and landmarks; when None, use config ANNOTATION_SHOW_BODY
            canonical_beat_matches: Optional list of per-beat match outcomes from scorer (beat_index, beat_time,
                hit_type, matched_timestamp, time_offset, beat_score). When provided and length matches beat_times,
                overlay uses these instead of recomputing so labels match report/debug.

        Returns:
            True if successful, False otherwise
        """
        from .video_annotator import annotate_frame, VideoWriter
        from .move_classifier import get_expected_move
        from .config import BEAT_TOLERANCE

        tolerance = beat_tolerance if beat_tolerance is not None else BEAT_TOLERANCE
        self._last_video_timestamp_ms = -1
        draw_body = show_body if show_body is not None else ANNOTATION_SHOW_BODY

        # Open input video
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            print(f"Error: Cannot open video: {input_path}")
            return False

        # Get video properties
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        out_fps = output_fps if output_fps else video_fps
        video_stem = Path(input_path).stem

        # Skeleton/annotation debug: write config and placeholder frame list
        if debug_ctx and debug_ctx.is_skeleton_enabled():
            skel_dir = debug_ctx.video_skeleton_dir(video_stem)
            from datetime import datetime, timezone
            _ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
            annotation_config = {
                "show_labels": show_labels,
                "show_skeleton": draw_body,
                "show_body": draw_body,
                "show_debug": show_debug,
                "beat_tolerance": tolerance,
                "canvas_width": width,
                "canvas_height": height,
                "video_fps": video_fps,
                "out_fps": out_fps,
                "frame_count": frame_count,
                "generated_at": _ts,
            }
            debug_ctx.write_json(skel_dir / "annotation_config.json", annotation_config)
            debug_ctx.record_debug_file(f"videos/{video_stem}/skeleton_annotation/annotation_config.json")
            # Placeholder for frame-level debug (full data requires per-frame callback)
            debug_ctx.write_json(
                skel_dir / "skeleton_draw_frames.json",
                {"note": "frame-level data requires DEBUG_INCLUDE_FRAME_LEVEL and per-frame callback", "frames_sampled": 0, "total_frames": frame_count},
            )
            debug_ctx.record_debug_file(f"videos/{video_stem}/skeleton_annotation/skeleton_draw_frames.json")

        print(f"\nExporting annotated video:")
        print(f"  Input: {input_path}")
        print(f"  Output: {output_path}")
        print(f"  Resolution: {width}x{height}")
        print(f"  FPS: {out_fps}")
        print(f"  Frames: {frame_count}")

        # Use tqdm if available
        try:
            from tqdm import tqdm
            progress = tqdm(total=frame_count, desc="Annotating", unit="frame")
            use_tqdm = True
        except ImportError:
            use_tqdm = False
            print("  Processing frames...")

        frame_number = 0
        beat_index = 0
        total_beats = len(beat_times) if beat_times else 0
        beat_display_frames = (
            [time_to_frame(float(bt), video_fps, frame_count) for bt in beat_times]
            if beat_times
            else []
        )
        beats_elapsed_count = 0
        beat_status = {}
        last_hit_time = None
        last_hit_type = None  # "perfect" or "good" for flash text
        last_hit_beat_time = None  # beat time of last hit (for consecutive hit interval)
        last_miss_time = None
        last_counter_tick_time = None
        last_hit_combo = 0  # consecutive hits for "+2", "+3" display
        perfect_count = 0
        good_count = 0
        # Combo tracking per hit type
        perfect_combo = 0
        good_combo = 0
        last_perfect_beat_time = None
        last_good_beat_time = None
        flash_duration = ANNOTATION_FLASH_DURATION
        last_valid_landmarks_wrapper = None
        export_consecutive_fill = 0
        beat_score_by_index: Dict[int, float] = {}

        # Reset robust stabilization state for this video export
        self._stab_smoothed = None
        self._stab_bad_frames = 0
        self._stab_init_count = 0
        self._stab_reset_count = 0
        self._stab_last_wrapper = None
        self._stab_last_debug_frame = -1
        self._stab_missing_streak = 0
        self._stab_reacquire_remaining = 0
        self._stab_reacquire_start = None
        
        # Reset pose continuity filter state for this video export
        self._target_center = None
        self._target_area = None
        self._reacquire_ok_streak = 0
        self._cont_bad_streak = 0
        self._cont_last_debug_frame = -1

        if beat_times:
            beat_status = {i: "pending" for i in range(len(beat_times))}

        # When canonical match list is provided, use it for overlay (no recomputation).
        use_canonical = (
            canonical_beat_matches is not None
            and beat_times is not None
            and len(canonical_beat_matches) == len(beat_times)
        )
        # (trigger_time, hit_type, beat_index, target_frame) sorted by trigger_time; target_frame clamped for display
        flash_events: List[Tuple[float, str, int, int]] = []
        next_flash_index = 0
        if use_canonical:
            for i, m in enumerate(canonical_beat_matches):
                hit_type = m.get("hit_type", "miss")
                beat_time = m.get("beat_time", beat_times[i] if i < len(beat_times) else 0.0)
                if hit_type in ("perfect", "good") and m.get("matched_timestamp") is not None:
                    trigger_time = float(m["matched_timestamp"])
                else:
                    trigger_time = beat_time + tolerance
                target_frame = time_to_frame(trigger_time, video_fps, frame_count)
                flash_events.append((trigger_time, hit_type, i, target_frame))
            flash_events.sort(key=lambda x: x[0])
            # Overlay timing debug: one entry per label for debugging frame alignment
            if debug_ctx and debug_ctx.is_skeleton_enabled():
                label_timing_debug_entries = []
                for trigger_time, hit_type, beat_idx, comp_frame in flash_events:
                    target_beat_time = beat_times[beat_idx] if beat_idx < len(beat_times) else 0.0
                    label_timing_debug_entries.append({
                        "label": hit_type,
                        "target_beat_time": round(target_beat_time, 6),
                        "matched_time": round(trigger_time, 6) if hit_type in ("perfect", "good") else None,
                        "computed_frame_index": comp_frame,
                        "fps_used": video_fps,
                        "rounding_notes": "round(seconds*fps) then clamp to [0, frame_count-1]",
                    })
                skel_dir = debug_ctx.video_skeleton_dir(video_stem)
                debug_ctx.write_json(skel_dir / "label_timing_debug.json", {
                    "frame_count": frame_count,
                    "video_fps": video_fps,
                    "entries": label_timing_debug_entries,
                })
                debug_ctx.record_debug_file(f"videos/{video_stem}/skeleton_annotation/label_timing_debug.json")
            beat_status = {i: canonical_beat_matches[i].get("hit_type", "miss") for i in range(len(beat_times))}
            perfect_count = sum(1 for m in canonical_beat_matches if m.get("hit_type") == "perfect")
            good_count = sum(1 for m in canonical_beat_matches if m.get("hit_type") == "good")
            beat_score_by_index = {i: float(canonical_beat_matches[i].get("beat_score", 0)) for i in range(len(canonical_beat_matches))}

        success = True

        try:
            with VideoWriter(output_path, out_fps, (width, height)) as writer:
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    timestamp = frame_number / video_fps
                    previous_beats_elapsed_count = beats_elapsed_count
                    beats_elapsed_count = _advance_beats_elapsed_count(
                        frame_number,
                        beat_display_frames,
                        beats_elapsed_count,
                    )
                    if beats_elapsed_count > previous_beats_elapsed_count:
                        last_counter_tick_time = timestamp

                    # Process frame for pose and classification
                    landmarks, move, confidence, details = self._process_frame_with_landmarks(
                        frame,
                        timestamp_s=timestamp,
                    )

                    # Temporal smoothing (1.2): use last valid pose for drawing/classification when current fails
                    if landmarks is not None:
                        last_valid_landmarks_wrapper = landmarks
                        export_consecutive_fill = 0
                    elif (
                        TEMPORAL_SMOOTHING_ENABLED
                        and last_valid_landmarks_wrapper is not None
                        and export_consecutive_fill < TEMPORAL_SMOOTHING_MAX_CONSECUTIVE
                    ):
                        fill_pose = self._landmarks_wrapper_to_pose(
                            last_valid_landmarks_wrapper
                        )
                        if fill_pose is not None:
                            fill_class = classify_move(fill_pose)
                            move = fill_class.move
                            confidence = fill_class.confidence
                            details = {
                                **fill_class.details,
                                "temporal_fill": True,
                            }
                            landmarks = last_valid_landmarks_wrapper
                            export_consecutive_fill += 1

                    # Determine expected move and beat status
                    expected_move = None
                    current_beat_status = None
                    next_beat_in = None
                    flash = None

                    if beat_times and move_pattern:
                        if use_canonical:
                            # Advance beat_index as we pass each beat's tolerance window
                            while (
                                beat_index < len(beat_times)
                                and timestamp > beat_times[beat_index] + tolerance
                            ):
                                beat_index += 1
                            # Fire flash on the frame that matches the precomputed target_frame (consistent with time_to_frame)
                            while next_flash_index < len(flash_events) and frame_number >= flash_events[next_flash_index][3]:
                                trigger_time_fire, hit_type_fire, idx_fire, _ = flash_events[next_flash_index]
                                current_beat_time = beat_times[idx_fire]
                                if hit_type_fire == "miss":
                                    last_miss_time = trigger_time_fire
                                    perfect_combo = 0
                                    good_combo = 0
                                    last_perfect_beat_time = None
                                    last_good_beat_time = None
                                else:
                                    last_hit_type = hit_type_fire
                                    last_hit_time = trigger_time_fire
                                    if last_hit_type == "perfect":
                                        if (
                                            last_perfect_beat_time is None
                                            or (current_beat_time - last_perfect_beat_time) > CONSECUTIVE_PERFECT_INTERVAL
                                        ):
                                            perfect_combo = 1
                                        else:
                                            prev_was_perfect = (
                                                idx_fire > 0
                                                and canonical_beat_matches[idx_fire - 1].get("hit_type") == "perfect"
                                            )
                                            perfect_combo = (perfect_combo + 1) if prev_was_perfect else 1
                                        last_perfect_beat_time = current_beat_time
                                    else:
                                        if (
                                            last_good_beat_time is None
                                            or (current_beat_time - last_good_beat_time) > CONSECUTIVE_GOOD_INTERVAL
                                        ):
                                            good_combo = 1
                                        else:
                                            prev_was_good = (
                                                idx_fire > 0
                                                and canonical_beat_matches[idx_fire - 1].get("hit_type") == "good"
                                            )
                                            good_combo = (good_combo + 1) if prev_was_good else 1
                                        last_good_beat_time = current_beat_time
                                next_flash_index += 1
                            if beat_index < len(beat_times):
                                expected_move = get_expected_move(beat_index, move_pattern)
                                next_beat_in = max(0.0, beat_times[beat_index] - timestamp)
                            current_beat_status = beat_status.get(beat_index, "pending") if beat_index < len(beat_times) else None
                        else:
                            # Recompute beat status from current frame (annotate-only or legacy path)
                            while (
                                beat_index < len(beat_times)
                                and timestamp > beat_times[beat_index] + tolerance
                            ):
                                if beat_status.get(beat_index) == "pending":
                                    beat_status[beat_index] = "miss"
                                    beat_score_by_index.setdefault(beat_index, 0.0)
                                    last_miss_time = timestamp
                                    perfect_combo = 0
                                    good_combo = 0
                                    last_perfect_beat_time = None
                                    last_good_beat_time = None
                                beat_index += 1

                            if beat_index < len(beat_times):
                                expected_move = get_expected_move(beat_index, move_pattern)
                                next_beat_in = max(0.0, beat_times[beat_index] - timestamp)

                                if abs(timestamp - beat_times[beat_index]) <= tolerance:
                                    if beat_status.get(beat_index) == "pending":
                                        if move == expected_move or move == MoveLabel.PUNCH:
                                            time_offset = abs(timestamp - beat_times[beat_index])
                                            if tolerance > 0:
                                                timing_score = 1.0 - (
                                                    (time_offset / tolerance)
                                                    * (1.0 - MIN_TIMING_SCORE)
                                                )
                                            else:
                                                timing_score = 1.0 if time_offset == 0 else 0.0
                                            timing_score = max(0.0, min(1.0, timing_score))
                                            beat_score_by_index[beat_index] = timing_score
                                            beat_status[beat_index] = (
                                                "perfect" if time_offset <= PERFECT_HIT_THRESHOLD else "good"
                                            )
                                            last_hit_type = beat_status[beat_index]
                                            if last_hit_type == "perfect":
                                                perfect_count += 1
                                            else:
                                                good_count += 1
                                            last_hit_time = timestamp
                                            current_beat_time = beat_times[beat_index]
                                            if last_hit_type == "perfect":
                                                if (
                                                    last_perfect_beat_time is None
                                                    or (current_beat_time - last_perfect_beat_time) > CONSECUTIVE_PERFECT_INTERVAL
                                                ):
                                                    perfect_combo = 1
                                                else:
                                                    prev_was_perfect = (
                                                        beat_index > 0
                                                        and beat_status.get(beat_index - 1) == "perfect"
                                                    )
                                                    perfect_combo = (perfect_combo + 1) if prev_was_perfect else 1
                                                last_perfect_beat_time = current_beat_time
                                            else:
                                                if (
                                                    last_good_beat_time is None
                                                    or (current_beat_time - last_good_beat_time) > CONSECUTIVE_GOOD_INTERVAL
                                                ):
                                                    good_combo = 1
                                                else:
                                                    prev_was_good = (
                                                        beat_index > 0
                                                        and beat_status.get(beat_index - 1) == "good"
                                                    )
                                                    good_combo = (good_combo + 1) if prev_was_good else 1
                                                last_good_beat_time = current_beat_time
                                current_beat_status = beat_status.get(beat_index, "pending")

                    # Flash overlays for recent hit/miss (perfect / good / miss)
                    flash_elapsed = None
                    if last_hit_time is not None and (timestamp - last_hit_time) <= flash_duration:
                        flash = last_hit_type  # "perfect" or "good"
                        flash_elapsed = timestamp - last_hit_time
                    elif last_miss_time is not None and (timestamp - last_miss_time) <= flash_duration:
                        flash = "miss"
                        flash_elapsed = timestamp - last_miss_time

                    beat_counter_flash_elapsed = None
                    if (
                        last_counter_tick_time is not None
                        and (timestamp - last_counter_tick_time) <= 0.18
                    ):
                        beat_counter_flash_elapsed = timestamp - last_counter_tick_time

                    # Apply pose continuity filter BEFORE stabilization
                    # This prevents target switching by rejecting inconsistent poses
                    continuity_filtered_landmarks, cont_dbg = self._check_pose_continuity(
                        landmarks, frame_number, width, height
                    )
                    
                    # Add continuity debug info to details
                    details["cont_dbg"] = cont_dbg
                    
                    # Debug output for continuity (rate-limited)
                    if POSE_CONTINUITY_DEBUG and frame_number % max(1, POSE_CONTINUITY_DEBUG_EVERY_N) == 0:
                        if frame_number != self._cont_last_debug_frame:
                            self._cont_last_debug_frame = frame_number
                            print(
                                f"[cont] f={frame_number} locked={cont_dbg['locked']} ok={int(cont_dbg['sig_ok'])} "
                                f"jump={cont_dbg['center_jump']:.0f} ratio={cont_dbg['size_ratio']:.2f} "
                                f"bad={cont_dbg['bad_streak']} rej={int(cont_dbg['rejected'])} streak={cont_dbg['reacq_streak']}"
                            )

                    # Apply landmark stabilization for annotation only (if enabled)
                    # Pass continuity-filtered landmarks (may be None if rejected)
                    stabilized_landmarks, stab_dbg = self._stabilize_for_annotation(
                        continuity_filtered_landmarks, frame_number, width, height
                    )

                    # Add stabilization debug info to details
                    details["stab_dbg"] = stab_dbg

                    # Debug output (rate-limited)
                    if STAB_DEBUG and frame_number % max(1, STAB_DEBUG_EVERY_N_FRAMES) == 0:
                        if frame_number != self._stab_last_debug_frame:
                            self._stab_last_debug_frame = frame_number
                            print(
                                f"[stab] f={frame_number} pose={int(stab_dbg['pose_detected'])} "
                                f"miss={stab_dbg['pose_missing_streak']} held={int(stab_dbg['held_pose'])} "
                                f"hidden={int(stab_dbg['hidden'])} reacq={stab_dbg['reacquire_blend_remaining']} "
                                f"clamp={stab_dbg.get('clamp_count', 0)} reject={stab_dbg.get('reject_count', 0)}"
                            )

                    # Annotate the frame (pass hit_combo, perfect/good counts, flash timing)
                    annotated = annotate_frame(
                        frame=frame,
                        landmarks=stabilized_landmarks,
                        move=move,
                        confidence=confidence,
                        timestamp=timestamp,
                        frame_number=frame_number,
                        classification_details=details,
                        beat_times=beat_times,
                        expected_move=expected_move,
                        beat_status=current_beat_status,
                        next_beat_in=next_beat_in,
                        flash=flash,
                        flash_elapsed=flash_elapsed,
                        flash_duration=flash_duration,
                        hit_combo=perfect_combo if flash == "perfect" else (good_combo if flash == "good" else 0),
                        perfect_count=perfect_count,
                        good_count=good_count,
                        total_beats=total_beats,
                        beats_elapsed_count=beats_elapsed_count,
                        beat_counter_flash_elapsed=beat_counter_flash_elapsed,
                        show_labels=show_labels,
                        show_debug=show_debug,
                        beat_tolerance=tolerance,
                        show_body=draw_body
                    )

                    # Write annotated frame
                    writer.write(annotated)

                    frame_number += 1
                    if use_tqdm:
                        progress.update(1)

                # Finalize pending beats at end-of-video as misses for summary (only when not using canonical).
                if beat_times and not use_canonical:
                    for idx in range(len(beat_times)):
                        if beat_status.get(idx) == "pending":
                            beat_status[idx] = "miss"
                            beat_score_by_index.setdefault(idx, 0.0)

                # Build summary values. Prefer externally provided scoring summary
                # (from scorer) so end slate matches report JSON exactly.
                total_beats_local = len(beat_times) if beat_times else 0
                missed_local = max(0, total_beats_local - perfect_count - good_count)
                score_local = (
                    round(
                        (sum(beat_score_by_index.values()) / total_beats_local) * 100.0,
                        2,
                    )
                    if total_beats_local > 0
                    else 0.0
                )

                score_for_slate = score_local
                total_for_slate = total_beats_local
                miss_for_slate = missed_local
                good_for_slate = good_count
                perfect_for_slate = perfect_count
                tolerance_for_slate: Optional[float] = tolerance
                miss_reasons_for_slate: Dict[str, int] = {}

                if summary_data:
                    score_for_slate = float(summary_data.get("score", score_for_slate))
                    total_for_slate = int(summary_data.get("total_beats", total_for_slate))
                    miss_for_slate = int(summary_data.get("missed_beats", miss_for_slate))
                    good_for_slate = int(summary_data.get("good_count", good_for_slate))
                    perfect_for_slate = int(summary_data.get("perfect_count", perfect_for_slate))
                    tol_raw = summary_data.get("tolerance_used", tolerance_for_slate)
                    if tol_raw is not None:
                        try:
                            tolerance_for_slate = float(tol_raw)
                        except (TypeError, ValueError):
                            pass
                    mr_raw = summary_data.get("miss_reasons", {})
                    if isinstance(mr_raw, dict):
                        for k, v in mr_raw.items():
                            try:
                                miss_reasons_for_slate[str(k)] = int(v)
                            except (TypeError, ValueError):
                                continue

                correct_for_slate = max(0, total_for_slate - miss_for_slate)
                hit_accuracy_pct: Optional[float] = None
                if total_for_slate > 0:
                    hit_accuracy_pct = (correct_for_slate / total_for_slate) * 100.0

                windows_for_slate = beat_windows
                if not windows_for_slate and summary_data and summary_data.get("beat_windows"):
                    windows_for_slate = summary_data.get("beat_windows")

                if windows_for_slate:
                    window_text = "; ".join(
                        f"{float(w[0]):.2f}s - {float(w[1]):.2f}s"
                        for w in windows_for_slate
                    )
                elif beat_times:
                    window_text = f"{min(beat_times):.2f}s - {max(beat_times):.2f}s"
                else:
                    window_text = "N/A"

                # Append black summary slate at end of annotated video.
                if ANNOTATION_END_SUMMARY_ENABLED:
                    slate_seconds = max(
                        5.0, min(9.0, float(ANNOTATION_END_SUMMARY_DURATION_SEC))
                    )
                    slate_frames = max(1, int(round(out_fps * slate_seconds)))

                    title = "Dance Evaluation Final Report"
                    score_text = (
                        f"Score: {score_for_slate:.2f} / 100"
                        if total_for_slate > 0
                        else "Score: N/A"
                    )
                    window_line = f"Beat Window: {window_text}"
                    report_line = (
                        f"Beat Report: Perfect {perfect_for_slate} | "
                        f"Good {good_for_slate} | Miss {miss_for_slate}"
                    )
                    total_line = f"Total Beats: {total_for_slate}   Hits: {correct_for_slate}"
                    accuracy_line = (
                        f"Hit Accuracy: {hit_accuracy_pct:.1f}%"
                        if hit_accuracy_pct is not None
                        else "Hit Accuracy: N/A"
                    )
                    tolerance_line = (
                        f"Scoring Tolerance: +/-{float(tolerance_for_slate):.2f}s"
                        if tolerance_for_slate is not None
                        else "Scoring Tolerance: N/A"
                    )
                    miss_reason_line = None
                    if miss_reasons_for_slate:
                        top_reasons = sorted(
                            miss_reasons_for_slate.items(),
                            key=lambda item: (-item[1], item[0]),
                        )[:2]
                        miss_reason_line = "Top Miss Reasons: " + ", ".join(
                            f"{name.replace('_', ' ')} ({count})" for name, count in top_reasons
                        )

                    font = cv2.FONT_HERSHEY_SIMPLEX
                    side_padding = max(20, int(width * 0.04))
                    max_text_width = max(100, width - (2 * side_padding))
                    line_gap = max(12, int(height * 0.018))

                    def _wrap_text(text: str, scale: float, thickness: int) -> List[str]:
                        words = text.split(" ")
                        if not words:
                            return [text]

                        wrapped: List[str] = []
                        current = words[0]
                        for w in words[1:]:
                            candidate = f"{current} {w}"
                            (tw, _), _ = cv2.getTextSize(
                                candidate, font, scale, thickness
                            )
                            if tw <= max_text_width:
                                current = candidate
                            else:
                                wrapped.append(current)
                                current = w
                        wrapped.append(current)
                        return wrapped

                    def _fit_scale(text: str, base_scale: float, thickness: int) -> float:
                        scale = base_scale
                        min_scale = 0.55
                        while scale > min_scale:
                            (tw, _), _ = cv2.getTextSize(text, font, scale, thickness)
                            if tw <= max_text_width:
                                break
                            scale -= 0.05
                        return max(min_scale, scale)

                    line_specs: List[Tuple[str, float, int]] = []
                    line_specs.append((title, _fit_scale(title, 1.05, 2), 2))
                    line_specs.append((score_text, _fit_scale(score_text, 0.95, 2), 2))
                    line_specs.append((accuracy_line, _fit_scale(accuracy_line, 0.88, 2), 2))

                    for wrapped_line in _wrap_text(window_line, 0.80, 2):
                        line_specs.append(
                            (wrapped_line, _fit_scale(wrapped_line, 0.80, 2), 2)
                        )

                    for wrapped_line in _wrap_text(report_line, 0.90, 2):
                        line_specs.append(
                            (wrapped_line, _fit_scale(wrapped_line, 0.90, 2), 2)
                        )

                    line_specs.append((total_line, _fit_scale(total_line, 0.90, 2), 2))
                    line_specs.append((tolerance_line, _fit_scale(tolerance_line, 0.82, 2), 2))
                    if miss_reason_line:
                        for wrapped_line in _wrap_text(miss_reason_line, 0.76, 2):
                            line_specs.append(
                                (wrapped_line, _fit_scale(wrapped_line, 0.76, 2), 2)
                            )

                    line_heights: List[int] = []
                    for text, scale, thickness in line_specs:
                        (_tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
                        line_heights.append(th)

                    block_height = sum(line_heights) + (line_gap * (len(line_specs) - 1))
                    block_top = max(side_padding, (height - block_height) // 2)

                    for _ in range(slate_frames):
                        summary_frame = np.zeros((height, width, 3), dtype=np.uint8)

                        y = block_top
                        for idx, (text, scale, thickness) in enumerate(line_specs):
                            (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
                            x = max(side_padding, (width - tw) // 2)
                            baseline_y = y + th
                            cv2.putText(
                                summary_frame,
                                text,
                                (x, baseline_y),
                                font,
                                scale,
                                (255, 255, 255),
                                thickness,
                                cv2.LINE_AA,
                            )
                            y = baseline_y + line_gap

                        writer.write(summary_frame)

        except Exception as e:
            print(f"Error during export: {e}")
            success = False
            if debug_ctx and debug_ctx.is_skeleton_enabled():
                video_stem = Path(input_path).stem
                skel_dir = debug_ctx.video_skeleton_dir(video_stem)
                err_entry = {"stage": "export", "message": str(e), "type": type(e).__name__}
                debug_ctx.write_json(skel_dir / "annotation_errors.json", [err_entry])
                debug_ctx.record_debug_file(f"videos/{video_stem}/skeleton_annotation/annotation_errors.json")

        finally:
            cap.release()
            if use_tqdm:
                progress.close()

        if success:
            print(f"  Annotated video saved: {output_path}")

        return success
