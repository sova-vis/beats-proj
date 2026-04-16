from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime


Point = tuple[float, float]


@dataclass(frozen=True)
class PunchLogicConfig:
    ema_alpha: float = 0.32
    min_landmark_visibility: float = 0.22
    min_landmark_presence: float = 0.22
    min_shoulder_width_px: float = 20.0

    geometry_clearance_weight: float = 0.95
    geometry_extension_distance_weight: float = 0.55
    geometry_elbow_extension_weight: float = 0.35
    geometry_torso_extension_weight: float = 1.05
    geometry_horizontal_extension_weight: float = 1.00
    motion_wrist_velocity_weight: float = 1.15
    motion_wrist_acceleration_weight: float = 0.45
    motion_wrist_travel_weight: float = 0.80
    motion_relative_velocity_weight: float = 1.10
    motion_torso_extension_velocity_weight: float = 0.95
    motion_horizontal_velocity_weight: float = 1.00
    motion_elbow_angular_weight: float = 0.25
    low_quality_penalty_weight: float = 0.35
    torso_jump_penalty_weight: float = 0.85
    torso_acceleration_penalty_weight: float = 0.20
    bilateral_symmetry_penalty_weight: float = 0.90
    launch_distance_penalty_weight: float = 1.05
    static_raise_penalty_weight: float = 0.90
    guard_pose_penalty_weight: float = 1.10

    target_clearance_norm: float = 0.18
    target_extension_distance_norm: float = 0.95
    target_elbow_angle_deg: float = 145.0
    target_torso_extension_norm: float = 0.30
    target_horizontal_extension_norm: float = 0.26
    target_wrist_upward_velocity_norm: float = 1.55
    target_wrist_acceleration_norm: float = 6.5
    target_wrist_travel_norm: float = 0.36
    target_relative_velocity_norm: float = 1.05
    target_torso_extension_velocity_norm: float = 1.10
    target_horizontal_velocity_norm: float = 1.00
    target_elbow_angular_velocity_deg_per_sec: float = 180.0
    max_guard_distance_norm: float = 1.18
    max_guard_horizontal_extension_norm: float = 0.34
    guard_elbow_angle_deg_threshold: float = 112.0

    candidate_enter_score: float = 4.10
    candidate_exit_score: float = 2.30
    trigger_score: float = 5.90
    min_persistence_frames: int = 3
    candidate_segment_gap_seconds: float = 0.14
    peak_prominence_window_seconds: float = 0.30
    default_peak_spacing_seconds: float = 0.54
    dense_peak_spacing_seconds: float = 0.44
    dense_segment_duration_seconds: float = 0.90
    minimum_peak_prominence: float = 0.72
    minimum_peak_score: float = 6.00
    minimum_valley_drop: float = 0.24
    merge_both_window_seconds: float = 0.12

    torso_jump_velocity_norm_threshold: float = 0.75
    torso_jump_acceleration_norm_threshold: float = 4.5
    bilateral_similarity_tolerance: float = 0.22
    history_size: int = 8
    minimum_event_confidence: float = 0.48
    min_event_extension_gain_norm: float = 0.18
    min_event_retraction_drop_norm: float = 0.10
    max_event_launch_distance_norm: float = 1.28
    min_opposite_arm_score_margin: float = 0.35
    duplicate_event_window_seconds: float = 0.12
    post_recovery_dedupe_window_seconds: float = 0.18
    duplicate_event_min_retraction_drop_norm: float = 0.14
    min_peak_clearance_norm: float = 0.05
    recovery_window_gap_seconds: float = 0.35
    recovery_window_padding_seconds: float = 0.06
    recovery_both_anchor_padding_seconds: float = 0.45
    recovery_segment_gap_seconds: float = 0.10
    left_recovery_enter_score: float = 1.65
    left_recovery_exit_score: float = 0.90
    left_recovery_peak_score: float = 2.10
    right_recovery_enter_score: float = 1.45
    right_recovery_exit_score: float = 0.80
    right_recovery_peak_score: float = 1.90
    both_recovery_enter_score: float = 1.90
    both_recovery_exit_score: float = 1.00
    both_recovery_peak_score: float = 2.25
    recovery_peak_prominence: float = 0.18
    recovery_peak_spacing_seconds: float = 0.24
    both_recovery_peak_spacing_seconds: float = 0.22
    relabel_to_both_support_threshold: float = 2.10
    relabel_window_seconds: float = 0.10
    recovery_guard_penalty_max: float = 0.45
    recovery_bilateral_penalty_max: float = 0.75

    def to_dict(self) -> dict[str, float | int]:
        return {
            "ema_alpha": self.ema_alpha,
            "min_landmark_visibility": self.min_landmark_visibility,
            "min_landmark_presence": self.min_landmark_presence,
            "min_shoulder_width_px": self.min_shoulder_width_px,
            "geometry_clearance_weight": self.geometry_clearance_weight,
            "geometry_extension_distance_weight": self.geometry_extension_distance_weight,
            "geometry_elbow_extension_weight": self.geometry_elbow_extension_weight,
            "geometry_torso_extension_weight": self.geometry_torso_extension_weight,
            "geometry_horizontal_extension_weight": self.geometry_horizontal_extension_weight,
            "motion_wrist_velocity_weight": self.motion_wrist_velocity_weight,
            "motion_wrist_acceleration_weight": self.motion_wrist_acceleration_weight,
            "motion_wrist_travel_weight": self.motion_wrist_travel_weight,
            "motion_relative_velocity_weight": self.motion_relative_velocity_weight,
            "motion_torso_extension_velocity_weight": self.motion_torso_extension_velocity_weight,
            "motion_horizontal_velocity_weight": self.motion_horizontal_velocity_weight,
            "motion_elbow_angular_weight": self.motion_elbow_angular_weight,
            "low_quality_penalty_weight": self.low_quality_penalty_weight,
            "torso_jump_penalty_weight": self.torso_jump_penalty_weight,
            "torso_acceleration_penalty_weight": self.torso_acceleration_penalty_weight,
            "bilateral_symmetry_penalty_weight": self.bilateral_symmetry_penalty_weight,
            "launch_distance_penalty_weight": self.launch_distance_penalty_weight,
            "static_raise_penalty_weight": self.static_raise_penalty_weight,
            "guard_pose_penalty_weight": self.guard_pose_penalty_weight,
            "target_clearance_norm": self.target_clearance_norm,
            "target_extension_distance_norm": self.target_extension_distance_norm,
            "target_elbow_angle_deg": self.target_elbow_angle_deg,
            "target_torso_extension_norm": self.target_torso_extension_norm,
            "target_horizontal_extension_norm": self.target_horizontal_extension_norm,
            "target_wrist_upward_velocity_norm": self.target_wrist_upward_velocity_norm,
            "target_wrist_acceleration_norm": self.target_wrist_acceleration_norm,
            "target_wrist_travel_norm": self.target_wrist_travel_norm,
            "target_relative_velocity_norm": self.target_relative_velocity_norm,
            "target_torso_extension_velocity_norm": self.target_torso_extension_velocity_norm,
            "target_horizontal_velocity_norm": self.target_horizontal_velocity_norm,
            "target_elbow_angular_velocity_deg_per_sec": self.target_elbow_angular_velocity_deg_per_sec,
            "max_guard_distance_norm": self.max_guard_distance_norm,
            "max_guard_horizontal_extension_norm": self.max_guard_horizontal_extension_norm,
            "guard_elbow_angle_deg_threshold": self.guard_elbow_angle_deg_threshold,
            "candidate_enter_score": self.candidate_enter_score,
            "candidate_exit_score": self.candidate_exit_score,
            "trigger_score": self.trigger_score,
            "min_persistence_frames": self.min_persistence_frames,
            "candidate_segment_gap_seconds": self.candidate_segment_gap_seconds,
            "peak_prominence_window_seconds": self.peak_prominence_window_seconds,
            "default_peak_spacing_seconds": self.default_peak_spacing_seconds,
            "dense_peak_spacing_seconds": self.dense_peak_spacing_seconds,
            "dense_segment_duration_seconds": self.dense_segment_duration_seconds,
            "minimum_peak_prominence": self.minimum_peak_prominence,
            "minimum_peak_score": self.minimum_peak_score,
            "minimum_valley_drop": self.minimum_valley_drop,
            "merge_both_window_seconds": self.merge_both_window_seconds,
            "torso_jump_velocity_norm_threshold": self.torso_jump_velocity_norm_threshold,
            "torso_jump_acceleration_norm_threshold": self.torso_jump_acceleration_norm_threshold,
            "bilateral_similarity_tolerance": self.bilateral_similarity_tolerance,
            "history_size": self.history_size,
            "minimum_event_confidence": self.minimum_event_confidence,
            "min_event_extension_gain_norm": self.min_event_extension_gain_norm,
            "min_event_retraction_drop_norm": self.min_event_retraction_drop_norm,
            "max_event_launch_distance_norm": self.max_event_launch_distance_norm,
            "min_opposite_arm_score_margin": self.min_opposite_arm_score_margin,
            "duplicate_event_window_seconds": self.duplicate_event_window_seconds,
            "post_recovery_dedupe_window_seconds": self.post_recovery_dedupe_window_seconds,
            "duplicate_event_min_retraction_drop_norm": self.duplicate_event_min_retraction_drop_norm,
            "min_peak_clearance_norm": self.min_peak_clearance_norm,
            "recovery_window_gap_seconds": self.recovery_window_gap_seconds,
            "recovery_window_padding_seconds": self.recovery_window_padding_seconds,
            "recovery_both_anchor_padding_seconds": self.recovery_both_anchor_padding_seconds,
            "recovery_segment_gap_seconds": self.recovery_segment_gap_seconds,
            "left_recovery_enter_score": self.left_recovery_enter_score,
            "left_recovery_exit_score": self.left_recovery_exit_score,
            "left_recovery_peak_score": self.left_recovery_peak_score,
            "right_recovery_enter_score": self.right_recovery_enter_score,
            "right_recovery_exit_score": self.right_recovery_exit_score,
            "right_recovery_peak_score": self.right_recovery_peak_score,
            "both_recovery_enter_score": self.both_recovery_enter_score,
            "both_recovery_exit_score": self.both_recovery_exit_score,
            "both_recovery_peak_score": self.both_recovery_peak_score,
            "recovery_peak_prominence": self.recovery_peak_prominence,
            "recovery_peak_spacing_seconds": self.recovery_peak_spacing_seconds,
            "both_recovery_peak_spacing_seconds": self.both_recovery_peak_spacing_seconds,
            "relabel_to_both_support_threshold": self.relabel_to_both_support_threshold,
            "relabel_window_seconds": self.relabel_window_seconds,
            "recovery_guard_penalty_max": self.recovery_guard_penalty_max,
            "recovery_bilateral_penalty_max": self.recovery_bilateral_penalty_max,
        }


@dataclass
class _SmoothingState:
    points: dict[str, Point | None] = field(
        default_factory=lambda: {
            "left_shoulder": None,
            "right_shoulder": None,
            "left_elbow": None,
            "right_elbow": None,
            "left_wrist": None,
            "right_wrist": None,
            "left_hip": None,
            "right_hip": None,
        }
    )


def detect_punches(pose_payload: dict[str, object], config: PunchLogicConfig) -> dict[str, object]:
    frames = pose_payload.get("frames")
    if not isinstance(frames, list):
        raise ValueError("pose_payload must include a 'frames' list.")

    video_info = pose_payload.get("video")
    if not isinstance(video_info, dict):
        raise ValueError("pose_payload must include a 'video' object.")

    fps = float(video_info.get("fps", 0.0))
    if fps <= 0:
        raise ValueError("pose_payload['video']['fps'] must be greater than zero.")

    smoothing_state = _SmoothingState()
    arm_histories: dict[str, deque[dict[str, object]]] = {
        "left": deque(maxlen=config.history_size),
        "right": deque(maxlen=config.history_size),
    }
    torso_history: deque[dict[str, object]] = deque(maxlen=config.history_size)
    frame_states: list[dict[str, object]] = []

    valid_left_arm_frames = 0
    valid_right_arm_frames = 0
    arm_candidate_counts = {"left": 0, "right": 0}

    for frame in frames:
        frame_index = int(frame.get("frame_index", len(frame_states)))
        frame_time_seconds = _frame_time_seconds(frame, fps, frame_index)
        frame_timestamp = _frame_timestamp(frame, frame_time_seconds)
        landmarks = frame.get("landmarks")
        if not isinstance(landmarks, dict):
            landmarks = {}

        current_points = _extract_current_points(landmarks=landmarks, config=config)
        _update_smoothed_points(
            smoothing_state=smoothing_state,
            current_points=current_points,
            alpha=config.ema_alpha,
        )

        shoulder_width_px = _shoulder_width_px(smoothing_state.points)
        torso_center_px = _torso_center_px(smoothing_state.points)
        torso_state = _compute_torso_state(
            torso_center_px=torso_center_px,
            shoulder_width_px=shoulder_width_px,
            frame_time_seconds=frame_time_seconds,
            history=torso_history,
            config=config,
        )

        left_arm_state = _analyze_arm(
            side="left",
            frame_time_seconds=frame_time_seconds,
            landmarks=landmarks,
            current_points=current_points,
            smoothed_points=smoothing_state.points,
            shoulder_width_px=shoulder_width_px,
            torso_center_px=torso_center_px,
            torso_state=torso_state,
            history=arm_histories["left"],
            config=config,
        )
        right_arm_state = _analyze_arm(
            side="right",
            frame_time_seconds=frame_time_seconds,
            landmarks=landmarks,
            current_points=current_points,
            smoothed_points=smoothing_state.points,
            shoulder_width_px=shoulder_width_px,
            torso_center_px=torso_center_px,
            torso_state=torso_state,
            history=arm_histories["right"],
            config=config,
        )

        bilateral_penalty = _compute_bilateral_penalty(
            left_arm_state=left_arm_state,
            right_arm_state=right_arm_state,
            torso_state=torso_state,
            config=config,
        )
        left_arm_state = _apply_bilateral_penalty(left_arm_state, bilateral_penalty, config)
        right_arm_state = _apply_bilateral_penalty(right_arm_state, bilateral_penalty, config)

        if left_arm_state["valid"]:
            valid_left_arm_frames += 1
        if right_arm_state["valid"]:
            valid_right_arm_frames += 1
        if left_arm_state["candidate"]:
            arm_candidate_counts["left"] += 1
        if right_arm_state["candidate"]:
            arm_candidate_counts["right"] += 1

        candidate_sides: list[str] = []
        if left_arm_state["candidate"]:
            candidate_sides.append("left")
        if right_arm_state["candidate"]:
            candidate_sides.append("right")

        representative_side = "none"
        representative_score = 0.0
        if candidate_sides:
            if len(candidate_sides) == 2:
                representative_side = "both"
                representative_score = max(
                    float(left_arm_state["score"]),
                    float(right_arm_state["score"]),
                )
            else:
                representative_side = candidate_sides[0]
                representative_score = float(
                    left_arm_state["score"] if representative_side == "left" else right_arm_state["score"]
                )

        frame_states.append(
            {
                "frame_index": frame_index,
                "time_seconds": round(frame_time_seconds, 6),
                "timestamp": frame_timestamp,
                "torso": torso_state,
                "shoulder_width_px": _round_or_none(shoulder_width_px),
                "bilateral_penalty": round(bilateral_penalty, 6),
                "candidate_sides": candidate_sides,
                "representative_side": representative_side,
                "representative_score": round(representative_score, 6),
                "arms": {
                    "left": left_arm_state,
                    "right": right_arm_state,
                },
            }
        )

        _update_arm_history(
            history=arm_histories["left"],
            frame_time_seconds=frame_time_seconds,
            arm_state=left_arm_state,
        )
        _update_arm_history(
            history=arm_histories["right"],
            frame_time_seconds=frame_time_seconds,
            arm_state=right_arm_state,
        )
        _update_torso_history(
            history=torso_history,
            frame_time_seconds=frame_time_seconds,
            torso_center_px=torso_center_px,
            torso_state=torso_state,
        )

    _attach_recovery_scores(frame_states=frame_states, config=config)

    left_arm_events = _collect_arm_events(frame_states=frame_states, side="left", fps=fps, config=config)
    right_arm_events = _collect_arm_events(frame_states=frame_states, side="right", fps=fps, config=config)
    pass1_punches = _merge_arm_events(
        left_arm_events=left_arm_events,
        right_arm_events=right_arm_events,
        config=config,
    )
    pass1_punches = _relabel_single_arm_events_to_both(
        punches=pass1_punches,
        frame_states=frame_states,
        config=config,
    )
    recovery_windows = _build_recovery_windows(
        frame_states=frame_states,
        anchor_punches=pass1_punches,
        fps=fps,
        config=config,
    )
    recovered_punches = _recover_pass2_punches(
        frame_states=frame_states,
        anchor_punches=pass1_punches,
        recovery_windows=recovery_windows,
        fps=fps,
        config=config,
    )
    punches = _finalize_combined_punches(
        anchor_punches=pass1_punches,
        recovered_punches=recovered_punches,
        frame_states=frame_states,
        config=config,
    )

    left_punch_count = sum(1 for punch in punches if punch["side"] == "left")
    right_punch_count = sum(1 for punch in punches if punch["side"] == "right")
    both_punch_count = sum(1 for punch in punches if punch["side"] == "both")
    pass1_punch_count = sum(1 for punch in punches if str(punch.get("detection_pass")) == "pass1")
    pass2_punch_count = sum(1 for punch in punches if str(punch.get("detection_pass")) == "pass2_recovered")
    recovered_left_count = sum(
        1
        for punch in punches
        if str(punch.get("detection_pass")) == "pass2_recovered" and punch["side"] == "left"
    )
    recovered_right_count = sum(
        1
        for punch in punches
        if str(punch.get("detection_pass")) == "pass2_recovered" and punch["side"] == "right"
    )
    recovered_both_count = sum(
        1
        for punch in punches
        if str(punch.get("detection_pass")) == "pass2_recovered" and punch["side"] == "both"
    )

    punch_times = [
        {
            "index": punch["index"],
            "side": punch["side"],
            "time_seconds": punch["trigger_time_seconds"],
            "timestamp": punch["trigger_timestamp"],
        }
        for punch in punches
    ]

    result: dict[str, object] = {
        "schema_version": 2,
        "generated_at": _utc_now(),
        "task": "punch_detection",
        "summary": {
            "punch_count": len(punches),
            "left_punch_count": left_punch_count,
            "right_punch_count": right_punch_count,
            "both_punch_count": both_punch_count,
            "pass1_punch_count": pass1_punch_count,
            "pass2_recovered_count": pass2_punch_count,
            "recovered_left_count": recovered_left_count,
            "recovered_right_count": recovered_right_count,
            "recovered_both_count": recovered_both_count,
            "raw_left_arm_event_count": len(left_arm_events),
            "raw_right_arm_event_count": len(right_arm_events),
            "processed_frame_count": len(frames),
            "frames_with_valid_left_arm": valid_left_arm_frames,
            "frames_with_valid_right_arm": valid_right_arm_frames,
            "frames_with_left_candidates": arm_candidate_counts["left"],
            "frames_with_right_candidates": arm_candidate_counts["right"],
        },
        "punch_times": punch_times,
        "punches": punches,
        "frame_states": frame_states,
        "diagnostics": {
            "config_snapshot": config.to_dict(),
            "raw_arm_event_counts": {
                "left": len(left_arm_events),
                "right": len(right_arm_events),
            },
            "pass_counts": {
                "pass1": pass1_punch_count,
                "pass2_recovered": pass2_punch_count,
            },
            "recovery_windows": recovery_windows,
            "side_totals": {
                "left": {
                    "punch_count": left_punch_count,
                    "recovered_punch_count": recovered_left_count,
                    "valid_frame_count": valid_left_arm_frames,
                    "candidate_frame_count": arm_candidate_counts["left"],
                },
                "right": {
                    "punch_count": right_punch_count,
                    "recovered_punch_count": recovered_right_count,
                    "valid_frame_count": valid_right_arm_frames,
                    "candidate_frame_count": arm_candidate_counts["right"],
                },
                "both": {
                    "punch_count": both_punch_count,
                    "recovered_punch_count": recovered_both_count,
                },
            },
        },
    }

    input_reference = pose_payload.get("input_reference")
    if isinstance(input_reference, dict):
        result["input_reference"] = input_reference

    return result


def _attach_recovery_scores(
    frame_states: list[dict[str, object]],
    config: PunchLogicConfig,
) -> None:
    for frame_state in frame_states:
        left_arm_state = frame_state["arms"]["left"]
        right_arm_state = frame_state["arms"]["right"]
        left_recovery_score = _arm_recovery_score(side="left", arm_state=left_arm_state, config=config)
        right_recovery_score = _arm_recovery_score(side="right", arm_state=right_arm_state, config=config)
        both_recovery_score = _both_recovery_score(
            left_arm_state=left_arm_state,
            right_arm_state=right_arm_state,
            bilateral_penalty=float(frame_state["bilateral_penalty"]),
            config=config,
        )
        frame_state["left_recovery_score"] = round(left_recovery_score, 6)
        frame_state["right_recovery_score"] = round(right_recovery_score, 6)
        frame_state["both_recovery_score"] = round(both_recovery_score, 6)


def _arm_recovery_score(
    side: str,
    arm_state: dict[str, object],
    config: PunchLogicConfig,
) -> float:
    if not arm_state["valid"]:
        return 0.0

    components = arm_state["score_components"]
    positive_score = (
        0.45 * float(components["clearance"])
        + 0.55 * float(components["torso_extension"])
        + 0.55 * float(components["horizontal_extension"])
        + 0.45 * float(components["relative_velocity"])
        + 0.35 * float(components["wrist_velocity"])
        + 0.40 * float(components["torso_extension_velocity"])
        + 0.45 * float(components["horizontal_velocity"])
        + 0.20 * float(components["elbow_extension"])
    )
    if side == "right":
        positive_score += (
            0.25 * float(components["horizontal_extension"])
            + 0.25 * float(components["horizontal_velocity"])
            + 0.10 * float(components["elbow_angular_velocity"])
        )
    else:
        positive_score += (
            0.10 * float(components["wrist_travel"])
            + 0.08 * float(components["elbow_angular_velocity"])
        )

    penalty_score = (
        1.00 * float(components["guard_pose"])
        + 0.55 * float(components["static_raise"])
        + 0.40 * float(components["bilateral_symmetry"])
        + 0.25 * float(components["torso_jump"])
    )
    readiness_bonus = 0.0
    if bool(arm_state["launch_ready"]):
        readiness_bonus += 0.20
    if bool(arm_state["extension_ready"]):
        readiness_bonus += 0.25
    if bool(arm_state["trigger_ready"]):
        readiness_bonus += 0.20

    return max(0.0, positive_score - penalty_score + readiness_bonus)


def _both_recovery_score(
    left_arm_state: dict[str, object],
    right_arm_state: dict[str, object],
    bilateral_penalty: float,
    config: PunchLogicConfig,
) -> float:
    if not left_arm_state["valid"] or not right_arm_state["valid"]:
        return 0.0

    left_components = left_arm_state["score_components"]
    right_components = right_arm_state["score_components"]
    left_support = max(
        float(left_components["clearance"]),
        float(left_components["torso_extension"]),
        float(left_components["horizontal_extension"]),
        float(left_components["relative_velocity"]),
        float(left_components["horizontal_velocity"]),
    )
    right_support = max(
        float(right_components["clearance"]),
        float(right_components["torso_extension"]),
        float(right_components["horizontal_extension"]),
        float(right_components["relative_velocity"]),
        float(right_components["horizontal_velocity"]),
    )
    shared_clearance = min(
        max(_maybe_float(left_arm_state.get("clearance_norm")) or 0.0, 0.0),
        max(_maybe_float(right_arm_state.get("clearance_norm")) or 0.0, 0.0),
    )
    if shared_clearance <= 0.0:
        return 0.0

    low_guard = 1.0 - _clip(
        (
            float(left_components["guard_pose"])
            + float(right_components["guard_pose"])
        )
        / max(config.guard_pose_penalty_weight * 2.0, 0.01),
        0.0,
        1.0,
    )
    support_score = (0.90 * min(left_support, right_support)) + (0.35 * max(left_support, right_support))
    bilateral_cost = 0.20 * bilateral_penalty
    return max(0.0, support_score + (0.65 * shared_clearance) + (0.25 * low_guard) - bilateral_cost)


def _extract_current_points(
    landmarks: dict[str, object],
    config: PunchLogicConfig,
) -> dict[str, Point]:
    current_points: dict[str, Point] = {}
    for landmark_name in (
        "left_shoulder",
        "right_shoulder",
        "left_elbow",
        "right_elbow",
        "left_wrist",
        "right_wrist",
        "left_hip",
        "right_hip",
    ):
        point = _extract_point(landmarks=landmarks, landmark_name=landmark_name, config=config)
        if point is not None:
            current_points[landmark_name] = point
    return current_points


def _extract_point(
    landmarks: dict[str, object],
    landmark_name: str,
    config: PunchLogicConfig,
) -> Point | None:
    payload = landmarks.get(landmark_name)
    if not isinstance(payload, dict):
        return None

    visibility = _maybe_float(payload.get("visibility"))
    presence = _maybe_float(payload.get("presence"))
    if visibility is not None and visibility < config.min_landmark_visibility:
        return None
    if presence is not None and presence < config.min_landmark_presence:
        return None

    x_px = _maybe_float(payload.get("x_px"))
    y_px = _maybe_float(payload.get("y_px"))
    if x_px is None or y_px is None:
        return None

    return float(x_px), float(y_px)


def _update_smoothed_points(
    smoothing_state: _SmoothingState,
    current_points: dict[str, Point],
    alpha: float,
) -> None:
    for landmark_name, current_point in current_points.items():
        previous_point = smoothing_state.points[landmark_name]
        smoothing_state.points[landmark_name] = _ema_point(
            current_point=current_point,
            previous_point=previous_point,
            alpha=alpha,
        )


def _analyze_arm(
    side: str,
    frame_time_seconds: float,
    landmarks: dict[str, object],
    current_points: dict[str, Point],
    smoothed_points: dict[str, Point | None],
    shoulder_width_px: float | None,
    torso_center_px: Point | None,
    torso_state: dict[str, object],
    history: deque[dict[str, object]],
    config: PunchLogicConfig,
) -> dict[str, object]:
    shoulder_name = f"{side}_shoulder"
    elbow_name = f"{side}_elbow"
    wrist_name = f"{side}_wrist"
    hip_name = f"{side}_hip"
    opposite_shoulder_name = "right_shoulder" if side == "left" else "left_shoulder"

    shoulder_point = smoothed_points.get(shoulder_name)
    elbow_point = smoothed_points.get(elbow_name)
    wrist_point = smoothed_points.get(wrist_name)
    hip_point = smoothed_points.get(hip_name)
    opposite_shoulder_point = smoothed_points.get(opposite_shoulder_name)

    has_current_required_points = (
        shoulder_name in current_points
        and elbow_name in current_points
        and wrist_name in current_points
        and opposite_shoulder_name in current_points
    )
    valid = bool(
        has_current_required_points
        and shoulder_point is not None
        and elbow_point is not None
        and wrist_point is not None
        and opposite_shoulder_point is not None
        and shoulder_width_px is not None
        and shoulder_width_px >= config.min_shoulder_width_px
    )
    if not valid:
        return _empty_arm_state()

    clearance_px = shoulder_point[1] - wrist_point[1]
    clearance_norm = clearance_px / shoulder_width_px
    extension_distance_norm = _distance(shoulder_point, wrist_point) / shoulder_width_px
    elbow_angle_deg = _compute_angle(shoulder_point, elbow_point, wrist_point) or 0.0
    quality_score = _compute_quality_score(
        landmarks=landmarks,
        landmark_names=(shoulder_name, elbow_name, wrist_name, hip_name, opposite_shoulder_name),
    )

    relative_wrist_y_norm = None
    torso_distance_norm = None
    shoulder_outward_extension_norm = 0.0
    if torso_center_px is not None:
        relative_wrist_y_norm = (wrist_point[1] - torso_center_px[1]) / shoulder_width_px
        torso_distance_norm = _distance(torso_center_px, wrist_point) / shoulder_width_px
    side_direction = -1.0 if side == "left" else 1.0
    shoulder_outward_extension_norm = max(
        0.0,
        side_direction * (wrist_point[0] - shoulder_point[0]) / shoulder_width_px,
    )

    previous_entry = history[-1] if history else None
    upward_velocity_norm = 0.0
    relative_velocity_norm = 0.0
    wrist_acceleration_norm = 0.0
    wrist_travel_norm = 0.0
    torso_extension_velocity_norm = 0.0
    horizontal_extension_velocity_norm = 0.0
    elbow_angular_velocity_deg_per_sec = 0.0

    if previous_entry is not None:
        previous_time_seconds = _maybe_float(previous_entry.get("time_seconds"))
        delta_time = _safe_delta_time(frame_time_seconds, previous_time_seconds)
        if delta_time is not None:
            previous_wrist_point = previous_entry.get("wrist_point")
            if isinstance(previous_wrist_point, tuple):
                upward_velocity_norm = max(
                    0.0,
                    (previous_wrist_point[1] - wrist_point[1]) / shoulder_width_px / delta_time,
                )

            previous_relative_wrist_y = _maybe_float(previous_entry.get("relative_wrist_y_norm"))
            if relative_wrist_y_norm is not None and previous_relative_wrist_y is not None:
                relative_velocity_norm = max(
                    0.0,
                    (previous_relative_wrist_y - relative_wrist_y_norm) / delta_time,
                )

            previous_torso_distance_norm = _maybe_float(previous_entry.get("torso_distance_norm"))
            if torso_distance_norm is not None and previous_torso_distance_norm is not None:
                torso_extension_velocity_norm = max(
                    0.0,
                    (torso_distance_norm - previous_torso_distance_norm) / delta_time,
                )
            previous_horizontal_extension_norm = _maybe_float(previous_entry.get("horizontal_extension_norm"))
            if previous_horizontal_extension_norm is not None:
                horizontal_extension_velocity_norm = max(
                    0.0,
                    (shoulder_outward_extension_norm - previous_horizontal_extension_norm) / delta_time,
                )

            previous_wrist_velocity = _maybe_float(previous_entry.get("wrist_vertical_velocity_norm"))
            if previous_wrist_velocity is not None:
                wrist_acceleration_norm = max(
                    0.0,
                    (upward_velocity_norm - previous_wrist_velocity) / delta_time,
                )

            previous_elbow_angle = _maybe_float(previous_entry.get("elbow_angle_deg"))
            if previous_elbow_angle is not None:
                elbow_angular_velocity_deg_per_sec = max(
                    0.0,
                    (elbow_angle_deg - previous_elbow_angle) / delta_time,
                )

    if history:
        lookback_index = max(0, len(history) - min(len(history), 3))
        lookback_entry = history[lookback_index]
        lookback_wrist_point = lookback_entry.get("wrist_point")
        if isinstance(lookback_wrist_point, tuple):
            wrist_travel_norm = _distance(wrist_point, lookback_wrist_point) / shoulder_width_px

    recent_guard_distance_norm = torso_distance_norm if torso_distance_norm is not None else 0.0
    if torso_distance_norm is not None:
        recent_guard_candidates = [torso_distance_norm]
        for entry in history:
            historical_distance = _maybe_float(entry.get("torso_distance_norm"))
            if historical_distance is not None:
                recent_guard_candidates.append(historical_distance)
        recent_guard_distance_norm = min(recent_guard_candidates) if recent_guard_candidates else torso_distance_norm
    extension_from_guard_norm = max(0.0, (torso_distance_norm or 0.0) - recent_guard_distance_norm)

    clearance_component = _feature_component(
        raw_value=max(clearance_norm + 0.05, 0.0),
        target_value=config.target_clearance_norm + 0.05,
    )
    extension_distance_component = _feature_component(
        raw_value=max(extension_distance_norm - 0.62, 0.0),
        target_value=max(config.target_extension_distance_norm - 0.62, 0.01),
    )
    elbow_extension_component = _feature_component(
        raw_value=max(elbow_angle_deg - 95.0, 0.0),
        target_value=max(config.target_elbow_angle_deg - 95.0, 1.0),
    )
    torso_extension_component = _feature_component(
        raw_value=extension_from_guard_norm,
        target_value=config.target_torso_extension_norm,
    )
    horizontal_extension_component = _feature_component(
        raw_value=shoulder_outward_extension_norm,
        target_value=config.target_horizontal_extension_norm,
    )
    wrist_velocity_component = _feature_component(
        raw_value=upward_velocity_norm,
        target_value=config.target_wrist_upward_velocity_norm,
    )
    wrist_acceleration_component = _feature_component(
        raw_value=wrist_acceleration_norm,
        target_value=config.target_wrist_acceleration_norm,
    )
    wrist_travel_component = _feature_component(
        raw_value=wrist_travel_norm,
        target_value=config.target_wrist_travel_norm,
    )
    relative_velocity_component = _feature_component(
        raw_value=relative_velocity_norm,
        target_value=config.target_relative_velocity_norm,
    )
    torso_extension_velocity_component = _feature_component(
        raw_value=torso_extension_velocity_norm,
        target_value=config.target_torso_extension_velocity_norm,
    )
    horizontal_velocity_component = _feature_component(
        raw_value=horizontal_extension_velocity_norm,
        target_value=config.target_horizontal_velocity_norm,
    )
    elbow_angular_component = _feature_component(
        raw_value=elbow_angular_velocity_deg_per_sec,
        target_value=config.target_elbow_angular_velocity_deg_per_sec,
    )

    positive_components = {
        "clearance": round(config.geometry_clearance_weight * clearance_component, 6),
        "extension_distance": round(config.geometry_extension_distance_weight * extension_distance_component, 6),
        "elbow_extension": round(config.geometry_elbow_extension_weight * elbow_extension_component, 6),
        "torso_extension": round(config.geometry_torso_extension_weight * torso_extension_component, 6),
        "horizontal_extension": round(
            config.geometry_horizontal_extension_weight * horizontal_extension_component,
            6,
        ),
        "wrist_velocity": round(config.motion_wrist_velocity_weight * wrist_velocity_component, 6),
        "wrist_acceleration": round(config.motion_wrist_acceleration_weight * wrist_acceleration_component, 6),
        "wrist_travel": round(config.motion_wrist_travel_weight * wrist_travel_component, 6),
        "relative_velocity": round(config.motion_relative_velocity_weight * relative_velocity_component, 6),
        "torso_extension_velocity": round(
            config.motion_torso_extension_velocity_weight * torso_extension_velocity_component,
            6,
        ),
        "horizontal_velocity": round(
            config.motion_horizontal_velocity_weight * horizontal_velocity_component,
            6,
        ),
        "elbow_angular_velocity": round(config.motion_elbow_angular_weight * elbow_angular_component, 6),
    }
    positive_score = sum(positive_components.values())

    quality_penalty = config.low_quality_penalty_weight * _feature_component(
        raw_value=max(0.55 - quality_score, 0.0),
        target_value=0.55,
    )
    torso_vertical_velocity_norm = _maybe_float(torso_state.get("vertical_velocity_norm")) or 0.0
    torso_vertical_acceleration_norm = _maybe_float(torso_state.get("vertical_acceleration_norm")) or 0.0
    torso_jump_penalty = config.torso_jump_penalty_weight * _feature_component(
        raw_value=max(torso_vertical_velocity_norm - config.torso_jump_velocity_norm_threshold, 0.0),
        target_value=max(config.torso_jump_velocity_norm_threshold, 0.01),
    )
    torso_acceleration_penalty = config.torso_acceleration_penalty_weight * _feature_component(
        raw_value=max(
            torso_vertical_acceleration_norm - config.torso_jump_acceleration_norm_threshold,
            0.0,
        ),
        target_value=max(config.torso_jump_acceleration_norm_threshold, 0.01),
    )
    launch_distance_penalty = config.launch_distance_penalty_weight * _feature_component(
        raw_value=max(recent_guard_distance_norm - config.max_guard_distance_norm, 0.0),
        target_value=max(config.max_guard_distance_norm * 0.22, 0.05),
    )
    static_raise_penalty = config.static_raise_penalty_weight * _clip(
        max(clearance_component, extension_distance_component)
        - max(
            torso_extension_component,
            torso_extension_velocity_component,
            horizontal_extension_component,
            horizontal_velocity_component,
            wrist_velocity_component,
            relative_velocity_component,
            wrist_travel_component,
        ),
        0.0,
        1.0,
    )
    guard_pose_penalty = 0.0
    if (
        torso_distance_norm is not None
        and torso_distance_norm <= config.max_guard_distance_norm
        and shoulder_outward_extension_norm <= config.max_guard_horizontal_extension_norm
        and elbow_angle_deg <= config.guard_elbow_angle_deg_threshold
    ):
        guard_pose_penalty = config.guard_pose_penalty_weight * _clip(
            (
                _feature_component(config.max_guard_distance_norm - torso_distance_norm, config.max_guard_distance_norm)
                + _feature_component(
                    config.max_guard_horizontal_extension_norm - shoulder_outward_extension_norm,
                    max(config.max_guard_horizontal_extension_norm, 0.01),
                )
                + _feature_component(
                    config.guard_elbow_angle_deg_threshold - elbow_angle_deg,
                    max(config.guard_elbow_angle_deg_threshold - 75.0, 1.0),
                )
            )
            / 3.0,
            0.0,
            1.0,
        )
    penalty_components = {
        "low_quality": round(quality_penalty, 6),
        "torso_jump": round(torso_jump_penalty, 6),
        "torso_acceleration": round(torso_acceleration_penalty, 6),
        "launch_distance": round(launch_distance_penalty, 6),
        "static_raise": round(static_raise_penalty, 6),
        "guard_pose": round(guard_pose_penalty, 6),
        "bilateral_symmetry": 0.0,
    }

    pre_bilateral_score = max(0.0, positive_score - sum(penalty_components.values()))
    drive_component = max(
        relative_velocity_component,
        wrist_velocity_component,
        wrist_travel_component,
        torso_extension_velocity_component,
        horizontal_velocity_component,
    )
    shape_component = max(
        clearance_component,
        extension_distance_component,
        elbow_extension_component,
        torso_extension_component,
        horizontal_extension_component,
    )
    launch_ready = recent_guard_distance_norm <= config.max_event_launch_distance_norm
    extension_ready = bool(
        extension_from_guard_norm >= (config.min_event_extension_gain_norm * 0.75)
        or shoulder_outward_extension_norm >= (config.target_horizontal_extension_norm * 0.68)
        or torso_extension_velocity_norm >= (config.target_torso_extension_velocity_norm * 0.55)
        or horizontal_extension_velocity_norm >= (config.target_horizontal_velocity_norm * 0.55)
    )
    candidate = bool(
        pre_bilateral_score >= config.candidate_enter_score
        and launch_ready
        and extension_ready
        and (shape_component >= 0.10 or drive_component >= 0.24)
    )
    trigger_ready = bool(
        pre_bilateral_score >= config.trigger_score
        and launch_ready
        and extension_from_guard_norm >= config.min_event_extension_gain_norm
        and max(
            clearance_component,
            torso_extension_component,
            relative_velocity_component,
            wrist_velocity_component,
        )
        >= 0.32
    )

    return {
        "valid": True,
        "quality_score": round(quality_score, 6),
        "smoothed_shoulder_px": _serialize_point(shoulder_point),
        "smoothed_elbow_px": _serialize_point(elbow_point),
        "smoothed_wrist_px": _serialize_point(wrist_point),
        "smoothed_hip_px": _serialize_point(hip_point),
        "shoulder_width_px": round(shoulder_width_px, 6),
        "torso_center_px": _serialize_point(torso_center_px),
        "clearance_norm": round(clearance_norm, 6),
        "wrist_shoulder_delta_px": round(clearance_px, 6),
        "extension_distance_norm": round(extension_distance_norm, 6),
        "elbow_angle_deg": round(elbow_angle_deg, 6),
        "wrist_vertical_velocity_norm": round(upward_velocity_norm, 6),
        "wrist_vertical_acceleration_norm": round(wrist_acceleration_norm, 6),
        "wrist_travel_norm": round(wrist_travel_norm, 6),
        "relative_wrist_y_norm": _round_or_none(relative_wrist_y_norm),
        "relative_wrist_vertical_velocity_norm": round(relative_velocity_norm, 6),
        "torso_distance_norm": _round_or_none(torso_distance_norm),
        "recent_guard_distance_norm": round(recent_guard_distance_norm, 6),
        "extension_from_guard_norm": round(extension_from_guard_norm, 6),
        "torso_extension_velocity_norm": round(torso_extension_velocity_norm, 6),
        "horizontal_extension_norm": round(shoulder_outward_extension_norm, 6),
        "horizontal_extension_velocity_norm": round(horizontal_extension_velocity_norm, 6),
        "elbow_angular_velocity_deg_per_sec": round(elbow_angular_velocity_deg_per_sec, 6),
        "score_components": {
            **positive_components,
            **penalty_components,
        },
        "positive_score": round(positive_score, 6),
        "total_penalty": round(sum(penalty_components.values()), 6),
        "pre_bilateral_score": round(pre_bilateral_score, 6),
        "score": round(pre_bilateral_score, 6),
        "launch_ready": launch_ready,
        "extension_ready": extension_ready,
        "candidate": candidate,
        "trigger_ready": trigger_ready,
    }


def _empty_arm_state() -> dict[str, object]:
    return {
        "valid": False,
        "quality_score": None,
        "smoothed_shoulder_px": None,
        "smoothed_elbow_px": None,
        "smoothed_wrist_px": None,
        "smoothed_hip_px": None,
        "shoulder_width_px": None,
        "torso_center_px": None,
        "clearance_norm": None,
        "wrist_shoulder_delta_px": None,
        "extension_distance_norm": None,
        "elbow_angle_deg": None,
        "wrist_vertical_velocity_norm": 0.0,
        "wrist_vertical_acceleration_norm": 0.0,
        "wrist_travel_norm": 0.0,
        "relative_wrist_y_norm": None,
        "relative_wrist_vertical_velocity_norm": 0.0,
        "torso_distance_norm": None,
        "recent_guard_distance_norm": None,
        "extension_from_guard_norm": 0.0,
        "torso_extension_velocity_norm": 0.0,
        "horizontal_extension_norm": 0.0,
        "horizontal_extension_velocity_norm": 0.0,
        "elbow_angular_velocity_deg_per_sec": 0.0,
        "score_components": {
            "clearance": 0.0,
            "extension_distance": 0.0,
            "elbow_extension": 0.0,
            "torso_extension": 0.0,
            "horizontal_extension": 0.0,
            "wrist_velocity": 0.0,
            "wrist_acceleration": 0.0,
            "wrist_travel": 0.0,
            "relative_velocity": 0.0,
            "torso_extension_velocity": 0.0,
            "horizontal_velocity": 0.0,
            "elbow_angular_velocity": 0.0,
            "low_quality": 0.0,
            "torso_jump": 0.0,
            "torso_acceleration": 0.0,
            "launch_distance": 0.0,
            "static_raise": 0.0,
            "guard_pose": 0.0,
            "bilateral_symmetry": 0.0,
        },
        "positive_score": 0.0,
        "total_penalty": 0.0,
        "pre_bilateral_score": 0.0,
        "score": 0.0,
        "launch_ready": False,
        "extension_ready": False,
        "candidate": False,
        "trigger_ready": False,
    }


def _compute_bilateral_penalty(
    left_arm_state: dict[str, object],
    right_arm_state: dict[str, object],
    torso_state: dict[str, object],
    config: PunchLogicConfig,
) -> float:
    if not left_arm_state["valid"] or not right_arm_state["valid"]:
        return 0.0

    left_score = _maybe_float(left_arm_state.get("score")) or 0.0
    right_score = _maybe_float(right_arm_state.get("score")) or 0.0
    left_relative_velocity = _maybe_float(left_arm_state.get("relative_wrist_vertical_velocity_norm")) or 0.0
    right_relative_velocity = _maybe_float(right_arm_state.get("relative_wrist_vertical_velocity_norm")) or 0.0
    left_upward_velocity = _maybe_float(left_arm_state.get("wrist_vertical_velocity_norm")) or 0.0
    right_upward_velocity = _maybe_float(right_arm_state.get("wrist_vertical_velocity_norm")) or 0.0
    left_torso_extension_velocity = _maybe_float(left_arm_state.get("torso_extension_velocity_norm")) or 0.0
    right_torso_extension_velocity = _maybe_float(right_arm_state.get("torso_extension_velocity_norm")) or 0.0
    left_extension_from_guard = _maybe_float(left_arm_state.get("extension_from_guard_norm")) or 0.0
    right_extension_from_guard = _maybe_float(right_arm_state.get("extension_from_guard_norm")) or 0.0
    left_horizontal_extension = _maybe_float(left_arm_state.get("horizontal_extension_norm")) or 0.0
    right_horizontal_extension = _maybe_float(right_arm_state.get("horizontal_extension_norm")) or 0.0
    left_horizontal_velocity = _maybe_float(left_arm_state.get("horizontal_extension_velocity_norm")) or 0.0
    right_horizontal_velocity = _maybe_float(right_arm_state.get("horizontal_extension_velocity_norm")) or 0.0
    left_clearance = max(_maybe_float(left_arm_state.get("clearance_norm")) or 0.0, 0.0)
    right_clearance = max(_maybe_float(right_arm_state.get("clearance_norm")) or 0.0, 0.0)
    torso_vertical_velocity = _maybe_float(torso_state.get("vertical_velocity_norm")) or 0.0

    if left_score < config.candidate_exit_score or right_score < config.candidate_exit_score:
        return 0.0
    left_drive = max(
        left_relative_velocity,
        left_upward_velocity,
        left_torso_extension_velocity,
        left_horizontal_velocity,
    )
    right_drive = max(
        right_relative_velocity,
        right_upward_velocity,
        right_torso_extension_velocity,
        right_horizontal_velocity,
    )
    if left_drive <= 0.16 or right_drive <= 0.16:
        return 0.0

    drive_similarity = 1.0 - _clip(
        abs(left_drive - right_drive) / max(max(left_drive, right_drive), 1e-6)
        / max(config.bilateral_similarity_tolerance, 0.01),
        0.0,
        1.0,
    )
    extension_similarity = 1.0 - _clip(
        abs(
            max(left_extension_from_guard, left_horizontal_extension)
            - max(right_extension_from_guard, right_horizontal_extension)
        )
        / max(
            max(
                left_extension_from_guard,
                right_extension_from_guard,
                left_horizontal_extension,
                right_horizontal_extension,
                0.05,
            ),
            1e-6,
        )
        / max(config.bilateral_similarity_tolerance, 0.01),
        0.0,
        1.0,
    )
    similarity = (0.55 * drive_similarity) + (0.45 * extension_similarity)
    if similarity <= 0.25:
        return 0.0

    arm_raise_factor = _clip(
        ((left_clearance + right_clearance) * 0.5) + max(left_drive, right_drive),
        0.0,
        1.25,
    )
    torso_factor = _clip(
        0.35 + (torso_vertical_velocity / max(config.torso_jump_velocity_norm_threshold, 0.01)),
        0.35,
        1.25,
    )
    penalty = config.bilateral_symmetry_penalty_weight * similarity * arm_raise_factor * torso_factor
    return round(max(0.0, penalty), 6)


def _apply_bilateral_penalty(
    arm_state: dict[str, object],
    bilateral_penalty: float,
    config: PunchLogicConfig,
) -> dict[str, object]:
    if not arm_state["valid"] or bilateral_penalty <= 0:
        return arm_state

    updated_components = dict(arm_state["score_components"])
    updated_components["bilateral_symmetry"] = round(bilateral_penalty, 6)
    updated_total_penalty = float(arm_state["total_penalty"]) + bilateral_penalty
    updated_score = max(0.0, float(arm_state["pre_bilateral_score"]) - bilateral_penalty)
    shape_component = max(
        float(updated_components["clearance"]),
        float(updated_components["extension_distance"]),
        float(updated_components["elbow_extension"]),
        float(updated_components["torso_extension"]),
        float(updated_components["horizontal_extension"]),
    )
    drive_component = max(
        float(updated_components["relative_velocity"]),
        float(updated_components["wrist_velocity"]),
        float(updated_components["wrist_travel"]),
        float(updated_components["torso_extension_velocity"]),
        float(updated_components["horizontal_velocity"]),
    )

    return {
        **arm_state,
        "score_components": updated_components,
        "total_penalty": round(updated_total_penalty, 6),
        "score": round(updated_score, 6),
        "candidate": bool(
            updated_score >= config.candidate_enter_score
            and bool(arm_state["launch_ready"])
            and bool(arm_state["extension_ready"])
            and (shape_component >= 0.10 or drive_component >= 0.24)
        ),
        "trigger_ready": bool(
            updated_score >= config.trigger_score
            and bool(arm_state["launch_ready"])
            and (_maybe_float(arm_state.get("extension_from_guard_norm")) or 0.0) >= config.min_event_extension_gain_norm
            and max(
                float(updated_components["clearance"]),
                float(updated_components["torso_extension"]),
                float(updated_components["horizontal_extension"]),
                float(updated_components["relative_velocity"]),
                float(updated_components["wrist_velocity"]),
                float(updated_components["horizontal_velocity"]),
            ) >= 0.32
        ),
    }


def _compute_torso_state(
    torso_center_px: Point | None,
    shoulder_width_px: float | None,
    frame_time_seconds: float,
    history: deque[dict[str, object]],
    config: PunchLogicConfig,
) -> dict[str, object]:
    if torso_center_px is None or shoulder_width_px is None or shoulder_width_px < config.min_shoulder_width_px:
        return {
            "valid": False,
            "torso_center_px": None,
            "vertical_velocity_norm": 0.0,
            "vertical_acceleration_norm": 0.0,
        }

    vertical_velocity_norm = 0.0
    vertical_acceleration_norm = 0.0
    previous_entry = history[-1] if history else None
    if previous_entry is not None:
        previous_time_seconds = _maybe_float(previous_entry.get("time_seconds"))
        previous_center = previous_entry.get("torso_center_px")
        delta_time = _safe_delta_time(frame_time_seconds, previous_time_seconds)
        if delta_time is not None and isinstance(previous_center, tuple):
            vertical_velocity_norm = max(
                0.0,
                (previous_center[1] - torso_center_px[1]) / shoulder_width_px / delta_time,
            )
            previous_velocity = _maybe_float(previous_entry.get("vertical_velocity_norm"))
            if previous_velocity is not None:
                vertical_acceleration_norm = max(
                    0.0,
                    (vertical_velocity_norm - previous_velocity) / delta_time,
                )

    return {
        "valid": True,
        "torso_center_px": _serialize_point(torso_center_px),
        "vertical_velocity_norm": round(vertical_velocity_norm, 6),
        "vertical_acceleration_norm": round(vertical_acceleration_norm, 6),
    }


def _update_arm_history(
    history: deque[dict[str, object]],
    frame_time_seconds: float,
    arm_state: dict[str, object],
) -> None:
    if not arm_state["valid"]:
        return
    wrist_point = _deserialize_point(arm_state.get("smoothed_wrist_px"))
    if wrist_point is None:
        return
    history.append(
        {
            "time_seconds": frame_time_seconds,
            "wrist_point": wrist_point,
            "relative_wrist_y_norm": arm_state.get("relative_wrist_y_norm"),
            "wrist_vertical_velocity_norm": arm_state.get("wrist_vertical_velocity_norm"),
            "torso_distance_norm": arm_state.get("torso_distance_norm"),
            "horizontal_extension_norm": arm_state.get("horizontal_extension_norm"),
            "elbow_angle_deg": arm_state.get("elbow_angle_deg"),
        }
    )


def _update_torso_history(
    history: deque[dict[str, object]],
    frame_time_seconds: float,
    torso_center_px: Point | None,
    torso_state: dict[str, object],
) -> None:
    if torso_center_px is None:
        return
    history.append(
        {
            "time_seconds": frame_time_seconds,
            "torso_center_px": torso_center_px,
            "vertical_velocity_norm": torso_state.get("vertical_velocity_norm"),
        }
    )


def _collect_arm_events(
    frame_states: list[dict[str, object]],
    side: str,
    fps: float,
    config: PunchLogicConfig,
) -> list[dict[str, object]]:
    segments = _build_arm_segments(frame_states=frame_states, side=side, config=config)
    events: list[dict[str, object]] = []

    for segment in segments:
        peak_indexes = _extract_arm_peak_indexes(segment=segment, side=side, config=config)
        if not peak_indexes:
            continue

        event_windows = _split_segment_by_peaks(segment=segment, side=side, peak_indexes=peak_indexes)
        for peak_index, event_window in zip(peak_indexes, event_windows, strict=True):
            qualifying_frames = sum(
                1
                for frame in event_window
                if _arm_score(frame, side) >= config.candidate_enter_score
            )
            if qualifying_frames < config.min_persistence_frames:
                continue

            cycle_metrics = _compute_event_cycle_metrics(
                event_window=event_window,
                side=side,
                representative_frame=segment[peak_index],
            )
            if not _passes_event_cycle_filters(cycle_metrics=cycle_metrics, config=config):
                continue

            event = _build_arm_event_from_window(
                side=side,
                event_window=event_window,
                representative_frame=segment[peak_index],
                fps=fps,
                cycle_metrics=cycle_metrics,
                config=config,
            )
            if float(event["confidence"]) < config.minimum_event_confidence:
                if not _passes_borderline_event_recovery(
                    confidence=float(event["confidence"]),
                    peak_score=float(event["peak_score"]),
                    arm_state=segment[peak_index]["arms"][side],
                    cycle_metrics=cycle_metrics,
                    config=config,
                ):
                    continue
                event["selection_reason"] = "per_arm_peak_cycle_borderline_recovery"
            events.append(event)

    return events


def _build_arm_segments(
    frame_states: list[dict[str, object]],
    side: str,
    config: PunchLogicConfig,
) -> list[list[dict[str, object]]]:
    segments: list[list[dict[str, object]]] = []
    current_segment: list[dict[str, object]] = []
    previous_time_seconds: float | None = None

    for frame_state in frame_states:
        arm_state = frame_state["arms"][side]
        score = float(arm_state["score"])
        qualifies = bool(arm_state["valid"] and score >= config.candidate_exit_score)
        if not qualifies:
            if current_segment:
                segments.append(current_segment)
                current_segment = []
            previous_time_seconds = None
            continue

        time_seconds = float(frame_state["time_seconds"])
        if current_segment and previous_time_seconds is not None:
            if (time_seconds - previous_time_seconds) > config.candidate_segment_gap_seconds:
                segments.append(current_segment)
                current_segment = [frame_state]
            else:
                current_segment.append(frame_state)
        else:
            current_segment = [frame_state]
        previous_time_seconds = time_seconds

    if current_segment:
        segments.append(current_segment)

    filtered_segments: list[list[dict[str, object]]] = []
    for segment in segments:
        candidate_frames = sum(1 for frame in segment if _arm_score(frame, side) >= config.candidate_enter_score)
        if candidate_frames >= config.min_persistence_frames:
            filtered_segments.append(segment)

    return filtered_segments


def _extract_arm_peak_indexes(
    segment: list[dict[str, object]],
    side: str,
    config: PunchLogicConfig,
) -> list[int]:
    if not segment:
        return []

    segment_duration_seconds = float(segment[-1]["time_seconds"]) - float(segment[0]["time_seconds"])
    spacing_seconds = (
        config.dense_peak_spacing_seconds
        if segment_duration_seconds >= config.dense_segment_duration_seconds
        else config.default_peak_spacing_seconds
    )

    candidate_indexes: list[int] = []
    for index, frame in enumerate(segment):
        score = _arm_score(frame, side)
        if score < config.minimum_peak_score:
            continue

        left_score = _arm_score(segment[index - 1], side) if index > 0 else float("-inf")
        right_score = _arm_score(segment[index + 1], side) if index + 1 < len(segment) else float("-inf")
        if not (score >= left_score and score >= right_score and (score > left_score or score > right_score)):
            continue

        if _count_scores_above(
            segment=segment,
            side=side,
            peak_index=index,
            threshold=config.candidate_enter_score,
        ) < config.min_persistence_frames:
            continue

        prominence = _segment_peak_prominence(
            segment=segment,
            side=side,
            peak_index=index,
            window_seconds=config.peak_prominence_window_seconds,
        )
        if prominence >= config.minimum_peak_prominence:
            candidate_indexes.append(index)

    selected_indexes: list[int] = []
    for candidate_index in candidate_indexes:
        candidate_time = float(segment[candidate_index]["time_seconds"])
        candidate_score = _arm_score(segment[candidate_index], side)
        if not selected_indexes:
            selected_indexes.append(candidate_index)
            continue

        previous_index = selected_indexes[-1]
        previous_time = float(segment[previous_index]["time_seconds"])
        previous_score = _arm_score(segment[previous_index], side)
        valley_drop = _valley_drop_between(
            segment=segment,
            side=side,
            left_index=previous_index,
            right_index=candidate_index,
        )
        if candidate_time - previous_time >= spacing_seconds:
            selected_indexes.append(candidate_index)
            continue

        if valley_drop >= config.minimum_valley_drop and candidate_time - previous_time >= (spacing_seconds * 0.65):
            selected_indexes.append(candidate_index)
            continue

        if candidate_score > previous_score:
            selected_indexes[-1] = candidate_index

    return selected_indexes


def _split_segment_by_peaks(
    segment: list[dict[str, object]],
    side: str,
    peak_indexes: list[int],
) -> list[list[dict[str, object]]]:
    if not peak_indexes:
        return [segment]
    if len(peak_indexes) == 1:
        return [segment]

    valleys: list[int] = []
    for left_peak_index, right_peak_index in zip(peak_indexes, peak_indexes[1:]):
        valley_index = min(
            range(left_peak_index, right_peak_index + 1),
            key=lambda index: _arm_score(segment[index], side),
        )
        valleys.append(valley_index)

    event_windows: list[list[dict[str, object]]] = []
    start_index = 0
    for valley_index in valleys:
        event_windows.append(segment[start_index: valley_index + 1])
        start_index = valley_index + 1
    event_windows.append(segment[start_index:])
    return event_windows


def _compute_event_cycle_metrics(
    event_window: list[dict[str, object]],
    side: str,
    representative_frame: dict[str, object],
) -> dict[str, float]:
    local_peak_index = max(range(len(event_window)), key=lambda index: _arm_score(event_window[index], side))
    peak_frame = event_window[local_peak_index]
    peak_arm_state = peak_frame["arms"][side]
    opposite_side = "right" if side == "left" else "left"
    opposite_arm_state = peak_frame["arms"][opposite_side]
    peak_clearance_norm = max(_maybe_float(peak_arm_state.get("clearance_norm")) or 0.0, 0.0)

    pre_distances = [
        _maybe_float(frame["arms"][side].get("torso_distance_norm"))
        for frame in event_window[: local_peak_index + 1]
    ]
    pre_distances = [distance for distance in pre_distances if distance is not None]
    tail_distances = [
        _maybe_float(frame["arms"][side].get("torso_distance_norm"))
        for frame in event_window[local_peak_index:]
    ]
    tail_distances = [distance for distance in tail_distances if distance is not None]

    peak_torso_distance_norm = _maybe_float(peak_arm_state.get("torso_distance_norm")) or 0.0
    peak_horizontal_extension_norm = _maybe_float(peak_arm_state.get("horizontal_extension_norm")) or 0.0
    launch_distance_norm = min(pre_distances) if pre_distances else peak_torso_distance_norm
    extension_gain_norm = max(0.0, peak_torso_distance_norm - launch_distance_norm)
    retraction_drop_norm = max(
        0.0,
        peak_torso_distance_norm - (min(tail_distances) if tail_distances else peak_torso_distance_norm),
    )
    peak_score = float(peak_arm_state["score"])
    opposite_peak_score = float(opposite_arm_state["score"])
    peak_score_margin = peak_score - opposite_peak_score
    peak_drive_component = max(
        float(peak_arm_state["score_components"]["wrist_velocity"]),
        float(peak_arm_state["score_components"]["relative_velocity"]),
        float(peak_arm_state["score_components"]["wrist_travel"]),
        float(peak_arm_state["score_components"]["torso_extension_velocity"]),
        float(peak_arm_state["score_components"]["horizontal_velocity"]),
    )
    peak_horizontal_drive_component = max(
        float(peak_arm_state["score_components"]["horizontal_extension"]),
        float(peak_arm_state["score_components"]["horizontal_velocity"]),
    )

    return {
        "launch_distance_norm": round(launch_distance_norm, 6),
        "peak_torso_distance_norm": round(peak_torso_distance_norm, 6),
        "peak_horizontal_extension_norm": round(peak_horizontal_extension_norm, 6),
        "peak_clearance_norm": round(peak_clearance_norm, 6),
        "extension_gain_norm": round(extension_gain_norm, 6),
        "retraction_drop_norm": round(retraction_drop_norm, 6),
        "peak_score_margin": round(peak_score_margin, 6),
        "peak_bilateral_penalty": round(float(peak_frame["bilateral_penalty"]), 6),
        "peak_drive_component": round(peak_drive_component, 6),
        "peak_horizontal_drive_component": round(peak_horizontal_drive_component, 6),
        "event_duration_seconds": round(
            float(event_window[-1]["time_seconds"]) - float(event_window[0]["time_seconds"]),
            6,
        ),
        "peak_launch_ready": 1.0 if bool(representative_frame["arms"][side]["launch_ready"]) else 0.0,
        "peak_trigger_ready": 1.0 if bool(representative_frame["arms"][side]["trigger_ready"]) else 0.0,
    }


def _passes_event_cycle_filters(
    cycle_metrics: dict[str, float],
    config: PunchLogicConfig,
) -> bool:
    if cycle_metrics["launch_distance_norm"] > config.max_event_launch_distance_norm:
        return False
    if cycle_metrics["peak_clearance_norm"] < config.min_peak_clearance_norm:
        return False
    if (
        cycle_metrics["extension_gain_norm"] < config.min_event_extension_gain_norm
        and cycle_metrics["peak_horizontal_extension_norm"] < (config.target_horizontal_extension_norm * 0.82)
        and cycle_metrics["peak_horizontal_drive_component"] < 0.60
    ):
        return False
    if cycle_metrics["peak_trigger_ready"] < 1.0 and cycle_metrics["peak_drive_component"] < 0.55:
        return False
    if cycle_metrics["retraction_drop_norm"] < config.min_event_retraction_drop_norm:
        if (
            cycle_metrics["event_duration_seconds"] > 0.45
            or (
                cycle_metrics["peak_drive_component"] < 0.85
                and cycle_metrics["peak_horizontal_drive_component"] < 0.72
            )
        ):
            return False
    if (
        cycle_metrics["peak_score_margin"] < config.min_opposite_arm_score_margin
        and cycle_metrics["peak_bilateral_penalty"] > 0.18
        and cycle_metrics["peak_horizontal_drive_component"] < 0.85
    ):
        return False
    return True


def _passes_recovery_cycle_filters(
    cycle_metrics: dict[str, float],
    channel_key: str,
    config: PunchLogicConfig,
) -> bool:
    min_recovery_clearance = max(config.min_peak_clearance_norm, config.target_clearance_norm * 0.90)
    max_launch_distance = config.max_event_launch_distance_norm * (1.95 if channel_key == "right" else 2.10)
    min_extension_gain = config.min_event_extension_gain_norm * (0.60 if channel_key == "right" else 0.72)
    min_retraction_drop = config.min_event_retraction_drop_norm * (0.45 if channel_key == "right" else 0.55)
    min_drive_component = 0.95 if channel_key == "right" else 1.00

    if cycle_metrics["peak_clearance_norm"] < min_recovery_clearance:
        return False
    if cycle_metrics["launch_distance_norm"] > max_launch_distance:
        return False
    if (
        cycle_metrics["extension_gain_norm"] < min_extension_gain
        and cycle_metrics["peak_horizontal_extension_norm"] < (config.target_horizontal_extension_norm * 0.55)
        and cycle_metrics["peak_drive_component"] < min_drive_component
    ):
        return False
    if cycle_metrics["retraction_drop_norm"] < min_retraction_drop:
        if cycle_metrics["event_duration_seconds"] > 0.50 or cycle_metrics["peak_drive_component"] < 1.08:
            return False
    if channel_key != "both":
        if (
            cycle_metrics["peak_score_margin"] < -0.18
            and cycle_metrics["peak_bilateral_penalty"] > 0.16
        ):
            return False
    return True


def _build_arm_event_from_window(
    side: str,
    event_window: list[dict[str, object]],
    representative_frame: dict[str, object],
    fps: float,
    cycle_metrics: dict[str, float],
    config: PunchLogicConfig,
) -> dict[str, object]:
    arm_state = representative_frame["arms"][side]
    start_frame = int(event_window[0]["frame_index"])
    end_frame = int(event_window[-1]["frame_index"])
    trigger_frame = int(representative_frame["frame_index"])
    trigger_time_seconds = float(representative_frame["time_seconds"])

    valid_frame_count = sum(1 for frame in event_window if frame["arms"][side]["valid"])
    total_frame_count = len(event_window)
    valid_frame_fraction = valid_frame_count / total_frame_count if total_frame_count else 0.0
    peak_score = float(arm_state["score"])
    confidence = _event_confidence(
        peak_score=peak_score,
        valid_frame_fraction=valid_frame_fraction,
        arm_state=arm_state,
        cycle_metrics=cycle_metrics,
        config=config,
    )

    return {
        "side": side,
        "event_source_arm": side,
        "detection_pass": "pass1",
        "recovery_reason": None,
        "start_frame": start_frame,
        "start_time_seconds": round(float(event_window[0]["time_seconds"]), 6),
        "start_timestamp": str(event_window[0]["timestamp"]),
        "trigger_frame": trigger_frame,
        "trigger_time_seconds": round(trigger_time_seconds, 6),
        "trigger_timestamp": str(representative_frame["timestamp"]),
        "peak_frame": trigger_frame,
        "peak_time_seconds": round(trigger_time_seconds, 6),
        "peak_timestamp": str(representative_frame["timestamp"]),
        "end_frame": end_frame,
        "end_time_seconds": round(float(event_window[-1]["time_seconds"]), 6),
        "end_timestamp": str(event_window[-1]["timestamp"]),
        "duration_seconds": round(float(event_window[-1]["time_seconds"]) - float(event_window[0]["time_seconds"]), 6),
        "end_reason": "segment_end",
        "peak_wrist_shoulder_delta_px": round(_maybe_float(arm_state.get("wrist_shoulder_delta_px")) or 0.0, 6),
        "trigger_elbow_angle_deg": round(_maybe_float(arm_state.get("elbow_angle_deg")) or 0.0, 6),
        "peak_elbow_angle_deg": round(_maybe_float(arm_state.get("elbow_angle_deg")) or 0.0, 6),
        "peak_score": round(peak_score, 6),
        "score_components": dict(arm_state["score_components"]),
        "launch_distance_norm": cycle_metrics["launch_distance_norm"],
        "peak_torso_distance_norm": cycle_metrics["peak_torso_distance_norm"],
        "peak_horizontal_extension_norm": cycle_metrics["peak_horizontal_extension_norm"],
        "peak_clearance_norm": cycle_metrics["peak_clearance_norm"],
        "extension_gain_norm": cycle_metrics["extension_gain_norm"],
        "retraction_drop_norm": cycle_metrics["retraction_drop_norm"],
        "peak_score_margin": cycle_metrics["peak_score_margin"],
        "valid_frame_count": valid_frame_count,
        "total_frame_count": total_frame_count,
        "valid_frame_fraction": round(valid_frame_fraction, 6),
        "cooldown_ends_frame": trigger_frame + max(1, int(math.ceil(config.default_peak_spacing_seconds * fps))),
        "cooldown_ends_time_seconds": round(trigger_time_seconds + config.default_peak_spacing_seconds, 6),
        "cooldown_ends_timestamp": format_timestamp(trigger_time_seconds + config.default_peak_spacing_seconds),
        "confidence": round(confidence, 6),
        "segment_frame_count": len(event_window),
        "segment_frame_numbers": [int(frame["frame_index"]) for frame in event_window],
        "segment_times": [round(float(frame["time_seconds"]), 6) for frame in event_window],
        "selection_reason": "per_arm_peak_cycle",
        "candidate_sides": [side],
    }


def _event_confidence(
    peak_score: float,
    valid_frame_fraction: float,
    arm_state: dict[str, object],
    cycle_metrics: dict[str, float],
    config: PunchLogicConfig,
) -> float:
    score_term = _clip(
        (peak_score - config.candidate_enter_score)
        / max(config.trigger_score + 1.2 - config.candidate_enter_score, 0.01),
        0.0,
        1.0,
    )
    motion_term = _clip(
        max(
            float(arm_state["score_components"]["wrist_velocity"]),
            float(arm_state["score_components"]["relative_velocity"]),
            float(arm_state["score_components"]["wrist_travel"]),
        ) / max(config.motion_relative_velocity_weight, 0.01),
        0.0,
        1.0,
    )
    geometry_term = _clip(
        max(
            float(arm_state["score_components"]["clearance"]),
            float(arm_state["score_components"]["extension_distance"])
            + float(arm_state["score_components"]["elbow_extension"]),
            float(arm_state["score_components"]["torso_extension"]),
            float(arm_state["score_components"]["horizontal_extension"]),
        )
        / max(
            config.geometry_clearance_weight
            + config.geometry_extension_distance_weight
            + config.geometry_torso_extension_weight
            + config.geometry_horizontal_extension_weight,
            0.01,
        ),
        0.0,
        1.0,
    )
    cycle_term = _clip(
        (
            _feature_component(cycle_metrics["extension_gain_norm"], config.min_event_extension_gain_norm * 1.4)
            + _feature_component(cycle_metrics["retraction_drop_norm"], config.min_event_retraction_drop_norm * 1.5)
            + _feature_component(
                cycle_metrics["peak_horizontal_extension_norm"],
                config.target_horizontal_extension_norm,
            )
        )
        / 3.0,
        0.0,
        1.0,
    )
    return _clip(
        (0.38 * score_term)
        + (0.24 * motion_term)
        + (0.14 * geometry_term)
        + (0.14 * cycle_term)
        + (0.10 * valid_frame_fraction),
        0.0,
        1.0,
    )


def _passes_borderline_event_recovery(
    *,
    confidence: float,
    peak_score: float,
    arm_state: dict[str, object],
    cycle_metrics: dict[str, float],
    config: PunchLogicConfig,
) -> bool:
    """
    Recover near-threshold punches that have strong kinematic evidence.
    """
    if confidence < (config.minimum_event_confidence * 0.80):
        return False
    if peak_score < max(config.minimum_peak_score, config.trigger_score * 0.95):
        return False
    if cycle_metrics["peak_clearance_norm"] < config.min_peak_clearance_norm:
        return False

    strong_drive = bool(
        bool(arm_state.get("trigger_ready"))
        or cycle_metrics["peak_drive_component"] >= 0.90
    )
    if not strong_drive:
        return False

    if (
        cycle_metrics["extension_gain_norm"] < (config.min_event_extension_gain_norm * 0.80)
        and cycle_metrics["peak_horizontal_drive_component"] < 0.80
    ):
        return False

    if (
        cycle_metrics["retraction_drop_norm"] < (config.min_event_retraction_drop_norm * 0.60)
        and cycle_metrics["event_duration_seconds"] > 0.55
        and cycle_metrics["peak_drive_component"] < 1.00
    ):
        return False

    return True


def _relabel_single_arm_events_to_both(
    punches: list[dict[str, object]],
    frame_states: list[dict[str, object]],
    config: PunchLogicConfig,
) -> list[dict[str, object]]:
    relabeled: list[dict[str, object]] = []
    for punch in punches:
        updated_punch = dict(punch)
        if updated_punch["side"] in {"left", "right"}:
            opposite_side = "right" if updated_punch["side"] == "left" else "left"
            if _has_strong_opposite_support(
                punch=updated_punch,
                opposite_side=opposite_side,
                frame_states=frame_states,
                config=config,
            ):
                updated_punch["side"] = "both"
                updated_punch["event_source_arm"] = f"{updated_punch['event_source_arm']}+{opposite_side}"
                updated_punch["selection_reason"] = "relabelled_both_support"
                updated_punch["candidate_sides"] = ["left", "right"]
        relabeled.append(updated_punch)
    return relabeled


def _has_strong_opposite_support(
    punch: dict[str, object],
    opposite_side: str,
    frame_states: list[dict[str, object]],
    config: PunchLogicConfig,
) -> bool:
    center_time = float(punch["trigger_time_seconds"])
    start_time = center_time - config.relabel_window_seconds
    end_time = center_time + config.relabel_window_seconds
    nearby_frames = [
        frame_state
        for frame_state in frame_states
        if start_time <= float(frame_state["time_seconds"]) <= end_time
    ]
    if not nearby_frames:
        return False

    opposite_score_key = f"{opposite_side}_recovery_score"
    max_both_score = max(float(frame_state["both_recovery_score"]) for frame_state in nearby_frames)
    max_opposite_score = max(float(frame_state[opposite_score_key]) for frame_state in nearby_frames)
    max_clearance = max(
        max(_maybe_float(frame_state["arms"][opposite_side].get("clearance_norm")) or 0.0, 0.0)
        for frame_state in nearby_frames
    )
    return bool(
        max_both_score >= config.relabel_to_both_support_threshold
        and max_opposite_score >= (config.relabel_to_both_support_threshold * 0.78)
        and max_clearance >= config.min_peak_clearance_norm
    )


def _build_recovery_windows(
    frame_states: list[dict[str, object]],
    anchor_punches: list[dict[str, object]],
    fps: float,
    config: PunchLogicConfig,
) -> list[dict[str, object]]:
    if not frame_states:
        return []

    windows: list[tuple[float, float, str]] = []
    video_end_time = float(frame_states[-1]["time_seconds"])
    sorted_punches = sorted(anchor_punches, key=lambda punch: float(punch["trigger_time_seconds"]))
    if not sorted_punches:
        windows.append((0.0, video_end_time, "full_video"))
    else:
        first_start_time = max(0.0, float(sorted_punches[0]["start_time_seconds"]) - config.recovery_window_padding_seconds)
        if first_start_time >= config.recovery_window_gap_seconds:
            windows.append((0.0, first_start_time, "head_gap"))

        for previous_punch, next_punch in zip(sorted_punches, sorted_punches[1:]):
            gap_start = max(
                0.0,
                float(previous_punch["end_time_seconds"]) - config.recovery_window_padding_seconds,
            )
            gap_end = min(
                video_end_time,
                float(next_punch["start_time_seconds"]) + config.recovery_window_padding_seconds,
            )
            if (gap_end - gap_start) >= config.recovery_window_gap_seconds:
                windows.append((gap_start, gap_end, "anchor_gap"))

        tail_start = max(
            0.0,
            float(sorted_punches[-1]["end_time_seconds"]) - config.recovery_window_padding_seconds,
        )
        if (video_end_time - tail_start) >= config.recovery_window_gap_seconds:
            windows.append((tail_start, video_end_time, "tail_gap"))

        for punch in sorted_punches:
            if punch["side"] != "both":
                continue
            windows.append(
                (
                    max(
                        0.0,
                        float(punch["start_time_seconds"]) - config.recovery_both_anchor_padding_seconds,
                    ),
                    min(
                        video_end_time,
                        float(punch["end_time_seconds"]) + config.recovery_both_anchor_padding_seconds,
                    ),
                    "both_anchor_context",
                )
            )

    windows.extend(_build_dense_recovery_windows(frame_states=frame_states, config=config))
    merged_windows = _merge_time_windows(windows, config.recovery_segment_gap_seconds)
    return [
        {
            "start_time_seconds": round(start_time, 6),
            "end_time_seconds": round(end_time, 6),
            "duration_seconds": round(end_time - start_time, 6),
            "reasons": sorted(set(reasons)),
        }
        for start_time, end_time, reasons in merged_windows
        if (end_time - start_time) >= (max(1.0 / fps, 0.01))
    ]


def _build_dense_recovery_windows(
    frame_states: list[dict[str, object]],
    config: PunchLogicConfig,
) -> list[tuple[float, float, str]]:
    windows: list[tuple[float, float, str]] = []
    windows.extend(
        _build_score_activity_windows(
            frame_states=frame_states,
            score_key="both_recovery_score",
            threshold=config.both_recovery_enter_score,
            max_gap_seconds=config.recovery_segment_gap_seconds,
            reason="dense_both_activity",
        )
    )
    for side in ("left", "right"):
        opposite_side = "right" if side == "left" else "left"
        windows.extend(
            _build_opposite_suppression_windows(
                frame_states=frame_states,
                side=side,
                opposite_side=opposite_side,
                score_key=f"{opposite_side}_recovery_score",
                threshold=(
                    config.right_recovery_enter_score
                    if opposite_side == "right"
                    else config.left_recovery_enter_score
                ),
                max_gap_seconds=config.recovery_segment_gap_seconds,
            )
        )
    return windows


def _build_score_activity_windows(
    frame_states: list[dict[str, object]],
    score_key: str,
    threshold: float,
    max_gap_seconds: float,
    reason: str,
) -> list[tuple[float, float, str]]:
    windows: list[tuple[float, float, str]] = []
    current_window: list[dict[str, object]] = []
    previous_time_seconds: float | None = None
    for frame_state in frame_states:
        score = float(frame_state[score_key])
        time_seconds = float(frame_state["time_seconds"])
        qualifies = score >= threshold
        if not qualifies:
            if current_window:
                windows.append(
                    (
                        float(current_window[0]["time_seconds"]),
                        float(current_window[-1]["time_seconds"]),
                        reason,
                    )
                )
                current_window = []
            previous_time_seconds = None
            continue

        if current_window and previous_time_seconds is not None and (time_seconds - previous_time_seconds) > max_gap_seconds:
            windows.append(
                (
                    float(current_window[0]["time_seconds"]),
                    float(current_window[-1]["time_seconds"]),
                    reason,
                )
            )
            current_window = [frame_state]
        else:
            current_window.append(frame_state)
        previous_time_seconds = time_seconds

    if current_window:
        windows.append(
            (
                float(current_window[0]["time_seconds"]),
                float(current_window[-1]["time_seconds"]),
                reason,
            )
        )
    return windows


def _build_opposite_suppression_windows(
    frame_states: list[dict[str, object]],
    side: str,
    opposite_side: str,
    score_key: str,
    threshold: float,
    max_gap_seconds: float,
) -> list[tuple[float, float, str]]:
    windows: list[tuple[float, float, str]] = []
    current_window: list[dict[str, object]] = []
    previous_time_seconds: float | None = None

    for frame_state in frame_states:
        side_candidate = bool(frame_state["arms"][side]["candidate"])
        opposite_score = float(frame_state[score_key])
        qualifies = side_candidate and opposite_score >= threshold
        time_seconds = float(frame_state["time_seconds"])
        if not qualifies:
            if len(current_window) >= 3:
                windows.append(
                    (
                        float(current_window[0]["time_seconds"]),
                        float(current_window[-1]["time_seconds"]),
                        f"{opposite_side}_suppressed_window",
                    )
                )
            current_window = []
            previous_time_seconds = None
            continue

        if current_window and previous_time_seconds is not None and (time_seconds - previous_time_seconds) > max_gap_seconds:
            if len(current_window) >= 3:
                windows.append(
                    (
                        float(current_window[0]["time_seconds"]),
                        float(current_window[-1]["time_seconds"]),
                        f"{opposite_side}_suppressed_window",
                    )
                )
            current_window = [frame_state]
        else:
            current_window.append(frame_state)
        previous_time_seconds = time_seconds

    if len(current_window) >= 3:
        windows.append(
            (
                float(current_window[0]["time_seconds"]),
                float(current_window[-1]["time_seconds"]),
                f"{opposite_side}_suppressed_window",
            )
        )
    return windows


def _merge_time_windows(
    windows: list[tuple[float, float, str]],
    max_gap_seconds: float,
) -> list[tuple[float, float, list[str]]]:
    if not windows:
        return []

    normalized = sorted(
        (
            (max(0.0, start_time), max(start_time, end_time), reason)
            for start_time, end_time, reason in windows
            if end_time > start_time
        ),
        key=lambda item: item[0],
    )
    merged: list[tuple[float, float, list[str]]] = []
    current_start, current_end, current_reasons = normalized[0][0], normalized[0][1], [normalized[0][2]]
    for start_time, end_time, reason in normalized[1:]:
        if start_time <= (current_end + max_gap_seconds):
            current_end = max(current_end, end_time)
            current_reasons.append(reason)
            continue
        merged.append((current_start, current_end, current_reasons))
        current_start, current_end, current_reasons = start_time, end_time, [reason]
    merged.append((current_start, current_end, current_reasons))
    return merged


def _recover_pass2_punches(
    frame_states: list[dict[str, object]],
    anchor_punches: list[dict[str, object]],
    recovery_windows: list[dict[str, object]],
    fps: float,
    config: PunchLogicConfig,
) -> list[dict[str, object]]:
    recovered_punches: list[dict[str, object]] = []
    existing_punches = [dict(punch) for punch in anchor_punches]

    for recovery_reason, channel_key in (
        ("both_burst", "both"),
        ("right_compact", "right"),
        ("left_gap_fill", "left"),
    ):
        channel_punches = _recover_channel_punches(
            frame_states=frame_states,
            recovery_windows=recovery_windows,
            existing_punches=existing_punches + recovered_punches,
            channel_key=channel_key,
            recovery_reason=recovery_reason,
            fps=fps,
            config=config,
        )
        recovered_punches.extend(channel_punches)

    return recovered_punches


def _recover_channel_punches(
    frame_states: list[dict[str, object]],
    recovery_windows: list[dict[str, object]],
    existing_punches: list[dict[str, object]],
    channel_key: str,
    recovery_reason: str,
    fps: float,
    config: PunchLogicConfig,
) -> list[dict[str, object]]:
    recovered_punches: list[dict[str, object]] = []
    score_key = f"{channel_key}_recovery_score"
    enter_threshold, exit_threshold, peak_threshold, spacing_seconds = _recovery_channel_config(channel_key, config)
    for recovery_window in recovery_windows:
        window_frames = [
            frame_state
            for frame_state in frame_states
            if (
                float(recovery_window["start_time_seconds"])
                <= float(frame_state["time_seconds"])
                <= float(recovery_window["end_time_seconds"])
            )
        ]
        if not window_frames:
            continue
        score_segments = _build_recovery_score_segments(
            frame_states=window_frames,
            score_key=score_key,
            enter_threshold=enter_threshold,
            exit_threshold=exit_threshold,
            max_gap_seconds=config.recovery_segment_gap_seconds,
        )
        for score_segment in score_segments:
            peak_indexes = _extract_recovery_peak_indexes(
                segment=score_segment,
                score_key=score_key,
                peak_threshold=peak_threshold,
                spacing_seconds=spacing_seconds,
                prominence_threshold=config.recovery_peak_prominence,
                min_frames=max(2, config.min_persistence_frames - 1),
            )
            if not peak_indexes:
                continue
            event_windows = _split_score_segment_by_peaks(
                segment=score_segment,
                score_key=score_key,
                peak_indexes=peak_indexes,
            )
            for peak_index, event_window in zip(peak_indexes, event_windows, strict=True):
                candidate_punch = _build_recovered_event(
                    channel_key=channel_key,
                    event_window=event_window,
                    representative_frame=score_segment[peak_index],
                    recovery_reason=recovery_reason,
                    fps=fps,
                    config=config,
                )
                if candidate_punch is None:
                    continue
                if _is_duplicate_or_vetoed(
                    candidate_punch=candidate_punch,
                    existing_punches=existing_punches + recovered_punches,
                    config=config,
                ):
                    continue
                recovered_punches.append(candidate_punch)
    return recovered_punches


def _recovery_channel_config(
    channel_key: str,
    config: PunchLogicConfig,
) -> tuple[float, float, float, float]:
    if channel_key == "left":
        return (
            config.left_recovery_enter_score,
            config.left_recovery_exit_score,
            config.left_recovery_peak_score,
            config.recovery_peak_spacing_seconds,
        )
    if channel_key == "right":
        return (
            config.right_recovery_enter_score,
            config.right_recovery_exit_score,
            config.right_recovery_peak_score,
            config.recovery_peak_spacing_seconds,
        )
    return (
        config.both_recovery_enter_score,
        config.both_recovery_exit_score,
        config.both_recovery_peak_score,
        config.both_recovery_peak_spacing_seconds,
    )


def _build_recovery_score_segments(
    frame_states: list[dict[str, object]],
    score_key: str,
    enter_threshold: float,
    exit_threshold: float,
    max_gap_seconds: float,
) -> list[list[dict[str, object]]]:
    segments: list[list[dict[str, object]]] = []
    current_segment: list[dict[str, object]] = []
    previous_time_seconds: float | None = None

    for frame_state in frame_states:
        score = float(frame_state[score_key])
        time_seconds = float(frame_state["time_seconds"])
        if score < exit_threshold:
            if current_segment:
                segments.append(current_segment)
                current_segment = []
            previous_time_seconds = None
            continue

        if current_segment and previous_time_seconds is not None and (time_seconds - previous_time_seconds) > max_gap_seconds:
            segments.append(current_segment)
            current_segment = [frame_state]
        else:
            current_segment.append(frame_state)
        previous_time_seconds = time_seconds

    if current_segment:
        segments.append(current_segment)

    return [
        segment
        for segment in segments
        if sum(1 for frame_state in segment if float(frame_state[score_key]) >= enter_threshold) >= 2
    ]


def _extract_recovery_peak_indexes(
    segment: list[dict[str, object]],
    score_key: str,
    peak_threshold: float,
    spacing_seconds: float,
    prominence_threshold: float,
    min_frames: int,
) -> list[int]:
    candidate_indexes: list[int] = []
    for index, frame_state in enumerate(segment):
        score = float(frame_state[score_key])
        if score < peak_threshold:
            continue
        left_score = float(segment[index - 1][score_key]) if index > 0 else float("-inf")
        right_score = float(segment[index + 1][score_key]) if index + 1 < len(segment) else float("-inf")
        if not (score >= left_score and score >= right_score and (score > left_score or score > right_score)):
            continue
        if _count_recovery_scores_above(
            segment=segment,
            score_key=score_key,
            peak_index=index,
            threshold=peak_threshold * 0.75,
        ) < min_frames:
            continue
        if _recovery_peak_prominence(segment=segment, score_key=score_key, peak_index=index) < prominence_threshold:
            continue
        candidate_indexes.append(index)

    selected_indexes: list[int] = []
    for candidate_index in candidate_indexes:
        candidate_time = float(segment[candidate_index]["time_seconds"])
        candidate_score = float(segment[candidate_index][score_key])
        if not selected_indexes:
            selected_indexes.append(candidate_index)
            continue

        previous_index = selected_indexes[-1]
        previous_time = float(segment[previous_index]["time_seconds"])
        previous_score = float(segment[previous_index][score_key])
        valley_drop = _recovery_valley_drop(
            segment=segment,
            score_key=score_key,
            left_index=previous_index,
            right_index=candidate_index,
        )
        if candidate_time - previous_time >= spacing_seconds:
            selected_indexes.append(candidate_index)
            continue
        if valley_drop >= (prominence_threshold * 0.85):
            selected_indexes.append(candidate_index)
            continue
        if candidate_score > previous_score:
            selected_indexes[-1] = candidate_index

    return selected_indexes


def _split_score_segment_by_peaks(
    segment: list[dict[str, object]],
    score_key: str,
    peak_indexes: list[int],
) -> list[list[dict[str, object]]]:
    if not peak_indexes:
        return [segment]
    if len(peak_indexes) == 1:
        return [segment]

    valleys: list[int] = []
    for left_peak_index, right_peak_index in zip(peak_indexes, peak_indexes[1:]):
        valley_index = min(
            range(left_peak_index, right_peak_index + 1),
            key=lambda index: float(segment[index][score_key]),
        )
        valleys.append(valley_index)

    event_windows: list[list[dict[str, object]]] = []
    start_index = 0
    for valley_index in valleys:
        event_windows.append(segment[start_index: valley_index + 1])
        start_index = valley_index + 1
    event_windows.append(segment[start_index:])
    return event_windows


def _count_recovery_scores_above(
    segment: list[dict[str, object]],
    score_key: str,
    peak_index: int,
    threshold: float,
) -> int:
    indices = (max(0, peak_index - 1), peak_index, min(len(segment) - 1, peak_index + 1))
    return sum(1 for index in indices if float(segment[index][score_key]) >= threshold)


def _recovery_peak_prominence(
    segment: list[dict[str, object]],
    score_key: str,
    peak_index: int,
) -> float:
    peak_score = float(segment[peak_index][score_key])
    left_min = min(float(frame_state[score_key]) for frame_state in segment[: peak_index + 1])
    right_min = min(float(frame_state[score_key]) for frame_state in segment[peak_index:])
    return min(peak_score - left_min, peak_score - right_min)


def _recovery_valley_drop(
    segment: list[dict[str, object]],
    score_key: str,
    left_index: int,
    right_index: int,
) -> float:
    left_score = float(segment[left_index][score_key])
    right_score = float(segment[right_index][score_key])
    valley_score = min(float(segment[index][score_key]) for index in range(left_index, right_index + 1))
    return min(left_score, right_score) - valley_score


def _build_recovered_event(
    channel_key: str,
    event_window: list[dict[str, object]],
    representative_frame: dict[str, object],
    recovery_reason: str,
    fps: float,
    config: PunchLogicConfig,
) -> dict[str, object] | None:
    if channel_key == "both":
        return _build_recovered_both_event(
            event_window=event_window,
            representative_frame=representative_frame,
            fps=fps,
            config=config,
        )
    return _build_recovered_arm_event(
        side=channel_key,
        event_window=event_window,
        representative_frame=representative_frame,
        recovery_reason=recovery_reason,
        fps=fps,
        config=config,
    )


def _build_recovered_arm_event(
    side: str,
    event_window: list[dict[str, object]],
    representative_frame: dict[str, object],
    recovery_reason: str,
    fps: float,
    config: PunchLogicConfig,
) -> dict[str, object] | None:
    cycle_metrics = _compute_event_cycle_metrics(
        event_window=event_window,
        side=side,
        representative_frame=representative_frame,
    )
    if not _passes_recovery_cycle_filters(
        cycle_metrics=cycle_metrics,
        channel_key=side,
        config=config,
    ):
        return None
    arm_state = representative_frame["arms"][side]
    if float(arm_state["score_components"]["guard_pose"]) > config.recovery_guard_penalty_max:
        return None
    event = _build_arm_event_from_window(
        side=side,
        event_window=event_window,
        representative_frame=representative_frame,
        fps=fps,
        cycle_metrics=cycle_metrics,
        config=config,
    )
    event["detection_pass"] = "pass2_recovered"
    event["recovery_reason"] = recovery_reason
    event["selection_reason"] = "pass2_recovered"
    return event


def _build_recovered_both_event(
    event_window: list[dict[str, object]],
    representative_frame: dict[str, object],
    fps: float,
    config: PunchLogicConfig,
) -> dict[str, object] | None:
    left_cycle_metrics = _compute_event_cycle_metrics(
        event_window=event_window,
        side="left",
        representative_frame=representative_frame,
    )
    right_cycle_metrics = _compute_event_cycle_metrics(
        event_window=event_window,
        side="right",
        representative_frame=representative_frame,
    )
    if not _passes_recovery_cycle_filters(
        cycle_metrics=left_cycle_metrics,
        channel_key="both",
        config=config,
    ):
        return None
    if not _passes_recovery_cycle_filters(
        cycle_metrics=right_cycle_metrics,
        channel_key="both",
        config=config,
    ):
        return None
    if float(representative_frame["bilateral_penalty"]) > config.recovery_bilateral_penalty_max:
        return None
    left_event = _build_arm_event_from_window(
        side="left",
        event_window=event_window,
        representative_frame=representative_frame,
        fps=fps,
        cycle_metrics=left_cycle_metrics,
        config=config,
    )
    right_event = _build_arm_event_from_window(
        side="right",
        event_window=event_window,
        representative_frame=representative_frame,
        fps=fps,
        cycle_metrics=right_cycle_metrics,
        config=config,
    )
    both_event = _merge_two_events(left_event, right_event)
    both_event["detection_pass"] = "pass2_recovered"
    both_event["recovery_reason"] = "both_burst"
    both_event["selection_reason"] = "pass2_recovered"
    return both_event


def _is_duplicate_or_vetoed(
    candidate_punch: dict[str, object],
    existing_punches: list[dict[str, object]],
    config: PunchLogicConfig,
) -> bool:
    candidate_time = float(candidate_punch["trigger_time_seconds"])
    for existing_punch in existing_punches:
        existing_time = float(existing_punch["trigger_time_seconds"])
        if abs(candidate_time - existing_time) > config.duplicate_event_window_seconds:
            continue
        retraction = min(
            _maybe_float(candidate_punch.get("retraction_drop_norm")) or 0.0,
            _maybe_float(existing_punch.get("retraction_drop_norm")) or 0.0,
        )
        if retraction < config.duplicate_event_min_retraction_drop_norm:
            return True
    if (_maybe_float(candidate_punch.get("peak_clearance_norm")) or 0.0) < config.min_peak_clearance_norm:
        return True
    if (_maybe_float(candidate_punch.get("peak_score_margin")) or 0.0) < 0.0 and candidate_punch["side"] != "both":
        return True
    return False


def _finalize_combined_punches(
    anchor_punches: list[dict[str, object]],
    recovered_punches: list[dict[str, object]],
    frame_states: list[dict[str, object]],
    config: PunchLogicConfig,
) -> list[dict[str, object]]:
    combined_punches = [dict(punch) for punch in anchor_punches] + [dict(punch) for punch in recovered_punches]
    combined_punches = _relabel_single_arm_events_to_both(
        punches=combined_punches,
        frame_states=frame_states,
        config=config,
    )
    both_punches = [dict(punch) for punch in combined_punches if punch["side"] == "both"]
    left_punches = [dict(punch) for punch in combined_punches if punch["side"] == "left"]
    right_punches = [dict(punch) for punch in combined_punches if punch["side"] == "right"]

    merged_singles = _merge_arm_events(left_punches, right_punches, config=config)
    for punch in merged_singles:
        punch.pop("index", None)
    all_punches = merged_singles + both_punches
    all_punches.sort(key=lambda punch: float(punch["trigger_time_seconds"]))
    all_punches = _merge_nearby_duplicate_events(combined_events=all_punches, config=config)
    all_punches.sort(key=lambda punch: float(punch["trigger_time_seconds"]))
    for index, punch in enumerate(all_punches, start=1):
        punch["index"] = index
    return all_punches

def _merge_arm_events(
    left_arm_events: list[dict[str, object]],
    right_arm_events: list[dict[str, object]],
    config: PunchLogicConfig,
) -> list[dict[str, object]]:
    candidate_pairs: list[tuple[float, float, int, int]] = []
    for left_index, left_event in enumerate(left_arm_events):
        for right_index, right_event in enumerate(right_arm_events):
            time_delta = abs(
                float(left_event["trigger_time_seconds"]) - float(right_event["trigger_time_seconds"])
            )
            if time_delta > config.merge_both_window_seconds:
                continue
            overlap = (
                max(float(left_event["start_time_seconds"]), float(right_event["start_time_seconds"]))
                <= min(float(left_event["end_time_seconds"]), float(right_event["end_time_seconds"]))
                + config.merge_both_window_seconds
            )
            if not overlap:
                continue
            combined_score = max(float(left_event["peak_score"]), float(right_event["peak_score"]))
            candidate_pairs.append((time_delta, -combined_score, left_index, right_index))

    candidate_pairs.sort()
    matched_left: set[int] = set()
    matched_right: set[int] = set()
    merged_events: list[dict[str, object]] = []

    for _, _, left_index, right_index in candidate_pairs:
        if left_index in matched_left or right_index in matched_right:
            continue
        matched_left.add(left_index)
        matched_right.add(right_index)
        merged_events.append(_merge_two_events(left_arm_events[left_index], right_arm_events[right_index]))

    remaining_events = [
        event for index, event in enumerate(left_arm_events) if index not in matched_left
    ] + [
        event for index, event in enumerate(right_arm_events) if index not in matched_right
    ]

    combined_events = remaining_events + merged_events
    combined_events.sort(key=lambda event: float(event["trigger_time_seconds"]))
    combined_events = _merge_nearby_duplicate_events(combined_events=combined_events, config=config)
    for index, event in enumerate(combined_events, start=1):
        event["index"] = index
    return combined_events


def _merge_two_events(left_event: dict[str, object], right_event: dict[str, object]) -> dict[str, object]:
    representative_event = (
        left_event if float(left_event["peak_score"]) >= float(right_event["peak_score"]) else right_event
    )
    merged_event = dict(representative_event)
    detection_pass, recovery_reason = _resolve_merge_metadata(left_event, right_event)
    merged_event.update(
        {
            "side": "both",
            "event_source_arm": "left+right",
            "detection_pass": detection_pass,
            "recovery_reason": recovery_reason,
            "start_frame": min(int(left_event["start_frame"]), int(right_event["start_frame"])),
            "start_time_seconds": round(
                min(float(left_event["start_time_seconds"]), float(right_event["start_time_seconds"])),
                6,
            ),
            "start_timestamp": (
                left_event["start_timestamp"]
                if float(left_event["start_time_seconds"]) <= float(right_event["start_time_seconds"])
                else right_event["start_timestamp"]
            ),
            "end_frame": max(int(left_event["end_frame"]), int(right_event["end_frame"])),
            "end_time_seconds": round(
                max(float(left_event["end_time_seconds"]), float(right_event["end_time_seconds"])),
                6,
            ),
            "end_timestamp": (
                left_event["end_timestamp"]
                if float(left_event["end_time_seconds"]) >= float(right_event["end_time_seconds"])
                else right_event["end_timestamp"]
            ),
            "duration_seconds": round(
                max(float(left_event["end_time_seconds"]), float(right_event["end_time_seconds"]))
                - min(float(left_event["start_time_seconds"]), float(right_event["start_time_seconds"])),
                6,
            ),
            "end_reason": "merged_simultaneous",
            "peak_score": round(
                max(float(left_event["peak_score"]), float(right_event["peak_score"])),
                6,
            ),
            "score_components": {
                "left": left_event["score_components"],
                "right": right_event["score_components"],
            },
            "valid_frame_count": int(left_event["valid_frame_count"]) + int(right_event["valid_frame_count"]),
            "total_frame_count": int(left_event["total_frame_count"]) + int(right_event["total_frame_count"]),
            "valid_frame_fraction": round(
                max(float(left_event["valid_frame_fraction"]), float(right_event["valid_frame_fraction"])),
                6,
            ),
            "confidence": round(
                max(float(left_event["confidence"]), float(right_event["confidence"])),
                6,
            ),
            "selection_reason": "merged_simultaneous",
            "candidate_sides": ["left", "right"],
            "merged_from": [
                {
                    "side": "left",
                    "trigger_frame": left_event["trigger_frame"],
                    "trigger_time_seconds": left_event["trigger_time_seconds"],
                    "trigger_timestamp": left_event["trigger_timestamp"],
                },
                {
                    "side": "right",
                    "trigger_frame": right_event["trigger_frame"],
                    "trigger_time_seconds": right_event["trigger_time_seconds"],
                    "trigger_timestamp": right_event["trigger_timestamp"],
                },
            ],
        }
    )
    return merged_event


def _merge_nearby_duplicate_events(
    combined_events: list[dict[str, object]],
    config: PunchLogicConfig,
) -> list[dict[str, object]]:
    if not combined_events:
        return []

    merged: list[dict[str, object]] = [dict(combined_events[0])]
    for current_event in combined_events[1:]:
        previous_event = merged[-1]
        duplicate_window_seconds = _duplicate_window_seconds_for_pair(
            previous_event=previous_event,
            current_event=current_event,
            config=config,
        )
        trigger_delta = (
            float(current_event["trigger_time_seconds"]) - float(previous_event["trigger_time_seconds"])
        )
        if trigger_delta > duplicate_window_seconds:
            merged.append(dict(current_event))
            continue

        previous_retraction = _maybe_float(previous_event.get("retraction_drop_norm")) or 0.0
        current_retraction = _maybe_float(current_event.get("retraction_drop_norm")) or 0.0
        same_motion_cluster = (
            min(previous_retraction, current_retraction) < config.duplicate_event_min_retraction_drop_norm
            or trigger_delta <= (duplicate_window_seconds * 0.75)
        )
        if not same_motion_cluster:
            merged.append(dict(current_event))
            continue

        merged[-1] = _merge_duplicate_pair(previous_event=previous_event, current_event=current_event)

    return merged


def _duplicate_window_seconds_for_pair(
    previous_event: dict[str, object],
    current_event: dict[str, object],
    config: PunchLogicConfig,
) -> float:
    previous_pass = str(previous_event.get("detection_pass") or "pass1")
    current_pass = str(current_event.get("detection_pass") or "pass1")
    if previous_pass == "pass2_recovered" or current_pass == "pass2_recovered":
        return config.post_recovery_dedupe_window_seconds
    return config.duplicate_event_window_seconds


def _merge_duplicate_pair(
    previous_event: dict[str, object],
    current_event: dict[str, object],
) -> dict[str, object]:
    representative_event = (
        previous_event
        if float(previous_event["peak_score"]) >= float(current_event["peak_score"])
        else current_event
    )
    merged_event = dict(representative_event)
    merged_side = previous_event["side"]
    if previous_event["side"] != current_event["side"]:
        merged_side = "both"
    detection_pass, recovery_reason = _resolve_merge_metadata(previous_event, current_event)

    merged_event.update(
        {
            "side": merged_side,
            "event_source_arm": (
                previous_event["event_source_arm"]
                if previous_event["event_source_arm"] == current_event["event_source_arm"]
                else "merged_duplicate"
            ),
            "detection_pass": detection_pass,
            "recovery_reason": recovery_reason,
            "start_frame": min(int(previous_event["start_frame"]), int(current_event["start_frame"])),
            "start_time_seconds": round(
                min(float(previous_event["start_time_seconds"]), float(current_event["start_time_seconds"])),
                6,
            ),
            "start_timestamp": (
                previous_event["start_timestamp"]
                if float(previous_event["start_time_seconds"]) <= float(current_event["start_time_seconds"])
                else current_event["start_timestamp"]
            ),
            "end_frame": max(int(previous_event["end_frame"]), int(current_event["end_frame"])),
            "end_time_seconds": round(
                max(float(previous_event["end_time_seconds"]), float(current_event["end_time_seconds"])),
                6,
            ),
            "end_timestamp": (
                previous_event["end_timestamp"]
                if float(previous_event["end_time_seconds"]) >= float(current_event["end_time_seconds"])
                else current_event["end_timestamp"]
            ),
            "duration_seconds": round(
                max(float(previous_event["end_time_seconds"]), float(current_event["end_time_seconds"]))
                - min(float(previous_event["start_time_seconds"]), float(current_event["start_time_seconds"])),
                6,
            ),
            "retraction_drop_norm": round(
                max(
                    _maybe_float(previous_event.get("retraction_drop_norm")) or 0.0,
                    _maybe_float(current_event.get("retraction_drop_norm")) or 0.0,
                ),
                6,
            ),
            "selection_reason": "merged_duplicate",
            "candidate_sides": sorted(
                set(previous_event.get("candidate_sides", [])) | set(current_event.get("candidate_sides", []))
            ),
            "merged_from": [
                {
                    "side": previous_event["side"],
                    "trigger_frame": previous_event["trigger_frame"],
                    "trigger_time_seconds": previous_event["trigger_time_seconds"],
                },
                {
                    "side": current_event["side"],
                    "trigger_frame": current_event["trigger_frame"],
                    "trigger_time_seconds": current_event["trigger_time_seconds"],
                },
            ],
        }
    )
    return merged_event


def _resolve_merge_metadata(
    first_event: dict[str, object],
    second_event: dict[str, object],
) -> tuple[str, str | None]:
    first_pass = str(first_event.get("detection_pass") or "pass1")
    second_pass = str(second_event.get("detection_pass") or "pass1")
    if first_pass == "pass2_recovered" or second_pass == "pass2_recovered":
        for recovery_reason in (first_event.get("recovery_reason"), second_event.get("recovery_reason")):
            if recovery_reason is not None:
                return "pass2_recovered", str(recovery_reason)
        return "pass2_recovered", "merged_recovered"
    return "pass1", None


def _count_scores_above(
    segment: list[dict[str, object]],
    side: str,
    peak_index: int,
    threshold: float,
) -> int:
    indices = (max(0, peak_index - 1), peak_index, min(len(segment) - 1, peak_index + 1))
    return sum(1 for index in indices if _arm_score(segment[index], side) >= threshold)


def _segment_peak_prominence(
    segment: list[dict[str, object]],
    side: str,
    peak_index: int,
    window_seconds: float,
) -> float:
    peak_time = float(segment[peak_index]["time_seconds"])
    peak_signal = _arm_score(segment[peak_index], side)
    left_min = min(
        _arm_score(frame, side)
        for frame in segment
        if peak_time - window_seconds <= float(frame["time_seconds"]) <= peak_time
    )
    right_min = min(
        _arm_score(frame, side)
        for frame in segment
        if peak_time <= float(frame["time_seconds"]) <= peak_time + window_seconds
    )
    return min(peak_signal - left_min, peak_signal - right_min)


def _valley_drop_between(
    segment: list[dict[str, object]],
    side: str,
    left_index: int,
    right_index: int,
) -> float:
    left_score = _arm_score(segment[left_index], side)
    right_score = _arm_score(segment[right_index], side)
    valley_score = min(_arm_score(segment[index], side) for index in range(left_index, right_index + 1))
    return min(left_score, right_score) - valley_score


def _arm_score(frame: dict[str, object], side: str) -> float:
    return float(frame["arms"][side]["score"])


def _compute_quality_score(
    landmarks: dict[str, object],
    landmark_names: tuple[str, ...],
) -> float:
    values: list[float] = []
    for landmark_name in landmark_names:
        payload = landmarks.get(landmark_name)
        if not isinstance(payload, dict):
            continue
        visibility = _maybe_float(payload.get("visibility"))
        presence = _maybe_float(payload.get("presence"))
        candidate_values = [value for value in (visibility, presence) if value is not None]
        if candidate_values:
            values.append(sum(candidate_values) / len(candidate_values))
    if not values:
        return 0.0
    return sum(values) / len(values)


def _feature_component(raw_value: float, target_value: float) -> float:
    if target_value <= 1e-9:
        return 0.0
    return _clip(raw_value / target_value, 0.0, 1.25)


def _torso_center_px(smoothed_points: dict[str, Point | None]) -> Point | None:
    candidate_points = [
        smoothed_points.get("left_shoulder"),
        smoothed_points.get("right_shoulder"),
        smoothed_points.get("left_hip"),
        smoothed_points.get("right_hip"),
    ]
    valid_points = [point for point in candidate_points if point is not None]
    if len(valid_points) < 2:
        return None
    return _center_of_points(valid_points)


def _shoulder_width_px(smoothed_points: dict[str, Point | None]) -> float | None:
    left_shoulder = smoothed_points.get("left_shoulder")
    right_shoulder = smoothed_points.get("right_shoulder")
    if left_shoulder is None or right_shoulder is None:
        return None
    return _distance(left_shoulder, right_shoulder)


def _center_of_points(points: list[Point]) -> Point:
    x_sum = sum(point[0] for point in points)
    y_sum = sum(point[1] for point in points)
    return (x_sum / len(points), y_sum / len(points))


def _distance(first: Point, second: Point) -> float:
    return math.hypot(first[0] - second[0], first[1] - second[1])


def _compute_angle(shoulder: Point, elbow: Point, wrist: Point) -> float | None:
    upper_arm = (shoulder[0] - elbow[0], shoulder[1] - elbow[1])
    forearm = (wrist[0] - elbow[0], wrist[1] - elbow[1])

    upper_norm = math.hypot(*upper_arm)
    forearm_norm = math.hypot(*forearm)
    if upper_norm <= 1e-9 or forearm_norm <= 1e-9:
        return None

    dot_product = upper_arm[0] * forearm[0] + upper_arm[1] * forearm[1]
    cosine = max(-1.0, min(1.0, dot_product / (upper_norm * forearm_norm)))
    return math.degrees(math.acos(cosine))


def _ema_point(
    current_point: Point,
    previous_point: Point | None,
    alpha: float,
) -> Point:
    if previous_point is None:
        return current_point
    return (
        (alpha * current_point[0]) + ((1.0 - alpha) * previous_point[0]),
        (alpha * current_point[1]) + ((1.0 - alpha) * previous_point[1]),
    )


def _serialize_point(point: Point | None) -> dict[str, float] | None:
    if point is None:
        return None
    return {
        "x": round(point[0], 6),
        "y": round(point[1], 6),
    }


def _deserialize_point(payload: object) -> Point | None:
    if not isinstance(payload, dict):
        return None
    x = _maybe_float(payload.get("x"))
    y = _maybe_float(payload.get("y"))
    if x is None or y is None:
        return None
    return (x, y)


def _frame_time_seconds(frame: dict[str, object], fps: float, frame_index: int) -> float:
    time_seconds = frame.get("time_seconds")
    if time_seconds is None:
        return frame_index / fps
    return float(time_seconds)


def _frame_timestamp(frame: dict[str, object], frame_time_seconds: float) -> str:
    timestamp = frame.get("timestamp")
    if timestamp is None:
        return format_timestamp(frame_time_seconds)
    return str(timestamp)


def _safe_delta_time(current_time_seconds: float, previous_time_seconds: float | None) -> float | None:
    if previous_time_seconds is None:
        return None
    delta_time = current_time_seconds - previous_time_seconds
    if delta_time <= 1e-6:
        return None
    return delta_time


def _maybe_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _clip(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def _round_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    return round(float(value), 6)


def format_timestamp(total_seconds: float) -> str:
    total_milliseconds = int(round(total_seconds * 1000))
    hours, remainder = divmod(total_milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, milliseconds = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


def _utc_now() -> str:
    return datetime.now(tz=UTC).isoformat()
