"""
Move classifier for punch-style dance moves.

Single simplified move: AIR PUNCH (any arm). If either arm is extended
and in the air, the frame is tagged as PUNCH. Otherwise it's NONE/UNKNOWN.
"""

from typing import NamedTuple, Optional
from .pose_utils import (
    NormalizedPose,
    is_arm_extended,
    is_wrist_in_air
)
from .config import (
    MoveLabel,
    DetectionThresholds,
    DEFAULT_THRESHOLDS,
    MIN_LANDMARK_CONFIDENCE,
    ARM_EXTENSION_THRESHOLD,
    ELBOW_ANGLE_THRESHOLD,
    WRIST_HEIGHT_THRESHOLD,
    ANTI_JUMP_GUARD_ENABLED,
    ANTI_JUMP_MIN_WRIST_CLEARANCE,
    ANTI_JUMP_STRONG_EXTENSION_CONFIDENCE,
    ANTI_JUMP_MIN_CLEARANCE_FOR_STRONG_EXTENSION,
    OVERHEAD_EXTENSION_ENABLED,
    OVERHEAD_EXTENSION_MIN_WRIST_DISTANCE,
    OVERHEAD_EXTENSION_MIN_ELBOW_ANGLE,
    OVERHEAD_EXTENSION_MIN_WRIST_CLEARANCE,
)


class ClassificationResult(NamedTuple):
    """Result of move classification for a single frame."""
    move: str           # Move label (RIGHT, LEFT, BOTH, NONE, UNKNOWN)
    confidence: float   # Confidence score (0.0 to 1.0)
    details: dict       # Detailed breakdown for debugging


class ArmState(NamedTuple):
    """State of a single arm."""
    is_extended: bool
    extension_confidence: float
    is_in_air: bool
    air_confidence: float
    is_punching: bool  # Extended AND in air


def _passes_anti_jump_guard(
    arm: ArmState,
    wrist_height_offset: float,
    thresholds: DetectionThresholds
) -> tuple:
    """
    Return (keep, clearance, direct_ok, strong_ok) for a punch candidate arm.
    """
    clearance = thresholds.wrist_height_threshold - wrist_height_offset
    direct_ok = clearance >= ANTI_JUMP_MIN_WRIST_CLEARANCE
    strong_ok = (
        arm.extension_confidence >= ANTI_JUMP_STRONG_EXTENSION_CONFIDENCE
        and clearance >= ANTI_JUMP_MIN_CLEARANCE_FOR_STRONG_EXTENSION
    )
    keep = (not ANTI_JUMP_GUARD_ENABLED) or direct_ok or strong_ok
    return keep, clearance, direct_ok, strong_ok


def _passes_overhead_extension_guard(
    wrist_to_shoulder_dist: float,
    elbow_angle: float,
    wrist_height_offset: float,
    thresholds: DetectionThresholds,
) -> tuple:
    """
    Return (triggered, confidence, diagnostics) for overhead-extension recovery.

    This is a conservative fallback for visually valid upward/overhead punches:
    if wrist is clearly above shoulder, elbow is sufficiently open, and wrist is
    not too close to shoulder, treat arm as extended.
    """
    clearance = thresholds.wrist_height_threshold - wrist_height_offset
    distance_ok = wrist_to_shoulder_dist >= OVERHEAD_EXTENSION_MIN_WRIST_DISTANCE
    angle_ok = elbow_angle >= OVERHEAD_EXTENSION_MIN_ELBOW_ANGLE
    clearance_ok = clearance >= OVERHEAD_EXTENSION_MIN_WRIST_CLEARANCE
    triggered = bool(
        OVERHEAD_EXTENSION_ENABLED and distance_ok and angle_ok and clearance_ok
    )
    confidence = 0.0
    if triggered:
        dist_margin = max(0.0, wrist_to_shoulder_dist - OVERHEAD_EXTENSION_MIN_WRIST_DISTANCE)
        angle_margin = max(0.0, elbow_angle - OVERHEAD_EXTENSION_MIN_ELBOW_ANGLE)
        clearance_margin = max(0.0, clearance - OVERHEAD_EXTENSION_MIN_WRIST_CLEARANCE)
        confidence = min(
            1.0,
            0.6
            + min(0.2, dist_margin / 0.8)
            + min(0.1, angle_margin / 40.0)
            + min(0.1, clearance_margin / 0.3),
        )
    diagnostics = {
        "enabled": OVERHEAD_EXTENSION_ENABLED,
        "triggered": triggered,
        "distance_ok": distance_ok,
        "angle_ok": angle_ok,
        "clearance_ok": clearance_ok,
        "clearance": round(clearance, 3),
        "wrist_dist": round(wrist_to_shoulder_dist, 3),
        "elbow_angle": round(elbow_angle, 1),
    }
    return triggered, confidence, diagnostics


def analyze_arm(
    wrist_to_shoulder_dist: float,
    elbow_angle: float,
    wrist_height_offset: float,
    thresholds: Optional[DetectionThresholds] = None
) -> ArmState:
    """
    Analyze the state of a single arm.

    Args:
        wrist_to_shoulder_dist: Normalized distance from wrist to shoulder
        elbow_angle: Angle at elbow in degrees
        wrist_height_offset: Vertical offset of wrist from shoulder (normalized)
        thresholds: Optional thresholds; if None, config defaults are used.

    Returns:
        ArmState with extension, height, and punch status
    """
    t = thresholds or DEFAULT_THRESHOLDS
    # Check if arm is extended
    is_extended, ext_conf = is_arm_extended(
        wrist_to_shoulder_dist,
        elbow_angle,
        t.arm_extension_threshold,
        t.elbow_angle_threshold
    )
    if not is_extended:
        overhead_triggered, overhead_conf, _ = _passes_overhead_extension_guard(
            wrist_to_shoulder_dist=wrist_to_shoulder_dist,
            elbow_angle=elbow_angle,
            wrist_height_offset=wrist_height_offset,
            thresholds=t,
        )
        if overhead_triggered:
            is_extended = True
            ext_conf = max(ext_conf, overhead_conf)

    # Check if wrist is in the air
    is_in_air, air_conf = is_wrist_in_air(
        wrist_height_offset,
        t.wrist_height_threshold
    )

    # Arm is "punching" if both conditions are met
    is_punching = is_extended and is_in_air

    return ArmState(
        is_extended=is_extended,
        extension_confidence=ext_conf,
        is_in_air=is_in_air,
        air_confidence=air_conf,
        is_punching=is_punching
    )


def classify_move(
    pose: Optional[NormalizedPose],
    thresholds: Optional[DetectionThresholds] = None
) -> ClassificationResult:
    """
    Classify the dance move based on normalized pose data.

    This is the main classification function that applies the rule-based
    logic to determine what move (if any) is being performed.

    Args:
        pose: NormalizedPose data, or None if pose extraction failed
        thresholds: Optional detection thresholds; if None, config defaults are used.

    Returns:
        ClassificationResult with move label, confidence, and details
    """
    t = thresholds or DEFAULT_THRESHOLDS

    # Handle missing pose data
    if pose is None:
        return ClassificationResult(
            move=MoveLabel.UNKNOWN,
            confidence=0.0,
            details={"reason": "pose_extraction_failed"}
        )

    # Check landmark confidence
    if pose.min_confidence < t.min_landmark_confidence:
        return ClassificationResult(
            move=MoveLabel.UNKNOWN,
            confidence=0.0,
            details={
                "reason": "low_landmark_confidence",
                "min_confidence": pose.min_confidence,
                "threshold": t.min_landmark_confidence,
                "landmark_confidences": pose.landmark_confidences
            }
        )

    # Analyze each arm
    right_arm = analyze_arm(
        pose.right_wrist_to_shoulder_dist,
        pose.right_elbow_angle,
        pose.right_wrist_height_offset,
        thresholds=t
    )

    left_arm = analyze_arm(
        pose.left_wrist_to_shoulder_dist,
        pose.left_elbow_angle,
        pose.left_wrist_height_offset,
        thresholds=t
    )

    # Build details dictionary for debugging
    details = {
        "right_arm": {
            "extended": right_arm.is_extended,
            "extension_confidence": round(right_arm.extension_confidence, 3),
            "in_air": right_arm.is_in_air,
            "air_confidence": round(right_arm.air_confidence, 3),
            "punching": right_arm.is_punching,
            "wrist_dist": round(pose.right_wrist_to_shoulder_dist, 3),
            "elbow_angle": round(pose.right_elbow_angle, 1),
            "wrist_height": round(pose.right_wrist_height_offset, 3),
        },
        "left_arm": {
            "extended": left_arm.is_extended,
            "extension_confidence": round(left_arm.extension_confidence, 3),
            "in_air": left_arm.is_in_air,
            "air_confidence": round(left_arm.air_confidence, 3),
            "punching": left_arm.is_punching,
            "wrist_dist": round(pose.left_wrist_to_shoulder_dist, 3),
            "elbow_angle": round(pose.left_elbow_angle, 1),
            "wrist_height": round(pose.left_wrist_height_offset, 3),
        },
        "shoulder_width": round(pose.shoulder_width, 4),
        "min_confidence": round(pose.min_confidence, 3),
    }
    _r_overhead, _r_overhead_conf, r_overhead_dbg = _passes_overhead_extension_guard(
        wrist_to_shoulder_dist=pose.right_wrist_to_shoulder_dist,
        elbow_angle=pose.right_elbow_angle,
        wrist_height_offset=pose.right_wrist_height_offset,
        thresholds=t,
    )
    _l_overhead, _l_overhead_conf, l_overhead_dbg = _passes_overhead_extension_guard(
        wrist_to_shoulder_dist=pose.left_wrist_to_shoulder_dist,
        elbow_angle=pose.left_elbow_angle,
        wrist_height_offset=pose.left_wrist_height_offset,
        thresholds=t,
    )
    details["right_arm"]["overhead_extension"] = r_overhead_dbg
    details["left_arm"]["overhead_extension"] = l_overhead_dbg

    candidate_arms = []
    if right_arm.is_punching:
        keep, clearance, direct_ok, strong_ok = _passes_anti_jump_guard(
            right_arm, pose.right_wrist_height_offset, t
        )
        candidate_arms.append((
            "right",
            right_arm,
            pose.right_wrist_height_offset,
            keep,
            clearance,
            direct_ok,
            strong_ok,
        ))
    if left_arm.is_punching:
        keep, clearance, direct_ok, strong_ok = _passes_anti_jump_guard(
            left_arm, pose.left_wrist_height_offset, t
        )
        candidate_arms.append((
            "left",
            left_arm,
            pose.left_wrist_height_offset,
            keep,
            clearance,
            direct_ok,
            strong_ok,
        ))

    details["anti_jump_guard"] = {
        "enabled": ANTI_JUMP_GUARD_ENABLED,
        "min_wrist_clearance": ANTI_JUMP_MIN_WRIST_CLEARANCE,
        "strong_extension_confidence": ANTI_JUMP_STRONG_EXTENSION_CONFIDENCE,
        "strong_extension_min_clearance": ANTI_JUMP_MIN_CLEARANCE_FOR_STRONG_EXTENSION,
        "candidates": {
            side: {
                "kept": keep,
                "clearance": round(clearance, 3),
                "direct_ok": direct_ok,
                "strong_ok": strong_ok,
                "wrist_height": round(wrist_h, 3),
            }
            for side, _arm, wrist_h, keep, clearance, direct_ok, strong_ok in candidate_arms
        },
    }

    valid_punch_arms = [
        (side, arm)
        for side, arm, _wrist_h, keep, _clr, _d, _s in candidate_arms
        if keep
    ]

    # Single unified "PUNCH" move if any arm is punching after anti-jump guard
    if valid_punch_arms:
        details["punching_arms"] = [side for side, _arm in valid_punch_arms]
        confidence = max(
            min(arm.extension_confidence, arm.air_confidence)
            for _side, arm in valid_punch_arms
        )
        return ClassificationResult(
            move=MoveLabel.PUNCH,
            confidence=confidence,
            details=details
        )

    # Jump-like false positive: punch candidates existed but were filtered.
    if candidate_arms and ANTI_JUMP_GUARD_ENABLED:
        details["reason"] = "anti_jump_guard_filtered"
        return ClassificationResult(
            move=MoveLabel.NONE,
            confidence=1.0,
            details=details
        )

    # NONE: No valid punch detected
    return ClassificationResult(
        move=MoveLabel.NONE,
        confidence=1.0,  # We're confident there's no punch
        details=details
    )


def get_expected_move(beat_index: int, pattern: list) -> str:
    """
    Get the expected move for a given beat index based on the pattern.

    The pattern repeats cyclically through all beats.

    Args:
        beat_index: Zero-based index of the beat
        pattern: List of move labels defining the repeating pattern

    Returns:
        Expected move label for this beat
    """
    return pattern[beat_index % len(pattern)]
