"""
Pose utility functions for normalization and geometric calculations.

COORDINATE SYSTEM:
- MediaPipe uses normalized coordinates (0.0 to 1.0)
- Origin (0, 0) is at TOP-LEFT of the image
- X increases to the RIGHT
- Y increases DOWNWARD (important for height comparisons!)
- Z increases TOWARD the camera (not used in 2D analysis)

This means:
- Lower Y value = higher position in image (closer to top)
- wrist.y < shoulder.y means wrist is ABOVE shoulder

NORMALIZATION APPROACH:
All distances are normalized relative to shoulder width to make
detection invariant to:
- Camera distance (person appears larger/smaller)
- Person's body size (different heights/builds)
- Position in frame (person can be anywhere)
"""

import numpy as np
from typing import Optional, Tuple, NamedTuple


class Point2D(NamedTuple):
    """2D point with x, y coordinates in normalized space (0..1)."""
    x: float
    y: float


class Landmark(NamedTuple):
    """Pose landmark with position and visibility confidence."""
    x: float           # Normalized x coordinate (0..1, left to right)
    y: float           # Normalized y coordinate (0..1, top to bottom)
    visibility: float  # Confidence score (0..1)

    @property
    def point(self) -> Point2D:
        """Get 2D point from landmark."""
        return Point2D(self.x, self.y)


class NormalizedPose(NamedTuple):
    """
    Pose data with distances normalized to shoulder width.

    All distance measurements are expressed as multiples of shoulder width.
    This makes the values scale-invariant.
    """
    # Shoulder width in normalized image coordinates (used as scale reference)
    shoulder_width: float

    # Distances from wrist to shoulder (in shoulder-width units)
    left_wrist_to_shoulder_dist: float
    right_wrist_to_shoulder_dist: float

    # Vertical offset of wrist from shoulder (in shoulder-width units)
    # Negative = wrist is above shoulder (lower Y value)
    left_wrist_height_offset: float
    right_wrist_height_offset: float

    # Elbow angles in degrees (180° = fully extended)
    left_elbow_angle: float
    right_elbow_angle: float

    # Minimum confidence among all required landmarks
    min_confidence: float

    # Individual landmark confidences for debugging
    landmark_confidences: dict


def euclidean_distance(p1: Point2D, p2: Point2D) -> float:
    """
    Calculate Euclidean distance between two 2D points.

    Args:
        p1: First point
        p2: Second point

    Returns:
        Distance between points in the same coordinate space
    """
    return np.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2)


def calculate_angle(p1: Point2D, p2: Point2D, p3: Point2D) -> float:
    """
    Calculate angle at p2 formed by points p1-p2-p3.

    This computes the angle of the "elbow" where p2 is the vertex.
    Used to detect arm extension (larger angle = more extended).

    Args:
        p1: First point (e.g., shoulder)
        p2: Vertex point (e.g., elbow)
        p3: Third point (e.g., wrist)

    Returns:
        Angle in degrees (0-180)
        - 0° = points are collinear with p2 between p1 and p3
        - 180° = arm fully extended (p1, p2, p3 in a line)

    Calculation:
        Uses dot product formula: cos(θ) = (v1 · v2) / (|v1| |v2|)
        Where v1 = p1 - p2 and v2 = p3 - p2
    """
    # Create vectors from p2 to p1 and p2 to p3
    v1 = np.array([p1.x - p2.x, p1.y - p2.y])
    v2 = np.array([p3.x - p2.x, p3.y - p2.y])

    # Calculate magnitudes
    mag1 = np.linalg.norm(v1)
    mag2 = np.linalg.norm(v2)

    # Avoid division by zero
    if mag1 < 1e-6 or mag2 < 1e-6:
        return 0.0

    # Calculate cosine of angle using dot product
    cos_angle = np.dot(v1, v2) / (mag1 * mag2)

    # Clamp to valid range [-1, 1] to handle floating point errors
    cos_angle = np.clip(cos_angle, -1.0, 1.0)

    # Convert to degrees
    angle_rad = np.arccos(cos_angle)
    angle_deg = np.degrees(angle_rad)

    return angle_deg


def extract_landmark(landmarks, index: int) -> Optional[Landmark]:
    """
    Extract a landmark from MediaPipe pose results.

    Args:
        landmarks: MediaPipe pose landmarks object
        index: Landmark index (use LandmarkIndex constants)

    Returns:
        Landmark object or None if extraction fails
    """
    try:
        lm = landmarks.landmark[index]
        return Landmark(
            x=lm.x,
            y=lm.y,
            visibility=lm.visibility if hasattr(lm, 'visibility') else 1.0
        )
    except (IndexError, AttributeError):
        return None


def normalize_pose(
    left_shoulder: Landmark,
    right_shoulder: Landmark,
    left_elbow: Landmark,
    right_elbow: Landmark,
    left_wrist: Landmark,
    right_wrist: Landmark
) -> Optional[NormalizedPose]:
    """
    Compute normalized pose measurements from raw landmarks.

    All distance measurements are normalized to shoulder width to achieve
    scale invariance. This means:
    - A value of 1.0 = one shoulder width
    - A value of 2.0 = two shoulder widths

    Args:
        left_shoulder: Left shoulder landmark
        right_shoulder: Right shoulder landmark
        left_elbow: Left elbow landmark
        right_elbow: Right elbow landmark
        left_wrist: Left wrist landmark
        right_wrist: Right wrist landmark

    Returns:
        NormalizedPose with all measurements, or None if normalization fails
    """
    # Calculate shoulder width as the scale reference
    shoulder_width = euclidean_distance(
        left_shoulder.point,
        right_shoulder.point
    )

    # Sanity check: shoulder width should be reasonable
    # In normalized coordinates, typical range is 0.1 to 0.5
    if shoulder_width < 0.01:
        return None  # Person too small or detection error

    # Calculate wrist-to-shoulder distances (normalized)
    # Using same-side shoulder for each arm
    left_wrist_dist = euclidean_distance(
        left_wrist.point,
        left_shoulder.point
    ) / shoulder_width

    right_wrist_dist = euclidean_distance(
        right_wrist.point,
        right_shoulder.point
    ) / shoulder_width

    # Calculate wrist height relative to shoulder (normalized)
    # Negative value means wrist is ABOVE shoulder (remember Y increases downward)
    # We normalize by shoulder width for scale invariance
    left_wrist_height = (left_wrist.y - left_shoulder.y) / shoulder_width
    right_wrist_height = (right_wrist.y - right_shoulder.y) / shoulder_width

    # Calculate elbow angles
    # Angle at elbow between shoulder-elbow-wrist
    left_elbow_angle = calculate_angle(
        left_shoulder.point,
        left_elbow.point,
        left_wrist.point
    )

    right_elbow_angle = calculate_angle(
        right_shoulder.point,
        right_elbow.point,
        right_wrist.point
    )

    # Collect all landmark confidences
    landmark_confidences = {
        "left_shoulder": left_shoulder.visibility,
        "right_shoulder": right_shoulder.visibility,
        "left_elbow": left_elbow.visibility,
        "right_elbow": right_elbow.visibility,
        "left_wrist": left_wrist.visibility,
        "right_wrist": right_wrist.visibility,
    }

    # Find minimum confidence
    min_confidence = min(landmark_confidences.values())

    return NormalizedPose(
        shoulder_width=shoulder_width,
        left_wrist_to_shoulder_dist=left_wrist_dist,
        right_wrist_to_shoulder_dist=right_wrist_dist,
        left_wrist_height_offset=left_wrist_height,
        right_wrist_height_offset=right_wrist_height,
        left_elbow_angle=left_elbow_angle,
        right_elbow_angle=right_elbow_angle,
        min_confidence=min_confidence,
        landmark_confidences=landmark_confidences
    )


def is_arm_extended(
    wrist_to_shoulder_dist: float,
    elbow_angle: float,
    extension_threshold: float,
    angle_threshold: float
) -> Tuple[bool, float]:
    """
    Determine if an arm is extended based on distance and angle.

    An arm is considered extended if EITHER:
    1. Wrist is far from shoulder (distance > threshold), OR
    2. Elbow angle is large (angle > threshold)

    This dual-criteria approach handles cases where:
    - Person punches forward (high distance, moderate angle)
    - Person punches to the side (moderate distance, high angle)

    Args:
        wrist_to_shoulder_dist: Distance from wrist to shoulder (normalized)
        elbow_angle: Angle at elbow in degrees
        extension_threshold: Distance threshold (in shoulder-width units)
        angle_threshold: Angle threshold in degrees

    Returns:
        Tuple of (is_extended: bool, confidence: float)
        Confidence indicates how clearly the arm is extended (0..1)
    """
    # Check distance criterion
    distance_extended = wrist_to_shoulder_dist > extension_threshold

    # Check angle criterion
    angle_extended = elbow_angle > angle_threshold

    is_extended = distance_extended or angle_extended

    # Calculate confidence based on how far past threshold
    if is_extended:
        # How much past the threshold are we?
        dist_margin = max(0, wrist_to_shoulder_dist - extension_threshold)
        angle_margin = max(0, elbow_angle - angle_threshold)

        # Normalize margins to 0-1 range
        # Distance margin: 0.5 shoulder-widths past = full confidence
        dist_confidence = min(1.0, dist_margin / 0.5)
        # Angle margin: 15 degrees past = full confidence
        angle_confidence = min(1.0, angle_margin / 15.0)

        # Take the max of the two confidence measures
        confidence = max(dist_confidence, angle_confidence)
        # Ensure minimum confidence of 0.6 if extended
        confidence = max(0.6, confidence)
    else:
        confidence = 0.0

    return is_extended, confidence


def is_wrist_in_air(
    wrist_height_offset: float,
    height_threshold: float
) -> Tuple[bool, float]:
    """
    Determine if wrist is "in the air" (at or above shoulder level).

    Remember: Y increases downward, so:
    - wrist_height_offset < 0 means wrist is ABOVE shoulder
    - wrist_height_offset > 0 means wrist is BELOW shoulder

    Args:
        wrist_height_offset: Vertical offset of wrist from shoulder (normalized)
                            Negative = above, Positive = below
        height_threshold: Maximum allowed offset (0 = must be at shoulder level)

    Returns:
        Tuple of (is_in_air: bool, confidence: float)
    """
    # Wrist is in air if its Y offset is at or below the threshold
    # (remember: lower offset = higher position)
    is_in_air = wrist_height_offset <= height_threshold

    if is_in_air:
        # Confidence based on how high the wrist is
        # Higher = more confident
        height_above = height_threshold - wrist_height_offset
        # 0.5 shoulder-widths above = full confidence
        confidence = min(1.0, 0.6 + (height_above / 0.5) * 0.4)
    else:
        confidence = 0.0

    return is_in_air, confidence
