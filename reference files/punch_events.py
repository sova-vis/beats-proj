"""
Consolidate punch frames into event-level objects (one per segment).

Segments are runs of consecutive or nearby PUNCH frames; one representative
frame per segment is chosen (highest confidence, tie-break by extension).
Segments are merged if too close; then min spacing between events is enforced.
"""

from typing import List

from .analyzer import FrameData
from .config import MoveLabel


def _extension_score(details: dict) -> float:
    """Max of left/right extension_confidence from classification_details."""
    la = details.get("left_arm") or {}
    ra = details.get("right_arm") or {}
    le = la.get("extension_confidence")
    re = ra.get("extension_confidence")
    if le is not None and re is not None:
        return max(float(le), float(re))
    if le is not None:
        return float(le)
    if re is not None:
        return float(re)
    return 0.0


def _pick_representative(segment: List[FrameData]) -> tuple[FrameData, str]:
    """Pick one frame from segment: max confidence, tie-break by extension. Returns (frame, selection_reason)."""
    if not segment:
        raise ValueError("empty segment")
    if len(segment) == 1:
        return segment[0], "only_frame"
    best = segment[0]
    best_ext = _extension_score(best.classification_details or {})
    reason = "highest_confidence"
    for f in segment[1:]:
        ext = _extension_score(f.classification_details or {})
        if f.confidence > best.confidence:
            best = f
            best_ext = ext
            reason = "highest_confidence"
        elif f.confidence == best.confidence and ext > best_ext:
            best = f
            best_ext = ext
            reason = "highest_confidence_and_extension"
    return best, reason


def build_consolidated_punch_events(
    frames: List[FrameData],
    gap_threshold_s: float,
    merge_gap_s: float,
    min_spacing_s: float,
) -> List[dict]:
    """
    Build consolidated punch events from frame list.

    - Segment: consecutive/nearby PUNCH frames from live pose only (break on non-PUNCH, temporal_fill, or gap > gap_threshold_s).
    - One representative frame per segment (highest confidence; tie-break by extension).
    - Merge segments separated by < merge_gap_s.
    - Enforce min_spacing_s between consecutive events (keep higher-confidence when too close).

    Returns list of event dicts with: event_id, timestamp, frame_idx, confidence, side,
    segment_start_time, segment_end_time, segment_frame_count, segment_times,
    segment_frame_numbers, selection_reason.
    """
    segments: List[List[FrameData]] = []
    current: List[FrameData] = []
    prev_ts: float | None = None

    for f in frames:
        # Only live PUNCH frames form segments; exclude temporal_fill to avoid events from filled pose
        is_live_punch = (
            f.move == MoveLabel.PUNCH
            and not (f.classification_details or {}).get("temporal_fill")
        )
        if not is_live_punch:
            if current:
                segments.append(current)
                current = []
            prev_ts = None
            continue
        ts = f.timestamp
        if current:
            gap = ts - prev_ts if prev_ts is not None else 0.0
            if gap > gap_threshold_s:
                segments.append(current)
                current = [f]
            else:
                current.append(f)
        else:
            current = [f]
        prev_ts = ts

    if current:
        segments.append(current)

    # Merge segments: if gap between end of A and start of B < merge_gap_s, merge
    merged: List[List[FrameData]] = []
    for seg in segments:
        if not seg:
            continue
        if merged:
            last = merged[-1]
            gap = seg[0].timestamp - last[-1].timestamp
            if gap < merge_gap_s:
                merged[-1] = last + seg
                continue
        merged.append(seg)

    # One event per merged segment (representative frame + segment timestamps for scorer)
    events: List[dict] = []
    for seg in merged:
        rep, reason = _pick_representative(seg)
        start_ts = seg[0].timestamp
        end_ts = seg[-1].timestamp
        events.append({
            "event_id": len(events),
            "timestamp": round(rep.timestamp, 3),
            "frame_idx": rep.frame_number,
            "confidence": round(rep.confidence, 3),
            "side": None,
            "segment_start_time": round(start_ts, 3),
            "segment_end_time": round(end_ts, 3),
            "segment_frame_count": len(seg),
            "segment_times": [round(f.timestamp, 3) for f in seg],
            "segment_frame_numbers": [f.frame_number for f in seg],
            "selection_reason": reason,
        })

    # Min spacing: if event[i] - event[i-1] < min_spacing_s, keep higher-confidence (or first)
    if min_spacing_s <= 0 or not events:
        return events

    out: List[dict] = [events[0]]
    for ev in events[1:]:
        last_ts = out[-1]["timestamp"]
        if ev["timestamp"] - last_ts >= min_spacing_s:
            ev["event_id"] = len(out)
            out.append(ev)
        else:
            if ev["confidence"] > out[-1]["confidence"]:
                out[-1] = ev
                out[-1]["event_id"] = len(out) - 1

    for i, ev in enumerate(out):
        ev["event_id"] = i
    return out
