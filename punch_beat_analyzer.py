from __future__ import annotations

import re
from datetime import UTC, datetime

from config import PunchBeatConfig
from pose_detector import format_timestamp


_WINDOW_PATTERN = re.compile(
    r"^\s*(?P<start>\d+(?:\.\d+)?)\s*-\s*(?P<end>\d+(?:\.\d+)?)\s*$"
)


def parse_comparison_windows(
    raw_windows: list[str] | None,
    duration_seconds: float,
) -> list[dict[str, object]]:
    normalized_duration_seconds = round(float(duration_seconds), 6)
    if normalized_duration_seconds <= 0:
        raise ValueError("Comparison windows require a video duration greater than zero.")

    if not raw_windows:
        return [
            _build_window_payload(
                index=1,
                start_time_seconds=0.0,
                end_time_seconds=normalized_duration_seconds,
            )
        ]

    parsed_windows: list[tuple[float, float]] = []
    for raw_window in raw_windows:
        match = _WINDOW_PATTERN.match(raw_window)
        if match is None:
            raise ValueError(f"Invalid window format: {raw_window}. Expected START-END in seconds.")

        start_time_seconds = float(match.group("start"))
        end_time_seconds = float(match.group("end"))
        if start_time_seconds < 0:
            raise ValueError(f"Window start must be non-negative: {raw_window}")
        if end_time_seconds <= start_time_seconds:
            raise ValueError(f"Window end must be greater than start: {raw_window}")
        if end_time_seconds > normalized_duration_seconds + 1e-6:
            raise ValueError(
                f"Window end {end_time_seconds:.6f}s exceeds video duration {normalized_duration_seconds:.6f}s."
            )
        parsed_windows.append((start_time_seconds, end_time_seconds))

    parsed_windows.sort(key=lambda item: item[0])
    merged_windows: list[tuple[float, float]] = []
    for start_time_seconds, end_time_seconds in parsed_windows:
        if not merged_windows:
            merged_windows.append((start_time_seconds, end_time_seconds))
            continue

        previous_start_time_seconds, previous_end_time_seconds = merged_windows[-1]
        if start_time_seconds <= previous_end_time_seconds + 1e-6:
            merged_windows[-1] = (
                previous_start_time_seconds,
                max(previous_end_time_seconds, end_time_seconds),
            )
            continue
        merged_windows.append((start_time_seconds, end_time_seconds))

    return [
        _build_window_payload(index=index, start_time_seconds=start_time_seconds, end_time_seconds=end_time_seconds)
        for index, (start_time_seconds, end_time_seconds) in enumerate(merged_windows, start=1)
    ]


def analyze_punch_beat_alignment(
    beat_payload: dict[str, object],
    punch_payload: dict[str, object],
    windows: list[dict[str, object]],
    config: PunchBeatConfig,
) -> dict[str, object]:
    beats = _extract_beats(beat_payload)
    punches = _extract_punches(punch_payload)
    comparisons: list[dict[str, object]] = []
    window_results: list[dict[str, object]] = []

    total_perfect_count = 0
    total_good_count = 0
    total_miss_count = 0
    total_punch_count = 0

    for window in windows:
        start_time_seconds = float(window["start_time_seconds"])
        end_time_seconds = float(window["end_time_seconds"])
        window_beats = [
            beat
            for beat in beats
            if start_time_seconds <= float(beat["time_seconds"]) <= end_time_seconds
        ]
        window_punches = [
            punch
            for punch in punches
            if start_time_seconds <= float(punch["trigger_time_seconds"]) <= end_time_seconds
        ]

        window_comparisons, matched_beat_count = _match_window_punches_to_beats(
            window_punches=window_punches,
            window_beats=window_beats,
            window_index=int(window["index"]),
            config=config,
        )
        perfect_count = sum(1 for comparison in window_comparisons if comparison["score_label"] == "perfect")
        good_count = sum(1 for comparison in window_comparisons if comparison["score_label"] == "good")
        miss_count = sum(1 for comparison in window_comparisons if comparison["score_label"] == "miss")
        comparisons.extend(window_comparisons)

        total_punch_count += len(window_punches)
        total_perfect_count += perfect_count
        total_good_count += good_count
        total_miss_count += miss_count
        scored_hit_count = perfect_count + good_count
        window_results.append(
            {
                "index": int(window["index"]),
                "start_time_seconds": round(start_time_seconds, 6),
                "start_timestamp": str(window["start_timestamp"]),
                "end_time_seconds": round(end_time_seconds, 6),
                "end_timestamp": str(window["end_timestamp"]),
                "duration_seconds": round(float(window["duration_seconds"]), 6),
                "summary": {
                    "perfect_count": perfect_count,
                    "good_count": good_count,
                    "miss_count": miss_count,
                    "total_punch_count": len(window_punches),
                    "scored_hit_count": scored_hit_count,
                    "score_fraction": _score_fraction(scored_hit_count, len(window_punches)),
                    "score_ratio": _score_ratio(scored_hit_count, len(window_punches)),
                    "beat_count": len(window_beats),
                    "matched_beat_count": matched_beat_count,
                    "unmatched_beat_count": len(window_beats) - matched_beat_count,
                },
                "comparisons": window_comparisons,
            }
        )

    scored_hit_count = total_perfect_count + total_good_count
    summary = {
        "perfect_count": total_perfect_count,
        "good_count": total_good_count,
        "miss_count": total_miss_count,
        "total_punch_count": total_punch_count,
        "scored_hit_count": scored_hit_count,
        "final_score_fraction": _score_fraction(scored_hit_count, total_punch_count),
        "final_score_ratio": _score_ratio(scored_hit_count, total_punch_count),
        "window_count": len(window_results),
    }

    result: dict[str, object] = {
        "schema_version": 1,
        "generated_at": _utc_now(),
        "task": "punch_beat_alignment",
        "thresholds": config.to_dict(),
        "summary": summary,
        "windows": window_results,
        "comparisons": comparisons,
    }
    input_reference = punch_payload.get("input_reference")
    if isinstance(input_reference, dict):
        result["input_reference"] = dict(input_reference)
    return result


def _extract_beats(beat_payload: dict[str, object]) -> list[dict[str, object]]:
    beats = beat_payload.get("beats")
    if not isinstance(beats, list):
        raise ValueError("beat_payload must include a 'beats' list.")

    extracted: list[dict[str, object]] = []
    for index, beat in enumerate(beats, start=1):
        extracted.append(
            {
                "index": int(beat.get("index", index)),
                "time_seconds": round(float(beat["time_seconds"]), 6),
                "timestamp": str(beat["timestamp"]),
            }
        )
    extracted.sort(key=lambda beat: float(beat["time_seconds"]))
    return extracted


def _extract_punches(punch_payload: dict[str, object]) -> list[dict[str, object]]:
    punches = punch_payload.get("punches")
    if not isinstance(punches, list):
        raise ValueError("punch_payload must include a 'punches' list.")

    extracted: list[dict[str, object]] = []
    for punch in punches:
        extracted.append(
            {
                "index": int(punch["index"]),
                "side": str(punch["side"]),
                "trigger_time_seconds": round(float(punch["trigger_time_seconds"]), 6),
                "trigger_timestamp": str(punch["trigger_timestamp"]),
            }
        )
    extracted.sort(key=lambda punch: float(punch["trigger_time_seconds"]))
    return extracted


def _match_window_punches_to_beats(
    window_punches: list[dict[str, object]],
    window_beats: list[dict[str, object]],
    window_index: int,
    config: PunchBeatConfig,
) -> tuple[list[dict[str, object]], int]:
    punch_count = len(window_punches)
    beat_count = len(window_beats)
    if punch_count == 0:
        return [], 0
    if beat_count == 0:
        return [
            _build_miss_comparison(punch=punch, window_index=window_index)
            for punch in window_punches
        ], 0

    dp: list[list[tuple[int, int, float]]] = [
        [(0, 0, 0.0) for _ in range(beat_count + 1)]
        for _ in range(punch_count + 1)
    ]
    choices: list[list[str]] = [
        ["done" for _ in range(beat_count + 1)]
        for _ in range(punch_count + 1)
    ]

    for punch_idx in range(punch_count, -1, -1):
        for beat_idx in range(beat_count, -1, -1):
            if punch_idx == punch_count and beat_idx == beat_count:
                dp[punch_idx][beat_idx] = (0, 0, 0.0)
                choices[punch_idx][beat_idx] = "done"
                continue
            if punch_idx == punch_count:
                dp[punch_idx][beat_idx] = dp[punch_idx][beat_idx + 1]
                choices[punch_idx][beat_idx] = "skip_beat"
                continue
            if beat_idx == beat_count:
                dp[punch_idx][beat_idx] = dp[punch_idx + 1][beat_idx]
                choices[punch_idx][beat_idx] = "skip_punch"
                continue

            best_metrics = dp[punch_idx + 1][beat_idx]
            best_choice = "skip_punch"

            skip_beat_metrics = dp[punch_idx][beat_idx + 1]
            if _is_better_match_metrics(skip_beat_metrics, best_metrics):
                best_metrics = skip_beat_metrics
                best_choice = "skip_beat"

            punch_time_seconds = float(window_punches[punch_idx]["trigger_time_seconds"])
            beat_time_seconds = float(window_beats[beat_idx]["time_seconds"])
            delta_seconds = abs(beat_time_seconds - punch_time_seconds)
            if delta_seconds <= config.good_window_seconds:
                downstream_matched_count, downstream_perfect_count, downstream_total_delta = dp[punch_idx + 1][beat_idx + 1]
                match_metrics = (
                    downstream_matched_count + 1,
                    downstream_perfect_count + (1 if delta_seconds <= config.perfect_window_seconds else 0),
                    downstream_total_delta + delta_seconds,
                )
                if _is_better_match_metrics(match_metrics, best_metrics):
                    best_metrics = match_metrics
                    best_choice = "match"

            dp[punch_idx][beat_idx] = best_metrics
            choices[punch_idx][beat_idx] = best_choice

    matched_beats_by_punch_index: dict[int, int] = {}
    punch_idx = 0
    beat_idx = 0
    while punch_idx < punch_count or beat_idx < beat_count:
        choice = choices[punch_idx][beat_idx]
        if choice == "match":
            matched_beats_by_punch_index[punch_idx] = beat_idx
            punch_idx += 1
            beat_idx += 1
            continue
        if choice == "skip_punch":
            punch_idx += 1
            continue
        if choice == "skip_beat":
            beat_idx += 1
            continue
        break

    comparisons: list[dict[str, object]] = []
    for local_punch_index, punch in enumerate(window_punches):
        matched_beat_index = matched_beats_by_punch_index.get(local_punch_index)
        if matched_beat_index is None:
            comparisons.append(_build_miss_comparison(punch=punch, window_index=window_index))
            continue

        beat = window_beats[matched_beat_index]
        delta_seconds = abs(float(beat["time_seconds"]) - float(punch["trigger_time_seconds"]))
        comparisons.append(
            {
                "window_index": window_index,
                "punch_index": int(punch["index"]),
                "punch_side": str(punch["side"]),
                "punch_time_seconds": round(float(punch["trigger_time_seconds"]), 6),
                "punch_timestamp": str(punch["trigger_timestamp"]),
                "matched_beat_index": int(beat["index"]),
                "matched_beat_time_seconds": round(float(beat["time_seconds"]), 6),
                "matched_beat_timestamp": str(beat["timestamp"]),
                "delta_seconds": round(delta_seconds, 6),
                "score_label": (
                    "perfect" if delta_seconds <= config.perfect_window_seconds else "good"
                ),
            }
        )

    return comparisons, len(matched_beats_by_punch_index)


def _build_miss_comparison(
    punch: dict[str, object],
    window_index: int,
) -> dict[str, object]:
    return {
        "window_index": window_index,
        "punch_index": int(punch["index"]),
        "punch_side": str(punch["side"]),
        "punch_time_seconds": round(float(punch["trigger_time_seconds"]), 6),
        "punch_timestamp": str(punch["trigger_timestamp"]),
        "matched_beat_index": None,
        "matched_beat_time_seconds": None,
        "matched_beat_timestamp": None,
        "delta_seconds": None,
        "score_label": "miss",
    }


def _is_better_match_metrics(
    candidate: tuple[int, int, float],
    current: tuple[int, int, float],
) -> bool:
    candidate_matched_count, candidate_perfect_count, candidate_total_delta = candidate
    current_matched_count, current_perfect_count, current_total_delta = current
    if candidate_matched_count != current_matched_count:
        return candidate_matched_count > current_matched_count
    if candidate_perfect_count != current_perfect_count:
        return candidate_perfect_count > current_perfect_count
    if abs(candidate_total_delta - current_total_delta) > 1e-9:
        return candidate_total_delta < current_total_delta
    return False


def _build_window_payload(
    index: int,
    start_time_seconds: float,
    end_time_seconds: float,
) -> dict[str, object]:
    return {
        "index": index,
        "start_time_seconds": round(start_time_seconds, 6),
        "start_timestamp": format_timestamp(start_time_seconds),
        "end_time_seconds": round(end_time_seconds, 6),
        "end_timestamp": format_timestamp(end_time_seconds),
        "duration_seconds": round(end_time_seconds - start_time_seconds, 6),
    }


def _score_fraction(numerator: int, denominator: int) -> str:
    return f"{numerator}/{denominator}"


def _score_ratio(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return round(numerator / denominator, 6)


def _utc_now() -> str:
    return datetime.now(tz=UTC).isoformat()
