from __future__ import annotations

import csv
import json
import statistics
from datetime import UTC, datetime
from pathlib import Path


def evaluate_punches(
    punch_payload: dict[str, object],
    input_video_path: Path,
    ground_truth_csv_path: Path,
    match_tolerance_seconds: float = 0.15,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    resolved_video_path = Path(input_video_path).expanduser().resolve()
    resolved_ground_truth_csv_path = Path(ground_truth_csv_path).expanduser().resolve()
    ground_truth_entries = _load_ground_truth_entries(
        csv_path=resolved_ground_truth_csv_path,
        input_video_path=resolved_video_path,
    )
    if not ground_truth_entries:
        raise ValueError(f"No ground-truth rows were found for video: {resolved_video_path}")

    predicted_entries = _load_predicted_entries(punch_payload)
    matches, unmatched_ground_truth, unmatched_predictions = _match_entries(
        ground_truth_entries=ground_truth_entries,
        predicted_entries=predicted_entries,
        tolerance_seconds=match_tolerance_seconds,
    )

    timing_errors = [abs(float(match["time_error_seconds"])) for match in matches]
    true_positive_count = len(matches)
    false_negative_count = len(unmatched_ground_truth)
    false_positive_count = len(unmatched_predictions)
    precision = _ratio(true_positive_count, true_positive_count + false_positive_count)
    recall = _ratio(true_positive_count, true_positive_count + false_negative_count)
    f1 = _ratio(2 * precision * recall, precision + recall) if precision and recall else 0.0

    match_rows = _build_match_rows(
        matches=matches,
        unmatched_ground_truth=unmatched_ground_truth,
        unmatched_predictions=unmatched_predictions,
        video_path=resolved_video_path,
    )
    evaluation_payload: dict[str, object] = {
        "schema_version": 1,
        "generated_at": datetime.now(tz=UTC).isoformat(),
        "task": "punch_evaluation",
        "video_path": str(resolved_video_path),
        "ground_truth_csv_path": str(resolved_ground_truth_csv_path),
        "match_tolerance_seconds": round(match_tolerance_seconds, 6),
        "summary": {
            "ground_truth_count": len(ground_truth_entries),
            "predicted_count": len(predicted_entries),
            "true_positive_count": true_positive_count,
            "false_positive_count": false_positive_count,
            "false_negative_count": false_negative_count,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
        },
        "timing_error_seconds": {
            "mean_absolute_error": round(statistics.mean(timing_errors), 6) if timing_errors else None,
            "median_absolute_error": round(statistics.median(timing_errors), 6) if timing_errors else None,
            "max_absolute_error": round(max(timing_errors), 6) if timing_errors else None,
        },
        "per_side": _build_per_side_metrics(
            ground_truth_entries=ground_truth_entries,
            predicted_entries=predicted_entries,
            matches=matches,
        ),
        "matched_punches": matches,
        "missed_punches": unmatched_ground_truth,
        "extra_punches": unmatched_predictions,
    }

    input_reference = punch_payload.get("input_reference")
    if isinstance(input_reference, dict):
        evaluation_payload["input_reference"] = input_reference

    return evaluation_payload, match_rows


def write_match_rows_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "status",
        "video_path",
        "ground_truth_time_seconds",
        "ground_truth_timestamp",
        "ground_truth_side",
        "ground_truth_note",
        "prediction_index",
        "prediction_time_seconds",
        "prediction_timestamp",
        "prediction_side",
        "prediction_confidence",
        "time_error_seconds",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _load_ground_truth_entries(csv_path: Path, input_video_path: Path) -> list[dict[str, object]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Ground-truth CSV does not exist: {csv_path}")

    entries: list[dict[str, object]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as file_handle:
        reader = csv.DictReader(file_handle)
        for row_index, row in enumerate(reader, start=2):
            video_path_value = (row.get("video_path") or "").strip()
            punch_time_value = (row.get("punch_time_seconds") or "").strip()
            if not video_path_value or not punch_time_value:
                continue
            if not _matches_video(video_path_value, input_video_path):
                continue

            try:
                punch_time_seconds = float(punch_time_value)
            except ValueError as exc:
                raise ValueError(f"Invalid punch_time_seconds at {csv_path}:{row_index}") from exc

            side = _normalize_side(row.get("side"))
            entries.append(
                {
                    "ground_truth_row": row_index,
                    "video_path": video_path_value,
                    "time_seconds": round(punch_time_seconds, 6),
                    "timestamp": _format_timestamp(punch_time_seconds),
                    "side": side,
                    "note": (row.get("note") or "").strip(),
                }
            )

    entries.sort(key=lambda entry: float(entry["time_seconds"]))
    return entries


def _load_predicted_entries(punch_payload: dict[str, object]) -> list[dict[str, object]]:
    punches = punch_payload.get("punches")
    if not isinstance(punches, list):
        raise ValueError("punch_payload must include a 'punches' list.")

    entries: list[dict[str, object]] = []
    for punch in punches:
        entries.append(
            {
                "index": int(punch["index"]),
                "time_seconds": round(float(punch["trigger_time_seconds"]), 6),
                "timestamp": str(punch["trigger_timestamp"]),
                "side": _normalize_side(punch.get("side")),
                "confidence": round(float(punch.get("confidence", 0.0)), 6),
            }
        )
    entries.sort(key=lambda entry: float(entry["time_seconds"]))
    return entries


def _match_entries(
    ground_truth_entries: list[dict[str, object]],
    predicted_entries: list[dict[str, object]],
    tolerance_seconds: float,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    unmatched_prediction_indexes = set(range(len(predicted_entries)))
    matches: list[dict[str, object]] = []
    unmatched_ground_truth: list[dict[str, object]] = []

    for ground_truth_entry in ground_truth_entries:
        candidates: list[tuple[int, float, int]] = []
        ground_truth_side = str(ground_truth_entry["side"])
        for predicted_index in sorted(unmatched_prediction_indexes):
            predicted_entry = predicted_entries[predicted_index]
            time_error_seconds = float(predicted_entry["time_seconds"]) - float(ground_truth_entry["time_seconds"])
            absolute_time_error = abs(time_error_seconds)
            if absolute_time_error > tolerance_seconds:
                continue

            predicted_side = str(predicted_entry["side"])
            if ground_truth_side and ground_truth_side == predicted_side:
                side_penalty = 0
            elif ground_truth_side:
                side_penalty = 1
            else:
                side_penalty = 0
            candidates.append((side_penalty, absolute_time_error, predicted_index))

        if not candidates:
            unmatched_ground_truth.append(ground_truth_entry)
            continue

        _, _, matched_prediction_index = min(candidates)
        unmatched_prediction_indexes.remove(matched_prediction_index)
        predicted_entry = predicted_entries[matched_prediction_index]
        matches.append(
            {
                "ground_truth_time_seconds": ground_truth_entry["time_seconds"],
                "ground_truth_timestamp": ground_truth_entry["timestamp"],
                "ground_truth_side": ground_truth_entry["side"],
                "ground_truth_note": ground_truth_entry["note"],
                "prediction_index": predicted_entry["index"],
                "prediction_time_seconds": predicted_entry["time_seconds"],
                "prediction_timestamp": predicted_entry["timestamp"],
                "prediction_side": predicted_entry["side"],
                "prediction_confidence": predicted_entry["confidence"],
                "time_error_seconds": round(
                    float(predicted_entry["time_seconds"]) - float(ground_truth_entry["time_seconds"]),
                    6,
                ),
            }
        )

    unmatched_predictions = [predicted_entries[index] for index in sorted(unmatched_prediction_indexes)]
    return matches, unmatched_ground_truth, unmatched_predictions


def _build_match_rows(
    matches: list[dict[str, object]],
    unmatched_ground_truth: list[dict[str, object]],
    unmatched_predictions: list[dict[str, object]],
    video_path: Path,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for match in matches:
        rows.append(
            {
                "status": "tp",
                "video_path": str(video_path),
                **match,
            }
        )
    for ground_truth_entry in unmatched_ground_truth:
        rows.append(
            {
                "status": "fn",
                "video_path": str(video_path),
                "ground_truth_time_seconds": ground_truth_entry["time_seconds"],
                "ground_truth_timestamp": ground_truth_entry["timestamp"],
                "ground_truth_side": ground_truth_entry["side"],
                "ground_truth_note": ground_truth_entry["note"],
                "prediction_index": "",
                "prediction_time_seconds": "",
                "prediction_timestamp": "",
                "prediction_side": "",
                "prediction_confidence": "",
                "time_error_seconds": "",
            }
        )
    for predicted_entry in unmatched_predictions:
        rows.append(
            {
                "status": "fp",
                "video_path": str(video_path),
                "ground_truth_time_seconds": "",
                "ground_truth_timestamp": "",
                "ground_truth_side": "",
                "ground_truth_note": "",
                "prediction_index": predicted_entry["index"],
                "prediction_time_seconds": predicted_entry["time_seconds"],
                "prediction_timestamp": predicted_entry["timestamp"],
                "prediction_side": predicted_entry["side"],
                "prediction_confidence": predicted_entry["confidence"],
                "time_error_seconds": "",
            }
        )
    return rows


def _build_per_side_metrics(
    ground_truth_entries: list[dict[str, object]],
    predicted_entries: list[dict[str, object]],
    matches: list[dict[str, object]],
) -> dict[str, dict[str, float | int]]:
    metrics: dict[str, dict[str, float | int]] = {}
    for side in ("left", "right", "both"):
        ground_truth_count = sum(1 for entry in ground_truth_entries if entry["side"] == side)
        predicted_count = sum(1 for entry in predicted_entries if entry["side"] == side)
        true_positive_count = sum(
            1
            for match in matches
            if match["ground_truth_side"] == side and match["prediction_side"] == side
        )
        false_negative_count = max(0, ground_truth_count - true_positive_count)
        false_positive_count = max(0, predicted_count - true_positive_count)
        precision = _ratio(true_positive_count, true_positive_count + false_positive_count)
        recall = _ratio(true_positive_count, true_positive_count + false_negative_count)
        f1 = _ratio(2 * precision * recall, precision + recall) if precision and recall else 0.0
        metrics[side] = {
            "ground_truth_count": ground_truth_count,
            "predicted_count": predicted_count,
            "true_positive_count": true_positive_count,
            "false_positive_count": false_positive_count,
            "false_negative_count": false_negative_count,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
        }
    return metrics


def _matches_video(video_path_value: str, input_video_path: Path) -> bool:
    candidate_path = Path(video_path_value).expanduser()
    if candidate_path.exists():
        try:
            return candidate_path.resolve() == input_video_path
        except OSError:
            pass
    return candidate_path.name == input_video_path.name or video_path_value == str(input_video_path)


def _normalize_side(value: object) -> str:
    normalized = str(value or "").strip().lower()
    if normalized in {"left", "right", "both"}:
        return normalized
    return ""


def _ratio(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return 0.0
    return numerator / denominator


def _format_timestamp(total_seconds: float) -> str:
    total_milliseconds = int(round(total_seconds * 1000))
    hours, remainder = divmod(total_milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, milliseconds = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"
