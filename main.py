from __future__ import annotations

import argparse
import re
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from beat_detector import detect_beats, estimate_bpm
from config import (
    AppConfig,
    DETECTOR_CONFIG_FAST,
    DETECTOR_CONFIG_NORMAL,
    DETECTOR_CONFIG_SLOW,
    DETECTOR_PRESET_FAST,
    DETECTOR_PRESET_NORMAL,
    DETECTOR_PRESET_SLOW,
    DETECTOR_PRESET_VALUES,
    SUPPORTED_VIDEO_EXTENSIONS,
    build_app_config,
    get_detector_config_for_bpm,
)
from file_processor import collect_input_files, prepare_media, resolve_prepared_media, write_json, write_jsonl
from pipeline_service import run_punch_beat_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Process media files for beat detection, pose detection, or annotation.",
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="One or more media files or directories containing audio/video files.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Custom directory for generated metadata, extracted audio, and beat JSON files.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="When an input is a directory, scan subdirectories as well.",
    )
    parser.add_argument(
        "--task",
        choices=("beat", "pose", "annotate", "punch-beat"),
        default="beat",
        help="Select which pipeline to run. Defaults to beat.",
    )
    parser.add_argument(
        "--min-beat-gap",
        type=float,
        default=None,
        help="Override the minimum time gap between detected beats in seconds.",
    )
    parser.add_argument(
        "--threshold-offset",
        type=float,
        default=None,
        help="Override the adaptive threshold offset used to suppress weak peaks.",
    )
    parser.add_argument(
        "--detector-preset",
        choices=DETECTOR_PRESET_VALUES,
        default=None,
        help="Force beat detector preset instead of BPM-based selection.",
    )
    parser.add_argument(
        "--pose-model-path",
        type=Path,
        default=None,
        help="Path to the MediaPipe pose landmarker .task model file.",
    )
    parser.add_argument(
        "--export-punch-frames",
        action="store_true",
        help="When running pose detection, export debug images for detected punch frames.",
    )
    parser.add_argument(
        "--export-punch-debug",
        action="store_true",
        help="When running pose detection, export annotated punch images, short clips, and a CSV manifest.",
    )
    parser.add_argument(
        "--punch-frame-mode",
        choices=("start", "trigger", "peak", "end", "all"),
        default="trigger",
        help="Which punch frame(s) to export when punch debug export is enabled.",
    )
    parser.add_argument(
        "--punch-clip-padding-seconds",
        type=float,
        default=0.60,
        help="Extra seconds to include before and after each punch clip when --export-punch-debug is enabled.",
    )
    parser.add_argument(
        "--punch-ground-truth-csv",
        type=Path,
        default=None,
        help="Optional CSV file with ground-truth punch times for evaluation.",
    )
    parser.add_argument(
        "--punch-match-tolerance-seconds",
        type=float,
        default=0.15,
        help="Maximum time difference allowed when matching predicted punches to ground truth.",
    )
    parser.add_argument(
        "--window",
        action="append",
        default=None,
        help="Comparison window in START-END seconds format. Repeat to compare multiple windows.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    app_config = build_app_config(args.output_root.resolve() if args.output_root else None)
    detector_updates: dict[str, float] = {}
    if args.min_beat_gap is not None:
        detector_updates["min_beat_separation_seconds"] = args.min_beat_gap
    if args.threshold_offset is not None:
        detector_updates["local_threshold_offset"] = args.threshold_offset
    if detector_updates:
        app_config = replace(app_config, detector=replace(app_config.detector, **detector_updates))

    input_files = collect_input_files(args.inputs, recursive=args.recursive)
    if args.task == "pose":
        run_summary = _run_pose_detection(args=args, input_files=input_files, app_config=app_config)
    elif args.task == "annotate":
        run_summary = _run_annotation(args=args, input_files=input_files, app_config=app_config)
    elif args.task == "punch-beat":
        run_summary = _run_punch_beat(args=args, input_files=input_files, app_config=app_config)
    else:
        run_summary = _run_beat_detection(args=args, input_files=input_files, app_config=app_config)

    write_json(app_config.output_root / "run_summary.json", run_summary)
    print(f"Summary saved to {app_config.output_root / 'run_summary.json'}")


def _run_beat_detection(args: argparse.Namespace, input_files: list[Path], app_config: AppConfig) -> dict[str, object]:
    run_results: list[dict[str, object]] = []
    errors: list[dict[str, str]] = []
    total_beats = 0

    for input_file in input_files:
        try:
            prepared_media = prepare_media(input_file, app_config)
            if prepared_media.normalized_audio_path is None:
                raise RuntimeError("Normalized audio extraction was not produced for beat detection.")

            estimated_bpm_for_preset = None
            if args.detector_preset == DETECTOR_PRESET_SLOW:
                detector_config, preset = DETECTOR_CONFIG_SLOW, DETECTOR_PRESET_SLOW
            elif args.detector_preset == DETECTOR_PRESET_FAST:
                detector_config, preset = DETECTOR_CONFIG_FAST, DETECTOR_PRESET_FAST
            elif args.detector_preset == DETECTOR_PRESET_NORMAL:
                detector_config, preset = DETECTOR_CONFIG_NORMAL, DETECTOR_PRESET_NORMAL
            else:
                estimated_bpm_for_preset = estimate_bpm(prepared_media.normalized_audio_path, app_config.detector)
                detector_config, preset = get_detector_config_for_bpm(estimated_bpm_for_preset)

            if args.min_beat_gap is not None:
                detector_config = replace(detector_config, min_beat_separation_seconds=float(args.min_beat_gap))
            if args.threshold_offset is not None:
                detector_config = replace(detector_config, local_threshold_offset=float(args.threshold_offset))

            beat_payload = detect_beats(prepared_media.normalized_audio_path, detector_config)
            beat_payload.setdefault("diagnostics", {})
            beat_payload["diagnostics"]["estimated_bpm_for_preset"] = (
                round(float(estimated_bpm_for_preset), 3) if estimated_bpm_for_preset is not None else None
            )
            beat_payload["diagnostics"]["preset"] = preset
            beat_payload["input_reference"] = {
                "source_id": prepared_media.source_id,
                "source_kind": prepared_media.source_kind,
                "original_input_path": str(prepared_media.input_path),
                "metadata_json_path": str(prepared_media.metadata_json_path),
            }
            beat_payload["generated_at"] = datetime.now(tz=UTC).isoformat()
            write_json(prepared_media.beats_json_path, beat_payload)

            beat_count = int(beat_payload["summary"]["beat_count"])
            total_beats += beat_count
            run_results.append(
                {
                    "source_id": prepared_media.source_id,
                    "input_file": str(prepared_media.input_path),
                    "metadata_json_path": str(prepared_media.metadata_json_path),
                    "beats_json_path": str(prepared_media.beats_json_path),
                    "beat_count": beat_count,
                }
            )
            print(
                f"[OK] {prepared_media.input_path.name} -> beats={beat_count}, "
                f"metadata={prepared_media.metadata_json_path.name}, "
                f"beats_json={prepared_media.beats_json_path.name}"
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(
                {
                    "input_file": str(input_file),
                    "error": str(exc),
                }
            )
            print(f"[ERROR] {input_file.name} -> {exc}")

    print(f"Processed {len(run_results)} file(s). Total detected beats: {total_beats}.")
    return {
        "generated_at": datetime.now(tz=UTC).isoformat(),
        "task": "beat",
        "processed_file_count": len(run_results),
        "total_detected_beats": total_beats,
        "results": run_results,
        "errors": errors,
    }


def _run_pose_detection(args: argparse.Namespace, input_files: list[Path], app_config: AppConfig) -> dict[str, object]:
    from pose_detector import PoseDetectionConfig, detect_video_pose
    from pose_debug_exporter import export_punch_debug_assets, export_punch_frames
    from punch_evaluator import evaluate_punches, write_match_rows_csv
    from punch_logic import PunchLogicConfig, detect_punches

    run_results: list[dict[str, object]] = []
    errors: list[dict[str, str]] = []
    total_frames_with_pose = 0
    total_detected_punches = 0
    total_exported_punch_frames = 0
    total_exported_punch_clips = 0
    evaluated_file_count = 0
    pose_model_path = args.pose_model_path.resolve() if args.pose_model_path else app_config.default_pose_model_path
    ground_truth_csv_path = (
        args.punch_ground_truth_csv.expanduser().resolve() if args.punch_ground_truth_csv else None
    )
    pose_config = PoseDetectionConfig(model_asset_path=pose_model_path)
    punch_config = PunchLogicConfig()

    for input_file in input_files:
        if input_file.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
            message = f"Pose detection only supports video inputs. Unsupported file: {input_file}"
            errors.append({"input_file": str(input_file), "error": message})
            print(f"[ERROR] {input_file.name} -> {message}")
            continue

        try:
            prepared_media = prepare_media(input_file, app_config, extract_normalized_audio=False)
            input_reference = {
                "source_id": prepared_media.source_id,
                "source_kind": prepared_media.source_kind,
                "original_input_path": str(prepared_media.input_path),
                "metadata_json_path": str(prepared_media.metadata_json_path),
                "pose_summary_json_path": str(prepared_media.pose_summary_json_path),
                "pose_frames_jsonl_path": str(prepared_media.pose_frames_jsonl_path),
                "pose_punches_json_path": str(prepared_media.pose_punches_json_path),
                "pose_punch_states_jsonl_path": str(prepared_media.pose_punch_states_jsonl_path),
                "pose_punch_frames_dir": str(prepared_media.pose_punch_frames_dir),
                "pose_eval_json_path": str(prepared_media.pose_eval_json_path),
                "pose_eval_matches_csv_path": str(prepared_media.pose_eval_matches_csv_path),
            }

            pose_payload = detect_video_pose(prepared_media.input_path, pose_config)
            pose_payload["input_reference"] = input_reference
            punch_payload = detect_punches(pose_payload, punch_config)

            pose_summary_payload = {key: value for key, value in pose_payload.items() if key != "frames"}
            punch_summary_payload = {key: value for key, value in punch_payload.items() if key != "frame_states"}
            write_json(prepared_media.pose_summary_json_path, pose_summary_payload)
            write_jsonl(prepared_media.pose_frames_jsonl_path, pose_payload["frames"])
            write_json(prepared_media.pose_punches_json_path, punch_summary_payload)
            write_jsonl(prepared_media.pose_punch_states_jsonl_path, punch_payload["frame_states"])

            punch_frame_export: dict[str, object] | None = None
            punch_debug_export: dict[str, object] | None = None
            punch_evaluation: dict[str, object] | None = None
            if args.export_punch_debug:
                punch_debug_export = export_punch_debug_assets(
                    video_path=prepared_media.input_path,
                    punch_payload=punch_payload,
                    output_dir=prepared_media.pose_punch_frames_dir,
                    frame_mode=args.punch_frame_mode,
                    clip_padding_seconds=args.punch_clip_padding_seconds,
                    ffmpeg_binary=app_config.ffmpeg_binary,
                )
                punch_frame_export = punch_debug_export
            elif args.export_punch_frames:
                punch_frame_export = export_punch_frames(
                    video_path=prepared_media.input_path,
                    punch_payload=punch_payload,
                    output_dir=prepared_media.pose_punch_frames_dir,
                    frame_mode=args.punch_frame_mode,
                )

            if ground_truth_csv_path is not None:
                punch_evaluation, match_rows = evaluate_punches(
                    punch_payload=punch_payload,
                    input_video_path=prepared_media.input_path,
                    ground_truth_csv_path=ground_truth_csv_path,
                    match_tolerance_seconds=args.punch_match_tolerance_seconds,
                )
                write_json(prepared_media.pose_eval_json_path, punch_evaluation)
                write_match_rows_csv(prepared_media.pose_eval_matches_csv_path, match_rows)

            frames_with_pose = int(pose_payload["summary"]["frames_with_pose"])
            punch_count = int(punch_payload["summary"]["punch_count"])
            exported_punch_frame_count = (
                int(punch_frame_export["exported_image_count"]) if punch_frame_export is not None else 0
            )
            exported_punch_clip_count = (
                int(punch_debug_export["exported_clip_count"]) if punch_debug_export is not None else 0
            )
            total_frames_with_pose += frames_with_pose
            total_detected_punches += punch_count
            total_exported_punch_frames += exported_punch_frame_count
            total_exported_punch_clips += exported_punch_clip_count
            if punch_evaluation is not None:
                evaluated_file_count += 1
            run_results.append(
                {
                    "source_id": prepared_media.source_id,
                    "input_file": str(prepared_media.input_path),
                    "metadata_json_path": str(prepared_media.metadata_json_path),
                    "pose_summary_json_path": str(prepared_media.pose_summary_json_path),
                    "pose_frames_jsonl_path": str(prepared_media.pose_frames_jsonl_path),
                    "pose_punches_json_path": str(prepared_media.pose_punches_json_path),
                    "pose_punch_states_jsonl_path": str(prepared_media.pose_punch_states_jsonl_path),
                    "pose_punch_frames_dir": str(prepared_media.pose_punch_frames_dir),
                    "pose_eval_json_path": str(prepared_media.pose_eval_json_path),
                    "pose_eval_matches_csv_path": str(prepared_media.pose_eval_matches_csv_path),
                    "processed_frame_count": int(pose_payload["summary"]["processed_frame_count"]),
                    "frames_with_pose": frames_with_pose,
                    "punch_count": punch_count,
                    "exported_punch_frame_count": exported_punch_frame_count,
                    "exported_punch_clip_count": exported_punch_clip_count,
                }
            )
            if punch_frame_export is not None:
                run_results[-1]["punch_frame_export"] = punch_frame_export
            if punch_debug_export is not None:
                run_results[-1]["punch_debug_export"] = punch_debug_export
            if punch_evaluation is not None:
                run_results[-1]["punch_evaluation"] = punch_evaluation
            print(
                f"[OK] {prepared_media.input_path.name} -> frames_with_pose={frames_with_pose}, "
                f"punches={punch_count}, "
                f"metadata={prepared_media.metadata_json_path.name}, "
                f"pose_summary={prepared_media.pose_summary_json_path.name}, "
                f"pose_frames={prepared_media.pose_frames_jsonl_path.name}, "
                f"pose_punches={prepared_media.pose_punches_json_path.name}, "
                f"pose_punch_states={prepared_media.pose_punch_states_jsonl_path.name}, "
                f"pose_punch_frames_dir={prepared_media.pose_punch_frames_dir.name}, "
                f"exported_punch_frames={exported_punch_frame_count}, "
                f"exported_punch_clips={exported_punch_clip_count}, "
                f"evaluated={punch_evaluation is not None}"
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(
                {
                    "input_file": str(input_file),
                    "error": str(exc),
                }
            )
            print(f"[ERROR] {input_file.name} -> {exc}")

    print(
        f"Processed {len(run_results)} file(s). Total frames with pose: {total_frames_with_pose}. "
        f"Total detected punches: {total_detected_punches}."
    )
    return {
        "generated_at": datetime.now(tz=UTC).isoformat(),
        "task": "pose",
        "processed_file_count": len(run_results),
        "total_frames_with_pose": total_frames_with_pose,
        "total_detected_punches": total_detected_punches,
        "total_exported_punch_frames": total_exported_punch_frames,
        "total_exported_punch_clips": total_exported_punch_clips,
        "evaluated_file_count": evaluated_file_count,
        "pose_model_path": str(pose_model_path),
        "export_punch_frames": bool(args.export_punch_frames or args.export_punch_debug),
        "export_punch_debug": bool(args.export_punch_debug),
        "punch_frame_mode": args.punch_frame_mode if (args.export_punch_frames or args.export_punch_debug) else None,
        "punch_clip_padding_seconds": (
            args.punch_clip_padding_seconds if args.export_punch_debug else None
        ),
        "punch_ground_truth_csv": str(ground_truth_csv_path) if ground_truth_csv_path else None,
        "punch_match_tolerance_seconds": (
            args.punch_match_tolerance_seconds if ground_truth_csv_path is not None else None
        ),
        "punch_logic_config": punch_config.to_dict(),
        "results": run_results,
        "errors": errors,
    }


def _run_annotation(args: argparse.Namespace, input_files: list[Path], app_config: AppConfig) -> dict[str, object]:
    from pose_annotator import render_annotated_video

    run_results: list[dict[str, object]] = []
    errors: list[dict[str, str]] = []
    total_annotated_videos = 0
    total_rendered_frames = 0

    for input_file in input_files:
        if input_file.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
            message = f"Annotation only supports video inputs. Unsupported file: {input_file}"
            errors.append({"input_file": str(input_file), "error": message})
            print(f"[ERROR] {input_file.name} -> {message}")
            continue

        try:
            prepared_media = resolve_prepared_media(input_file, app_config)
            missing_paths = [
                str(path)
                for path in (
                    prepared_media.beats_json_path,
                    prepared_media.pose_frames_jsonl_path,
                    prepared_media.pose_punches_json_path,
                )
                if not path.exists()
            ]
            if missing_paths:
                raise FileNotFoundError(
                    "Annotation requires prior beat and pose runs. Missing generated files: "
                    + ", ".join(missing_paths)
                )

            annotation_result = render_annotated_video(
                video_path=prepared_media.input_path,
                beat_json_path=prepared_media.beats_json_path,
                pose_frames_jsonl_path=prepared_media.pose_frames_jsonl_path,
                punch_json_path=prepared_media.pose_punches_json_path,
                output_path=prepared_media.pose_annotated_video_path,
                ffmpeg_binary=app_config.ffmpeg_binary,
            )

            rendered_frame_count = int(annotation_result["rendered_frame_count"])
            total_annotated_videos += 1
            total_rendered_frames += rendered_frame_count
            run_results.append(
                {
                    "source_id": prepared_media.source_id,
                    "input_file": str(prepared_media.input_path),
                    "beats_json_path": str(prepared_media.beats_json_path),
                    "pose_frames_jsonl_path": str(prepared_media.pose_frames_jsonl_path),
                    "pose_punches_json_path": str(prepared_media.pose_punches_json_path),
                    "annotated_video_path": str(prepared_media.pose_annotated_video_path),
                    "rendered_frame_count": rendered_frame_count,
                    "output_width": int(annotation_result["output_width"]),
                    "output_height": int(annotation_result["output_height"]),
                    "output_fps": float(annotation_result["output_fps"]),
                    "audio_mux_succeeded": bool(annotation_result["audio_mux_succeeded"]),
                }
            )
            print(
                f"[OK] {prepared_media.input_path.name} -> rendered_frames={rendered_frame_count}, "
                f"annotated_video={prepared_media.pose_annotated_video_path.name}"
            )
        except Exception as exc:  # noqa: BLE001
            errors.append({"input_file": str(input_file), "error": str(exc)})
            print(f"[ERROR] {input_file.name} -> {exc}")

    print(
        f"Processed {len(run_results)} file(s). Total annotated videos: {total_annotated_videos}. "
        f"Total rendered frames: {total_rendered_frames}."
    )
    return {
        "generated_at": datetime.now(tz=UTC).isoformat(),
        "task": "annotate",
        "processed_file_count": len(run_results),
        "total_annotated_videos": total_annotated_videos,
        "total_rendered_frames": total_rendered_frames,
        "ffmpeg_binary": app_config.ffmpeg_binary,
        "results": run_results,
        "errors": errors,
    }


def _run_punch_beat(args: argparse.Namespace, input_files: list[Path], app_config: AppConfig) -> dict[str, object]:
    run_results: list[dict[str, object]] = []
    errors: list[dict[str, str]] = []
    total_detected_beats = 0
    total_detected_punches = 0
    total_rendered_frames = 0
    total_perfect_count = 0
    total_good_count = 0
    total_miss_count = 0
    total_compared_punch_count = 0
    pose_model_path = args.pose_model_path.resolve() if args.pose_model_path else app_config.default_pose_model_path

    for input_file in input_files:
        if input_file.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
            message = f"Punch-beat only supports video inputs. Unsupported file: {input_file}"
            errors.append({"input_file": str(input_file), "error": message})
            print(f"[ERROR] {input_file.name} -> {message}")
            continue

        try:
            pipeline_result = run_punch_beat_pipeline(
                input_video_path=input_file,
                output_root=app_config.output_root,
                windows=args.window,
                pose_model_path=pose_model_path,
            )
            beat_count = int(pipeline_result["beat_count"])
            punch_count = int(pipeline_result["punch_count"])
            compared_punch_count = int(pipeline_result["compared_punch_count"])
            perfect_count = int(pipeline_result["perfect_count"])
            good_count = int(pipeline_result["good_count"])
            miss_count = int(pipeline_result["miss_count"])
            rendered_frame_count = int(pipeline_result["rendered_frame_count"])

            total_detected_beats += beat_count
            total_detected_punches += punch_count
            total_rendered_frames += rendered_frame_count
            total_perfect_count += perfect_count
            total_good_count += good_count
            total_miss_count += miss_count
            total_compared_punch_count += compared_punch_count

            run_results.append(
                {
                    "source_id": pipeline_result["source_id"],
                    "input_file": pipeline_result["input_file"],
                    "metadata_json_path": pipeline_result["metadata_json_path"],
                    "beats_json_path": pipeline_result["beats_json_path"],
                    "pose_summary_json_path": pipeline_result["pose_summary_json_path"],
                    "pose_frames_jsonl_path": pipeline_result["pose_frames_jsonl_path"],
                    "pose_punches_json_path": pipeline_result["pose_punches_json_path"],
                    "pose_punch_states_jsonl_path": pipeline_result["pose_punch_states_jsonl_path"],
                    "final_json_path": pipeline_result["final_json_path"],
                    "final_video_path": pipeline_result["final_video_path"],
                    "beat_count": beat_count,
                    "punch_count": punch_count,
                    "compared_punch_count": compared_punch_count,
                    "perfect_count": perfect_count,
                    "good_count": good_count,
                    "miss_count": miss_count,
                    "final_score_fraction": pipeline_result["final_score_fraction"],
                    "final_score_ratio": pipeline_result["final_score_ratio"],
                    "comparison_window_count": int(pipeline_result["comparison_window_count"]),
                    "rendered_frame_count": rendered_frame_count,
                    "endcard_frame_count": int(pipeline_result.get("endcard_frame_count", 0)),
                    "audio_mux_succeeded": bool(pipeline_result["audio_mux_succeeded"]),
                    "punch_logic_config": pipeline_result["punch_logic_config"],
                }
            )
            print(
                f"[OK] {input_file.name} -> beats={beat_count}, punches={punch_count}, "
                f"compared_punches={compared_punch_count}, final_score={pipeline_result['final_score_fraction']}, "
                f"final_video={Path(str(pipeline_result['final_video_path'])).name}"
            )
        except Exception as exc:  # noqa: BLE001
            errors.append({"input_file": str(input_file), "error": str(exc)})
            print(f"[ERROR] {input_file.name} -> {exc}")

    scored_hit_count = total_perfect_count + total_good_count
    print(
        f"Processed {len(run_results)} file(s). Total detected beats: {total_detected_beats}. "
        f"Total detected punches: {total_detected_punches}. Total final score: {scored_hit_count}/{total_compared_punch_count}."
    )
    return {
        "generated_at": datetime.now(tz=UTC).isoformat(),
        "task": "punch-beat",
        "processed_file_count": len(run_results),
        "total_detected_beats": total_detected_beats,
        "total_detected_punches": total_detected_punches,
        "total_rendered_frames": total_rendered_frames,
        "perfect_count": total_perfect_count,
        "good_count": total_good_count,
        "miss_count": total_miss_count,
        "total_compared_punch_count": total_compared_punch_count,
        "final_score_fraction": f"{scored_hit_count}/{total_compared_punch_count}",
        "final_score_ratio": (
            round(scored_hit_count / total_compared_punch_count, 6)
            if total_compared_punch_count > 0
            else None
        ),
        "pose_model_path": str(pose_model_path),
        "punch_logic_config": run_results[0]["punch_logic_config"] if run_results else None,
        "punch_beat_config": app_config.punch_beat.to_dict(),
        "windows": args.window or [],
        "results": run_results,
        "errors": errors,
    }


if __name__ == "__main__":
    main()
