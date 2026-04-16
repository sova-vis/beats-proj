from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


SUPPORTED_AUDIO_EXTENSIONS = {
    ".aac",
    ".flac",
    ".m4a",
    ".mp3",
    ".ogg",
    ".opus",
    ".wav",
    ".wma",
}
SUPPORTED_VIDEO_EXTENSIONS = {
    ".avi",
    ".m4v",
    ".mkv",
    ".mov",
    ".mp4",
    ".mpeg",
    ".mpg",
    ".webm",
}
SUPPORTED_INPUT_EXTENSIONS = SUPPORTED_AUDIO_EXTENSIONS | SUPPORTED_VIDEO_EXTENSIONS


@dataclass(frozen=True)
class DetectorConfig:
    target_sample_rate: int = 22_050
    target_channels: int = 1
    stft_window_seconds: float = 0.046
    hop_seconds: float = 0.010
    low_frequency_focus_hz: float = 180.0
    high_frequency_focus_hz: float = 2000.0
    spectral_flux_weight: float = 0.45
    low_frequency_weight: float = 0.20
    high_frequency_weight: float = 0.25
    energy_weight: float = 0.10
    smoothing_sigma_frames: float = 1.2
    refinement_lookback_seconds: float = 0.08
    # DP beat tracker tightness: controls how strongly isochrony is enforced.
    # Higher = stricter regularity (fewer FPs, more gaps); lower = more flexible.
    dp_tightness: float = 100.0
    # Minimum normalised onset strength for a DP beat to be kept.
    # Filters beats placed in genuine silence (onset near zero).
    dp_min_onset: float = 0.017
    # Additional post-DP guardrail to suppress implausibly dense beats.
    min_beat_separation_seconds: float = 0.22
    # Minimum local onset prominence above neighborhood baseline.
    local_threshold_offset: float = 0.015

    def to_dict(self) -> dict[str, int | float]:
        return {
            "target_sample_rate": self.target_sample_rate,
            "target_channels": self.target_channels,
            "stft_window_seconds": self.stft_window_seconds,
            "hop_seconds": self.hop_seconds,
            "low_frequency_focus_hz": self.low_frequency_focus_hz,
            "high_frequency_focus_hz": self.high_frequency_focus_hz,
            "spectral_flux_weight": self.spectral_flux_weight,
            "low_frequency_weight": self.low_frequency_weight,
            "high_frequency_weight": self.high_frequency_weight,
            "energy_weight": self.energy_weight,
            "smoothing_sigma_frames": self.smoothing_sigma_frames,
            "refinement_lookback_seconds": self.refinement_lookback_seconds,
            "dp_tightness": self.dp_tightness,
            "dp_min_onset": self.dp_min_onset,
            "min_beat_separation_seconds": self.min_beat_separation_seconds,
            "local_threshold_offset": self.local_threshold_offset,
        }


BPM_SLOW_MAX: float = 100.0
BPM_FAST_MIN: float = 155.0
BPM_VERY_FAST_MIN: float = 200.0

DETECTOR_PRESET_SLOW: str = "slow"
DETECTOR_PRESET_NORMAL: str = "normal"
DETECTOR_PRESET_FAST: str = "fast"
DETECTOR_PRESET_VERY_FAST: str = "very_fast"
DETECTOR_PRESET_VALUES: tuple[str, ...] = (
    DETECTOR_PRESET_SLOW,
    DETECTOR_PRESET_NORMAL,
    DETECTOR_PRESET_FAST,
    DETECTOR_PRESET_VERY_FAST,
)

# DP-based presets: only tightness and onset floor vary.
# The DP enforces regularity, so per-preset threshold tuning is no longer needed.
DETECTOR_CONFIG_NORMAL = DetectorConfig()
DETECTOR_CONFIG_SLOW = DetectorConfig(
    refinement_lookback_seconds=0.14,
    dp_tightness=80.0,   # more flexible: slow music has more natural tempo variation
    dp_min_onset=0.017,
)
DETECTOR_CONFIG_FAST = DetectorConfig(
    refinement_lookback_seconds=0.07,
    dp_tightness=120.0,  # stricter: fast music should be more metronomic
    dp_min_onset=0.017,
)
DETECTOR_CONFIG_VERY_FAST = DetectorConfig(
    refinement_lookback_seconds=0.06,
    dp_tightness=150.0,  # very strict: high BPM means very little room for variation
    dp_min_onset=0.017,
)


def get_detector_config_for_bpm(bpm: float | None) -> tuple[DetectorConfig, str]:
    if bpm is None or bpm <= 0:
        return DETECTOR_CONFIG_NORMAL, DETECTOR_PRESET_NORMAL
    if bpm < BPM_SLOW_MAX:
        return DETECTOR_CONFIG_SLOW, DETECTOR_PRESET_SLOW
    if bpm >= BPM_VERY_FAST_MIN:
        return DETECTOR_CONFIG_VERY_FAST, DETECTOR_PRESET_VERY_FAST
    if bpm >= BPM_FAST_MIN:
        return DETECTOR_CONFIG_FAST, DETECTOR_PRESET_FAST
    return DETECTOR_CONFIG_NORMAL, DETECTOR_PRESET_NORMAL


@dataclass(frozen=True)
class PunchBeatConfig:
    perfect_window_seconds: float = 0.25
    good_window_seconds: float = 0.50
    score_overlay_hold_seconds: float = 0.50

    def __post_init__(self) -> None:
        if self.perfect_window_seconds <= 0:
            raise ValueError("perfect_window_seconds must be greater than zero.")
        if self.good_window_seconds <= 0:
            raise ValueError("good_window_seconds must be greater than zero.")
        if self.good_window_seconds < self.perfect_window_seconds:
            raise ValueError("good_window_seconds must be greater than or equal to perfect_window_seconds.")
        if self.score_overlay_hold_seconds <= 0:
            raise ValueError("score_overlay_hold_seconds must be greater than zero.")

    def to_dict(self) -> dict[str, float]:
        return {
            "perfect_window_seconds": self.perfect_window_seconds,
            "good_window_seconds": self.good_window_seconds,
            "score_overlay_hold_seconds": self.score_overlay_hold_seconds,
        }


@dataclass(frozen=True)
class ServerConfig:
    storage_root: Path
    max_concurrent_jobs: int = 1
    cors_allowed_origins: tuple[str, ...] = (
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    )
    cors_allowed_origin_regex: str = r"^https?://(localhost|127\.0\.0\.1|0\.0\.0\.0)(:\d+)?$"

    def __post_init__(self) -> None:
        if self.max_concurrent_jobs <= 0:
            raise ValueError("max_concurrent_jobs must be greater than zero.")

    def to_dict(self) -> dict[str, object]:
        return {
            "storage_root": str(self.storage_root),
            "max_concurrent_jobs": self.max_concurrent_jobs,
            "cors_allowed_origins": list(self.cors_allowed_origins),
            "cors_allowed_origin_regex": self.cors_allowed_origin_regex,
        }


@dataclass(frozen=True)
class AppConfig:
    project_root: Path
    output_root: Path
    metadata_dir: Path
    extracted_audio_dir: Path
    beats_dir: Path
    pose_dir: Path
    pose_summary_dir: Path
    pose_frames_dir: Path
    pose_punches_dir: Path
    pose_punch_states_dir: Path
    pose_punch_frames_dir: Path
    pose_annotated_videos_dir: Path
    pose_eval_dir: Path
    final_dir: Path
    models_dir: Path
    default_pose_model_path: Path
    ffmpeg_binary: str = "ffmpeg"
    ffprobe_binary: str = "ffprobe"
    overwrite_generated_files: bool = True
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    punch_beat: PunchBeatConfig = field(default_factory=PunchBeatConfig)

    def to_dict(self) -> dict[str, object]:
        return {
            "project_root": str(self.project_root),
            "output_root": str(self.output_root),
            "metadata_dir": str(self.metadata_dir),
            "extracted_audio_dir": str(self.extracted_audio_dir),
            "beats_dir": str(self.beats_dir),
            "pose_dir": str(self.pose_dir),
            "pose_summary_dir": str(self.pose_summary_dir),
            "pose_frames_dir": str(self.pose_frames_dir),
            "pose_punches_dir": str(self.pose_punches_dir),
            "pose_punch_states_dir": str(self.pose_punch_states_dir),
            "pose_punch_frames_dir": str(self.pose_punch_frames_dir),
            "pose_annotated_videos_dir": str(self.pose_annotated_videos_dir),
            "pose_eval_dir": str(self.pose_eval_dir),
            "final_dir": str(self.final_dir),
            "models_dir": str(self.models_dir),
            "default_pose_model_path": str(self.default_pose_model_path),
            "ffmpeg_binary": self.ffmpeg_binary,
            "ffprobe_binary": self.ffprobe_binary,
            "overwrite_generated_files": self.overwrite_generated_files,
            "detector": self.detector.to_dict(),
            "punch_beat": self.punch_beat.to_dict(),
        }


def build_app_config(output_root: Path | None = None) -> AppConfig:
    project_root = Path(__file__).resolve().parent
    resolved_output_root = output_root or project_root / "output"
    pose_dir = resolved_output_root / "pose"
    final_dir = resolved_output_root / "final"
    models_dir = project_root / "models"
    return AppConfig(
        project_root=project_root,
        output_root=resolved_output_root,
        metadata_dir=resolved_output_root / "metadata",
        extracted_audio_dir=resolved_output_root / "audio_cache",
        beats_dir=resolved_output_root / "beats",
        pose_dir=pose_dir,
        pose_summary_dir=pose_dir / "summary",
        pose_frames_dir=pose_dir / "frames",
        pose_punches_dir=pose_dir / "punches",
        pose_punch_states_dir=pose_dir / "punch_states",
        pose_punch_frames_dir=pose_dir / "punch_frames",
        pose_annotated_videos_dir=pose_dir / "annotated_videos",
        pose_eval_dir=pose_dir / "eval",
        final_dir=final_dir,
        models_dir=models_dir,
        default_pose_model_path=models_dir / "pose_landmarker.task",
    )


def build_server_config(storage_root: Path | None = None) -> ServerConfig:
    project_root = Path(__file__).resolve().parent
    resolved_storage_root = storage_root or project_root / "server_data"
    return ServerConfig(storage_root=resolved_storage_root)
