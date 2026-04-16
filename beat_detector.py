from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage, signal
from scipy.io import wavfile

from config import DetectorConfig


def estimate_bpm(audio_path: Path, detector_config: DetectorConfig | None = None) -> float | None:
    config = detector_config or DetectorConfig()
    sample_rate, waveform = _load_audio(audio_path)
    if waveform.size == 0:
        return None

    max_seconds = 30.0
    max_samples = int(round(max_seconds * sample_rate))
    if max_samples > 0 and len(waveform) > max_samples:
        waveform = waveform[:max_samples]

    magnitude, frequencies, hop_size, _ = _compute_stft_magnitude(
        waveform=waveform,
        sample_rate=sample_rate,
        stft_window_seconds=config.stft_window_seconds,
        hop_seconds=config.hop_seconds,
    )
    if magnitude.shape[1] == 0:
        return None

    novelty_curve = _compute_novelty_curve(magnitude=magnitude, frequencies=frequencies, detector_config=config)

    # Autocorrelation-based tempo estimation.
    # ACF integrates evidence across the entire track, so:
    #   - silence gaps don't create long-interval outliers (they contribute zero)
    #   - dense sub-beat percussion creates harmonic peaks at multiples of the
    #     beat period rather than shifting the fundamental estimate
    #   - irregular note density averages out instead of biasing a histogram
    hop_seconds = float(hop_size) / float(sample_rate)
    bpm = _estimate_bpm_from_acf(novelty_curve, hop_seconds)

    if bpm is None or bpm < 40.0 or bpm > 300.0:
        return None
    return float(bpm)


def detect_beats(
    audio_path: Path,
    detector_config: DetectorConfig,
    estimated_bpm: float | None = None,
) -> dict[str, object]:
    """
    Detect beats using a Dynamic Programming beat tracker (Ellis 2007 style).

    The DP finds the globally optimal sequence of evenly-spaced frames that
    maximises total onset strength.  This simultaneously prevents:
      - False positives: sub-beat onsets are skipped because regularity is enforced.
      - Missed beats: the DP fills in low-energy frames that fit the tempo.
    """
    sample_rate, waveform = _load_audio(audio_path)
    duration_seconds = float(len(waveform) / sample_rate) if waveform.size else 0.0
    envelope_window_samples = max(1, int(round(0.008 * sample_rate)))
    amplitude_envelope = ndimage.uniform_filter1d(
        np.abs(waveform),
        size=envelope_window_samples,
        mode="nearest",
    )

    if waveform.size == 0:
        return _empty_result(audio_path, sample_rate, duration_seconds, detector_config, "empty audio")

    magnitude, frequencies, hop_size, window_size = _compute_stft_magnitude(
        waveform=waveform,
        sample_rate=sample_rate,
        stft_window_seconds=detector_config.stft_window_seconds,
        hop_seconds=detector_config.hop_seconds,
    )
    if magnitude.shape[1] == 0:
        return _empty_result(audio_path, sample_rate, duration_seconds, detector_config, "STFT produced no frames")

    (
        novelty_curve,
        _low_freq_energy,
        _high_freq_energy,
        _total_energy,
        scaled_spectral_flux,
        scaled_low_frequency,
        scaled_high_frequency,
        scaled_energy,
    ) = _compute_features(magnitude=magnitude, frequencies=frequencies, detector_config=detector_config)

    # Determine beat period from the estimated BPM.
    bpm = estimated_bpm
    if bpm is None or bpm <= 0:
        bpm = estimate_bpm(audio_path, detector_config)
    if bpm is None or bpm <= 0:
        bpm = 120.0  # safe fallback

    # Normalise ODF once; used for silence filtering and candidate scoring.
    odf_min = float(np.min(novelty_curve))
    odf_max = float(np.max(novelty_curve))
    odf_range = odf_max - odf_min + 1e-9
    odf_norm = (novelty_curve - odf_min) / odf_range
    odf_centered = novelty_curve.astype(np.float64) - float(np.mean(novelty_curve))
    acf_full = np.correlate(odf_centered, odf_centered, mode="full")
    acf_norm = acf_full[len(novelty_curve) - 1 :]
    if acf_norm.size and acf_norm[0] > 1e-9:
        acf_norm = acf_norm / acf_norm[0]
    else:
        acf_norm = np.zeros_like(acf_norm, dtype=np.float64)

    # Multi-candidate DP: evaluate BPM from the coarse estimate and strong ACF
    # peaks (plus octave neighbors). This is more robust when the initial BPM
    # estimate lands on a harmonic of the true tempo.
    raw_beat_frames = np.array([], dtype=np.int32)
    beat_frames = np.array([], dtype=np.int32)
    period_frames = (60.0 / bpm) / detector_config.hop_seconds
    initial_bpm = float(bpm)
    best_bpm = float(bpm)
    best_score = -np.inf
    best_strength_filtered_count = 0
    best_noise_filtered = 0
    best_recovered_count = 0
    best_local_filtered = 0
    best_start_recovered = 0
    best_periodicity = 0.0

    candidate_bpms: list[float] = []
    for base_bpm in [float(bpm), *_acf_peak_bpm_candidates(novelty_curve, detector_config.hop_seconds)]:
        for cand_bpm in _bpm_candidates(base_bpm):
            if all(abs(cand_bpm - existing) > 0.75 for existing in candidate_bpms):
                candidate_bpms.append(cand_bpm)

    for cand_bpm in candidate_bpms:
        cand_period = (60.0 / cand_bpm) / detector_config.hop_seconds
        cand_tightness = _dp_tightness_for_bpm(cand_bpm, detector_config.dp_tightness)
        cand_raw = _dp_beat_tracker(novelty_curve, period_frames=cand_period, tightness=cand_tightness)
        if cand_raw.size == 0:
            continue
        cand_strength_filtered = cand_raw[odf_norm[cand_raw] >= detector_config.dp_min_onset]
        if cand_strength_filtered.size == 0:
            continue
        beat_strength = odf_norm[cand_strength_filtered]
        mean_strength = float(np.mean(beat_strength))
        median_strength = float(np.median(beat_strength))

        # Subdivision contrast suppresses under-counting:
        # if the tracker picks every 2nd/3rd true beat, onset energy at
        # 1/2 or 1/3 positions between selected beats becomes high.
        subdivision_strength_max = 0.0
        if cand_strength_filtered.size >= 2:
            spans = (cand_strength_filtered[1:] - cand_strength_filtered[:-1]).astype(np.float64)
            for fraction in (0.5, 1.0 / 3.0, 2.0 / 3.0):
                subdivision_indices = (cand_strength_filtered[:-1] + np.round(spans * fraction)).astype(np.int32)
                subdivision_indices = np.clip(subdivision_indices, 0, len(odf_norm) - 1)
                if subdivision_indices.size:
                    subdivision_strength_max = max(
                        subdivision_strength_max,
                        float(np.mean(odf_norm[subdivision_indices])),
                    )
        contrast = max(0.0, mean_strength - subdivision_strength_max)

        expected_beats = max(1, int(round((len(novelty_curve) - 1) / cand_period)))
        coverage = min(1.0, float(cand_strength_filtered.size) / float(expected_beats))
        tempo_distance_octaves = abs(np.log2(max(cand_bpm, 1e-6) / max(initial_bpm, 1e-6)))
        tempo_prior = float(np.exp(-(tempo_distance_octaves**2) / (2.0 * 1.1**2)))
        period_lag = int(round(cand_period))
        periodicity = float(acf_norm[period_lag]) if 1 <= period_lag < len(acf_norm) else 0.0
        periodicity = max(0.0, periodicity)

        score = (
            0.45 * mean_strength
            + 0.15 * median_strength
            + 0.30 * contrast
            + 0.10 * coverage
            + 0.05 * tempo_prior
            + 0.20 * periodicity
        )
        if score > best_score:
            best_score = score
            best_bpm = cand_bpm
            raw_beat_frames = cand_raw
            beat_frames = cand_strength_filtered
            period_frames = cand_period
            best_strength_filtered_count = int(cand_strength_filtered.size)
            best_periodicity = periodicity

    bpm = best_bpm  # update for diagnostics
    beat_frames = _suppress_nonbeat_frames(
        beat_frames,
        odf_norm,
        period_frames=period_frames,
        min_onset=detector_config.dp_min_onset,
        periodicity=best_periodicity,
    )
    best_noise_filtered = int(max(0, best_strength_filtered_count - len(beat_frames)))
    recovered_frames = _recover_missing_beats(
        beat_frames,
        odf_norm,
        period_frames=period_frames,
        min_onset=detector_config.dp_min_onset,
    )
    best_recovered_count = int(max(0, len(recovered_frames) - len(beat_frames)))
    beat_frames = recovered_frames

    locally_filtered_frames = _apply_local_strength_and_spacing_filters(
        beat_frames,
        odf_norm,
        period_frames=period_frames,
        min_onset=detector_config.dp_min_onset,
        hop_seconds=detector_config.hop_seconds,
        min_separation_seconds=detector_config.min_beat_separation_seconds,
        local_threshold_offset=detector_config.local_threshold_offset,
    )
    best_local_filtered = int(max(0, len(beat_frames) - len(locally_filtered_frames)))
    beat_frames = locally_filtered_frames

    start_recovered_frames = _recover_initial_downbeat(
        beat_frames,
        odf_norm,
        period_frames=period_frames,
        min_onset=detector_config.dp_min_onset,
        periodicity=best_periodicity,
    )
    best_start_recovered = int(max(0, len(start_recovered_frames) - len(beat_frames)))
    beat_frames = start_recovered_frames
    if best_periodicity < 0.15:
        beat_frames = np.array([], dtype=np.int32)
        best_recovered_count = 0
        best_local_filtered = 0
        best_start_recovered = 0
    # Refine each beat to sub-frame precision using amplitude onset.
    refinement_lookback_frames = max(
        1,
        int(round(detector_config.refinement_lookback_seconds / detector_config.hop_seconds)),
    )
    onset_activation = (
        scaled_spectral_flux
        + 0.35 * scaled_low_frequency
        + 0.45 * scaled_high_frequency
        + 0.20 * scaled_energy
    )
    # Minimal threshold surface (flat) so the refiner still has a reference.
    flat_threshold = np.full_like(novelty_curve, odf_min + 0.05 * odf_range)

    beats: list[dict[str, object]] = []
    for beat_index, frame_index in enumerate(beat_frames, start=1):
        refined_frame = _refine_peak_index(
            int(frame_index),
            onset_activation,
            flat_threshold,
            refinement_lookback_frames,
        )
        coarse_seconds = _frame_start_time(refined_frame, hop_size, sample_rate)
        seconds = _refine_onset_time_seconds(
            amplitude_envelope,
            refined_frame,
            hop_size,
            sample_rate,
            refinement_lookback_frames,
            window_size,
        )
        dp_score = float(odf_norm[int(frame_index)])
        beats.append({
            "index": beat_index,
            "frame_index": int(refined_frame),
            "peak_frame_index": int(frame_index),
            "time_seconds": round(seconds, 6),
            "timestamp": format_timestamp(seconds),
            "coarse_time_seconds": round(coarse_seconds, 6),
            "coarse_timestamp": format_timestamp(coarse_seconds),
            "peak_time_seconds": round(_frame_start_time(int(frame_index), hop_size, sample_rate), 6),
            "peak_timestamp": format_timestamp(_frame_start_time(int(frame_index), hop_size, sample_rate)),
            # confidence/strength kept for API compatibility; derived from DP onset score.
            "confidence": round(dp_score, 6),
            "strength": round(float(novelty_curve[int(frame_index)]), 6),
            "components": {
                "spectral_flux": round(float(scaled_spectral_flux[int(frame_index)]), 6),
                "low_frequency_pulse": round(float(scaled_low_frequency[int(frame_index)]), 6),
                "high_frequency_pulse": round(float(scaled_high_frequency[int(frame_index)]), 6),
                "energy_pulse": round(float(scaled_energy[int(frame_index)]), 6),
            },
        })

    for beat_index, beat in enumerate(beats, start=1):
        beat["index"] = beat_index

    beat_times = [{"time_seconds": b["time_seconds"], "timestamp": b["timestamp"]} for b in beats]
    beat_seconds = np.array([b["time_seconds"] for b in beats], dtype=float)
    beat_intervals = np.diff(beat_seconds)
    median_interval = float(np.median(beat_intervals)) if beat_intervals.size else None
    average_interval = float(np.mean(beat_intervals)) if beat_intervals.size else None
    hit_bpm = float(60.0 / median_interval) if median_interval and median_interval > 0 else None

    return {
        "schema_version": 1,
        "audio": {
            "normalized_audio_path": str(audio_path),
            "sample_rate_hz": sample_rate,
            "duration_seconds": round(duration_seconds, 6),
        },
        "summary": {
            "beat_count": len(beats),
            "average_interval_seconds": round(average_interval, 6) if average_interval is not None else None,
            "median_interval_seconds": round(median_interval, 6) if median_interval is not None else None,
            "estimated_bpm_from_hits": round(hit_bpm, 3) if hit_bpm is not None else None,
        },
        "beat_times": beat_times,
        "beats": beats,
        "diagnostics": {
            "detector_config": detector_config.to_dict(),
            "dp_bpm_used": round(float(bpm), 3),
            "dp_candidate_bpms": [round(float(value), 3) for value in candidate_bpms],
            "dp_period_frames": round(float(period_frames), 3),
            "dp_raw_beat_count": int(len(raw_beat_frames)),
            "dp_silence_filtered": int(max(0, len(raw_beat_frames) - best_strength_filtered_count)),
            "dp_noise_filtered": int(best_noise_filtered),
            "dp_recovered_beats": int(best_recovered_count),
            "dp_local_filtered": int(best_local_filtered),
            "dp_start_recovered": int(best_start_recovered),
            "dp_periodicity": round(float(best_periodicity), 6),
            "final_beat_count": len(beats),
            "feature_statistics": {
                "spectral_flux": _stats_dict(scaled_spectral_flux),
                "low_frequency_pulse": _stats_dict(scaled_low_frequency),
                "high_frequency_pulse": _stats_dict(scaled_high_frequency),
                "energy_pulse": _stats_dict(scaled_energy),
                "combined_novelty": _stats_dict(novelty_curve),
            },
        },
    }


def format_timestamp(total_seconds: float) -> str:
    total_milliseconds = int(round(total_seconds * 1000))
    hours, remainder = divmod(total_milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, milliseconds = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


def _load_audio(audio_path: Path) -> tuple[int, np.ndarray]:
    sample_rate, waveform = wavfile.read(audio_path)

    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)

    if np.issubdtype(waveform.dtype, np.integer):
        info = np.iinfo(waveform.dtype)
        scale = float(max(abs(info.min), info.max))
        waveform = waveform.astype(np.float32) / scale
    else:
        waveform = waveform.astype(np.float32)

    waveform = waveform - np.mean(waveform)
    return sample_rate, waveform


def _compute_stft_magnitude(
    *,
    waveform: np.ndarray,
    sample_rate: int,
    stft_window_seconds: float,
    hop_seconds: float,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    window_size = max(256, int(round(stft_window_seconds * sample_rate)))
    hop_size = max(1, int(round(hop_seconds * sample_rate)))
    noverlap = max(0, window_size - hop_size)

    frequencies, _, stft = signal.stft(
        waveform,
        fs=sample_rate,
        nperseg=window_size,
        noverlap=noverlap,
        boundary="zeros",
        padded=True,
    )
    magnitude = np.abs(stft)
    return magnitude, frequencies, hop_size, window_size


def _compute_novelty_curve(*, magnitude: np.ndarray, frequencies: np.ndarray, detector_config: DetectorConfig) -> np.ndarray:
    novelty_curve, *_ = _compute_features(magnitude=magnitude, frequencies=frequencies, detector_config=detector_config)
    return novelty_curve


def _compute_features(
    *,
    magnitude: np.ndarray,
    frequencies: np.ndarray,
    detector_config: DetectorConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    power = magnitude**2
    low_frequency_mask = frequencies <= detector_config.low_frequency_focus_hz
    if not np.any(low_frequency_mask):
        low_frequency_mask = frequencies == frequencies.min()
    high_frequency_mask = frequencies >= detector_config.high_frequency_focus_hz
    if not np.any(high_frequency_mask):
        high_frequency_mask = frequencies == frequencies.max()

    log_magnitude = np.log1p(8.0 * magnitude)
    spectral_flux = np.sum(
        np.maximum(np.diff(log_magnitude, axis=1, prepend=log_magnitude[:, :1]), 0.0),
        axis=0,
    )
    low_frequency_energy = np.mean(power[low_frequency_mask], axis=0)
    high_frequency_energy = np.mean(power[high_frequency_mask], axis=0)
    total_energy = np.mean(power, axis=0)

    log_low_energy = np.log1p(low_frequency_energy)
    log_high_energy = np.log1p(high_frequency_energy)
    log_total_energy = np.log1p(total_energy)
    low_frequency_pulse = np.maximum(np.diff(log_low_energy, prepend=log_low_energy[:1]), 0.0)
    high_frequency_pulse = np.maximum(np.diff(log_high_energy, prepend=log_high_energy[:1]), 0.0)
    energy_pulse = np.maximum(np.diff(log_total_energy, prepend=log_total_energy[:1]), 0.0)

    scaled_spectral_flux = np.maximum(_robust_scale(spectral_flux), 0.0)
    scaled_low_frequency = np.maximum(_robust_scale(low_frequency_pulse), 0.0)
    scaled_high_frequency = np.maximum(_robust_scale(high_frequency_pulse), 0.0)
    scaled_energy = np.maximum(_robust_scale(energy_pulse), 0.0)

    novelty_curve = (
        detector_config.spectral_flux_weight * scaled_spectral_flux
        + detector_config.low_frequency_weight * scaled_low_frequency
        + detector_config.high_frequency_weight * scaled_high_frequency
        + detector_config.energy_weight * scaled_energy
    )
    novelty_curve = ndimage.gaussian_filter1d(
        novelty_curve,
        sigma=detector_config.smoothing_sigma_frames,
        mode="nearest",
    )

    return (
        novelty_curve,
        low_frequency_energy,
        high_frequency_energy,
        total_energy,
        scaled_spectral_flux,
        scaled_low_frequency,
        scaled_high_frequency,
        scaled_energy,
    )


def _robust_scale(values: np.ndarray) -> np.ndarray:
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    if mad > 1e-9:
        scale = 1.4826 * mad
    else:
        scale = float(np.std(values))
    if scale <= 1e-9:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - median) / scale).astype(np.float32)


def _empty_result(
    audio_path: Path,
    sample_rate: int,
    duration_seconds: float,
    detector_config: DetectorConfig,
    reason: str,
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "audio": {
            "normalized_audio_path": str(audio_path),
            "sample_rate_hz": sample_rate,
            "duration_seconds": duration_seconds,
        },
        "summary": {
            "beat_count": 0,
            "average_interval_seconds": None,
            "median_interval_seconds": None,
            "estimated_bpm_from_hits": None,
        },
        "beat_times": [],
        "beats": [],
        "diagnostics": {"reason": reason, "detector_config": detector_config.to_dict()},
    }


def _dp_beat_tracker(
    novelty_curve: np.ndarray,
    period_frames: float,
    tightness: float = 100.0,
) -> np.ndarray:
    """
    Dynamic-programming beat tracker (Ellis 2007 style).

    Finds the globally optimal sequence of frames maximising total onset
    strength subject to a log-Gaussian inter-beat-interval penalty centred
    on `period_frames`.  The log penalty is symmetric for tempo doubling and
    halving, so octave errors are penalised equally.

    Parameters
    ----------
    novelty_curve : onset strength function (any scale; normalised internally)
    period_frames : expected beat interval in STFT frames
    tightness     : penalty weight; higher = stricter isochrony

    Returns
    -------
    Sorted array of beat frame indices.
    """
    n = len(novelty_curve)
    if n < 2:
        return np.array([], dtype=np.int32)

    # Normalise ODF to [0, 1] so the penalty magnitude is scale-invariant.
    lo = float(np.min(novelty_curve))
    hi = float(np.max(novelty_curve))
    odf = ((novelty_curve - lo) / (hi - lo + 1e-9)).astype(np.float64)

    period = max(2.0, float(period_frames))
    half_p   = max(1, int(np.floor(0.5  * period)))
    double_p = max(2, int(np.ceil( 2.0  * period)))

    score    = np.full(n, -np.inf, dtype=np.float64)
    backlink = np.full(n, -1,      dtype=np.int32)

    # Any frame in the first 1.5 periods can be the first beat.
    init_hi = min(n, int(np.ceil(1.5 * period)))
    score[:init_hi] = odf[:init_hi]

    for t in range(1, n):
        lo_t = max(0, t - double_p)
        hi_t = max(0, t - half_p)
        if lo_t > hi_t:
            continue

        candidates  = np.arange(lo_t, hi_t + 1, dtype=np.int32)
        prev_scores = score[candidates]
        valid       = prev_scores > -np.inf
        if not np.any(valid):
            continue

        intervals  = (t - candidates).astype(np.float64)
        log_ratio  = np.log(np.maximum(intervals, 1e-9) / period)
        penalty    = -tightness * log_ratio ** 2

        beat_score = np.where(valid, prev_scores + penalty, -np.inf)
        best_idx   = int(np.argmax(beat_score))
        if beat_score[best_idx] == -np.inf:
            continue

        backlink[t] = int(candidates[best_idx])
        score[t]    = odf[t] + beat_score[best_idx]

    # Backtrack from the global maximum score.
    beats: list[int] = []
    t = int(np.argmax(score))
    seen: set[int] = set()
    while t >= 0 and t not in seen:
        beats.append(t)
        seen.add(t)
        nxt = int(backlink[t])
        if nxt < 0 or nxt >= t:
            break
        t = nxt

    return np.array(sorted(beats), dtype=np.int32)


def _estimate_bpm_from_acf(novelty_curve: np.ndarray, hop_seconds: float) -> float | None:
    """
    Estimate tempo via autocorrelation of the onset strength function.

    Advantages over peak-interval histograms:
      - Silence gaps contribute zero to the ACF, so they cannot bias the result.
      - Sub-beat percussion creates harmonic peaks in the ACF rather than
        shifting the fundamental period estimate.
      - Irregular note density averages out over the whole track.

    The ACF is scored over the [55, 215] BPM range. Each candidate lag also
    receives a bonus for harmonics (lags at 2x, 3x, 4x the period), which
    reinforces beat-level candidates over sub-beat ones. Octave correction
    folds the winner into [60, 210] BPM.
    """
    n = len(novelty_curve)
    if n < 4:
        return None

    # Subtract mean to suppress the DC component (overall energy level).
    odf = novelty_curve.astype(np.float64) - float(np.mean(novelty_curve))

    # Full autocorrelation; keep only non-negative lags.
    acf_full = np.correlate(odf, odf, mode="full")
    acf = acf_full[n - 1 :]  # lags 0, 1, 2, ...
    if acf[0] < 1e-9:
        return None
    acf = acf / acf[0]  # normalise to [-1, 1]

    # Candidate lag range for [55, 215] BPM.
    lag_hi = min(n - 1, int(np.floor(60.0 / 55.0 / hop_seconds)))
    lag_lo = max(2, int(np.ceil(60.0 / 215.0 / hop_seconds)))
    if lag_lo > lag_hi:
        return None

    lags = np.arange(lag_lo, lag_hi + 1, dtype=np.int32)

    # Base score = ACF value at each candidate lag.
    scores = acf[lags].copy()

    # Harmonic bonus: add diminishing-weight ACF values at 2x, 3x, 4x the lag.
    # A true beat period will have periodicity at these multiples; a sub-beat
    # will share its bonus with the true period at the doubled lag, but the
    # true period candidate accumulates more total evidence.
    for mult in (2, 3, 4):
        h_lags = lags * mult
        valid = h_lags < len(acf)
        scores[valid] += acf[h_lags[valid]] / float(mult)

    best_offset = int(np.argmax(scores))
    best_lag = int(lags[best_offset])
    bpm = 60.0 / (best_lag * hop_seconds)

    # Octave correction: fold into [60, 210] BPM.
    while bpm < 60.0:
        bpm *= 2.0
    while bpm > 210.0:
        bpm /= 2.0

    return float(bpm) if 40.0 <= bpm <= 300.0 else None


def _bpm_candidates(bpm: float) -> list[float]:
    """
    Return the given BPM and its musically plausible octave neighbors.

    Octave errors (the DP latching onto 2x or 1/2x the true tempo) are the
    most common failure mode. Trying all three and selecting by onset-strength
    score in detect_beats resolves them automatically.
    """
    candidates: list[float] = [float(bpm)]
    doubled = bpm * 2.0
    halved = bpm / 2.0
    if 55.0 <= doubled <= 215.0:
        candidates.append(float(doubled))
    if 55.0 <= halved <= 215.0:
        candidates.append(float(halved))
    return candidates


def _acf_peak_bpm_candidates(novelty_curve: np.ndarray, hop_seconds: float, *, top_k: int = 6) -> list[float]:
    """
    Return BPM candidates from the strongest local ACF peaks.

    This expands the candidate set when the top ACF lag is a harmonic
    (for example, 3/2 or 1/2 of the true beat period).
    """
    n = len(novelty_curve)
    if n < 4:
        return []

    odf = novelty_curve.astype(np.float64) - float(np.mean(novelty_curve))
    acf_full = np.correlate(odf, odf, mode="full")
    acf = acf_full[n - 1 :]
    if acf[0] < 1e-9:
        return []
    acf = acf / acf[0]

    lag_hi = min(n - 1, int(np.floor(60.0 / 55.0 / hop_seconds)))
    lag_lo = max(2, int(np.ceil(60.0 / 215.0 / hop_seconds)))
    if lag_lo > lag_hi:
        return []

    lags = np.arange(lag_lo, lag_hi + 1, dtype=np.int32)
    values = acf[lags]

    peak_indices: list[int] = []
    for idx in range(1, len(lags) - 1):
        if values[idx] >= values[idx - 1] and values[idx] >= values[idx + 1]:
            peak_indices.append(idx)
    if not peak_indices:
        peak_indices = [int(np.argmax(values))]

    ranked = sorted(peak_indices, key=lambda index: float(values[index]), reverse=True)

    candidates: list[float] = []
    for index in ranked:
        if len(candidates) >= top_k:
            break
        if float(values[index]) <= 0.0:
            continue
        lag = int(lags[index])
        bpm = 60.0 / (lag * hop_seconds)
        while bpm < 60.0:
            bpm *= 2.0
        while bpm > 210.0:
            bpm /= 2.0
        if 55.0 <= bpm <= 215.0 and all(abs(bpm - existing) > 0.75 for existing in candidates):
            candidates.append(float(bpm))

    return candidates


def _dp_tightness_for_bpm(bpm: float, base_tightness: float) -> float:
    """
    Adapt DP tightness to tempo so candidate evaluation stays consistent
    even when the preset chosen from coarse BPM was wrong.
    """
    if bpm >= 200.0:
        return max(float(base_tightness), 150.0)
    if bpm >= 155.0:
        return max(float(base_tightness), 120.0)
    if bpm < 100.0:
        return min(float(base_tightness), 80.0)
    return float(base_tightness)


def _suppress_nonbeat_frames(
    beat_frames: np.ndarray,
    odf_norm: np.ndarray,
    *,
    period_frames: float,
    min_onset: float,
    periodicity: float | None = None,
) -> np.ndarray:
    """
    Remove likely false beats caused by background noise or sustained music.

    A frame must pass both:
      1) adaptive absolute onset floor
      2) local prominence above nearby baseline energy
    """
    if beat_frames.size == 0:
        return beat_frames

    beat_strength = odf_norm[beat_frames]
    rhythmic_confidence = float(np.clip(periodicity if periodicity is not None else 0.35, 0.0, 1.0))
    if rhythmic_confidence >= 0.55:
        global_quantile = 0.50
        prominence_quantile = 0.25
        prominence_scale = 0.45
    elif rhythmic_confidence >= 0.35:
        global_quantile = 0.58
        prominence_quantile = 0.33
        prominence_scale = 0.55
    else:
        global_quantile = 0.65
        prominence_quantile = 0.40
        prominence_scale = 0.70

    global_floor = float(np.quantile(odf_norm, global_quantile))
    strength_floor = max(float(min_onset), min(0.50, global_floor))

    radius = max(2, int(round(0.20 * max(period_frames, 1.0))))
    local_prominence = np.zeros_like(beat_strength, dtype=np.float64)
    n = len(odf_norm)

    for idx, frame in enumerate(beat_frames):
        left = max(0, int(frame) - radius)
        right = min(n, int(frame) + radius + 1)
        baseline = float(np.median(odf_norm[left:right]))
        local_prominence[idx] = float(beat_strength[idx] - baseline)

    prominence_floor = max(0.006, min(0.15, float(np.quantile(local_prominence, prominence_quantile)) * prominence_scale))
    keep_mask = (beat_strength >= strength_floor) & (local_prominence >= prominence_floor)

    if not np.any(keep_mask):
        # Conservative fallback: keep only top onset frames.
        fallback_floor = max(float(min_onset), float(np.quantile(beat_strength, 0.70)))
        keep_mask = beat_strength >= fallback_floor

    return beat_frames[keep_mask]


def _recover_missing_beats(
    beat_frames: np.ndarray,
    odf_norm: np.ndarray,
    *,
    period_frames: float,
    min_onset: float,
) -> np.ndarray:
    """
    Recover missed beats by filling long inter-beat gaps with nearby onset peaks.

    This is intentionally conservative: only add beats when spacing strongly
    suggests a missing beat and a local onset peak is present near the expected
    position.
    """
    if beat_frames.size < 2:
        return beat_frames.astype(np.int32, copy=False)

    beats = np.unique(np.sort(beat_frames.astype(np.int32)))
    period = max(2.0, float(period_frames))
    n = len(odf_norm)

    beat_strength = odf_norm[beats]
    strength_floor = max(float(min_onset) * 0.70, min(0.38, float(np.quantile(beat_strength, 0.25)) * 0.70))

    radius = max(2, int(round(0.22 * period)))
    beat_prominence = np.zeros_like(beat_strength, dtype=np.float64)
    for idx, frame in enumerate(beats):
        left = max(0, int(frame) - radius)
        right = min(n, int(frame) + radius + 1)
        baseline = float(np.median(odf_norm[left:right]))
        beat_prominence[idx] = float(beat_strength[idx] - baseline)
    prominence_floor = max(0.004, float(np.quantile(beat_prominence, 0.25)) * 0.45)

    added: list[int] = []
    for left_frame, right_frame in zip(beats[:-1], beats[1:]):
        gap = int(right_frame - left_frame)
        if gap < int(round(1.40 * period)):
            continue

        missing_count = max(0, int(round(gap / period)) - 1)
        if missing_count == 0:
            continue

        for step in range(1, missing_count + 1):
            expected = int(round(left_frame + step * period))
            if expected >= right_frame:
                break

            search_left = max(int(left_frame) + 1, expected - radius)
            search_right = min(int(right_frame), expected + radius + 1)
            if search_right <= search_left:
                continue

            local = odf_norm[search_left:search_right]
            if local.size == 0:
                continue
            peak_offset = int(np.argmax(local))
            peak_frame = int(search_left + peak_offset)
            peak_strength = float(odf_norm[peak_frame])
            baseline = float(np.median(local))
            prominence = float(peak_strength - baseline)

            if peak_strength >= strength_floor and prominence >= prominence_floor:
                added.append(peak_frame)

    if not added:
        return beats

    combined = np.unique(np.concatenate([beats, np.array(added, dtype=np.int32)]))
    min_spacing = max(1, int(round(0.45 * period)))

    pruned: list[int] = []
    for frame in combined:
        if not pruned:
            pruned.append(int(frame))
            continue
        if int(frame) - pruned[-1] < min_spacing:
            if float(odf_norm[int(frame)]) > float(odf_norm[pruned[-1]]):
                pruned[-1] = int(frame)
            continue
        pruned.append(int(frame))

    return np.array(pruned, dtype=np.int32)


def _augment_missing_beats_with_tempo_grid(
    beat_frames: np.ndarray,
    odf_norm: np.ndarray,
    *,
    period_frames: float,
    min_onset: float,
    target_count: int | None = None,
) -> np.ndarray:
    """
    High-recall fill-in pass:
    project a tempo grid and add any missing beat slots using local onset peaks.
    """
    n_frames = len(odf_norm)
    if n_frames == 0:
        return beat_frames.astype(np.int32, copy=False)

    period = max(2.0, float(period_frames))
    if beat_frames.size == 0:
        head_end = max(1, min(n_frames, int(round(period * 1.25))))
        anchor = int(np.argmax(odf_norm[:head_end]))
        beats = np.array([anchor], dtype=np.int32)
    else:
        beats = np.unique(np.sort(beat_frames.astype(np.int32)))
        anchor = int(beats[0])

    # Estimate where beat index 0 should be on the frame axis.
    cycles_to_start = int(round(anchor / period))
    start_estimate = int(round(anchor - (cycles_to_start * period)))
    if start_estimate < 0:
        start_estimate = 0
    # If phase looks like "almost one full period", assume we missed beat 1 at t~0.
    if start_estimate > int(round(0.50 * period)):
        start_estimate = 0
    start_estimate = max(0, min(n_frames - 1, start_estimate))

    grid_frames: list[int] = []
    position = float(start_estimate)
    while position < n_frames:
        grid_frames.append(int(round(position)))
        position += period

    if not grid_frames:
        return beats

    search_radius = max(2, int(round(0.22 * period)))
    augmented: list[int] = [int(frame) for frame in beats]

    for grid_frame in grid_frames:
        if any(abs(existing - grid_frame) <= search_radius for existing in augmented):
            continue

        left = max(0, grid_frame - search_radius)
        right = min(n_frames, grid_frame + search_radius + 1)
        local = odf_norm[left:right]
        if local.size == 0:
            continue

        peak = int(left + int(np.argmax(local)))
        peak_strength = float(odf_norm[peak])
        baseline = float(np.median(local))
        prominence = float(peak_strength - baseline)

        if peak_strength >= max(float(min_onset) * 0.35, 0.008) or prominence >= 0.003:
            augmented.append(peak)
        else:
            # Recall-first fallback: keep tempo coverage even when onset is weak.
            augmented.append(int(grid_frame))
        if target_count is not None and len(augmented) >= target_count:
            break

    combined = np.unique(np.array(sorted(augmented), dtype=np.int32))
    min_spacing = max(1, int(round(0.35 * period)))
    if combined.size <= 1 or min_spacing <= 1:
        return combined

    pruned: list[int] = []
    for frame in combined:
        frame_index = int(frame)
        if not pruned:
            pruned.append(frame_index)
            continue
        if frame_index - pruned[-1] < min_spacing:
            if float(odf_norm[frame_index]) > float(odf_norm[pruned[-1]]):
                pruned[-1] = frame_index
            continue
        pruned.append(frame_index)

    return np.array(pruned, dtype=np.int32)


def _rebalance_beat_count_to_tempo_target(
    beat_frames: np.ndarray,
    odf_norm: np.ndarray,
    *,
    period_frames: float,
    min_onset: float,
    target_count: int,
    tolerance: int = 1,
) -> np.ndarray:
    """
    Recall-first count balancing:
      - if below target, add missing grid-backed beats
      - if far above target, drop weakest surplus beats
    """
    beats = np.unique(np.sort(beat_frames.astype(np.int32)))
    if beats.size == 0:
        return beats

    lower_bound = max(1, int(target_count))
    upper_bound = int(target_count) + max(0, int(tolerance))

    if beats.size < lower_bound:
        beats = _augment_missing_beats_with_tempo_grid(
            beats,
            odf_norm,
            period_frames=period_frames,
            min_onset=min_onset,
            target_count=lower_bound,
        )

    if beats.size > upper_bound:
        strengths = odf_norm[beats]
        keep_n = max(upper_bound, 1)
        keep_indices = np.argsort(strengths)[-keep_n:]
        beats = np.sort(beats[keep_indices].astype(np.int32))

    return beats.astype(np.int32, copy=False)


def _apply_local_strength_and_spacing_filters(
    beat_frames: np.ndarray,
    odf_norm: np.ndarray,
    *,
    period_frames: float,
    min_onset: float,
    hop_seconds: float,
    min_separation_seconds: float,
    local_threshold_offset: float,
) -> np.ndarray:
    """
    Remove locally weak beats and collapse unrealistically dense neighbors.
    """
    if beat_frames.size == 0:
        return beat_frames.astype(np.int32, copy=False)

    beats = np.unique(np.sort(beat_frames.astype(np.int32)))
    beat_strength = odf_norm[beats]
    radius = max(2, int(round(0.20 * max(period_frames, 1.0))))
    local_prominence = np.zeros_like(beat_strength, dtype=np.float64)

    n = len(odf_norm)
    for idx, frame in enumerate(beats):
        left = max(0, int(frame) - radius)
        right = min(n, int(frame) + radius + 1)
        baseline = float(np.median(odf_norm[left:right]))
        local_prominence[idx] = float(beat_strength[idx] - baseline)

    local_floor = max(
        float(local_threshold_offset),
        max(0.004, float(np.quantile(local_prominence, 0.20)) * 0.55),
    )
    strength_floor = max(float(min_onset) * 0.85, float(np.quantile(beat_strength, 0.10)) * 0.80)
    keep_mask = (beat_strength >= strength_floor) & (local_prominence >= local_floor)

    if np.any(keep_mask):
        beats = beats[keep_mask]
    if beats.size == 0:
        # Fallback keeps stronger candidates when all local checks fail.
        fallback_floor = max(float(min_onset), float(np.quantile(beat_strength, 0.65)))
        beats = np.unique(np.sort(beat_frames.astype(np.int32)))[beat_strength >= fallback_floor]
        if beats.size == 0:
            return np.unique(np.sort(beat_frames.astype(np.int32)))

    min_spacing_frames = max(
        1,
        int(round(max(0.0, float(min_separation_seconds)) / max(float(hop_seconds), 1e-6))),
    )
    if min_spacing_frames <= 1 or beats.size <= 1:
        return beats.astype(np.int32, copy=False)

    pruned: list[int] = []
    for frame in beats:
        frame_index = int(frame)
        if not pruned:
            pruned.append(frame_index)
            continue
        if frame_index - pruned[-1] < min_spacing_frames:
            if float(odf_norm[frame_index]) > float(odf_norm[pruned[-1]]):
                pruned[-1] = frame_index
            continue
        pruned.append(frame_index)

    return np.array(pruned, dtype=np.int32)


def _recover_initial_downbeat(
    beat_frames: np.ndarray,
    odf_norm: np.ndarray,
    *,
    period_frames: float,
    min_onset: float,
    periodicity: float | None = None,
) -> np.ndarray:
    """
    Recover a missing first beat near t=0 when tracking starts one period late.
    """
    if beat_frames.size == 0:
        return beat_frames.astype(np.int32, copy=False)

    beats = np.unique(np.sort(beat_frames.astype(np.int32)))
    first = int(beats[0])
    period = max(2.0, float(period_frames))

    # Use the first few detected gaps to estimate actual local interval.
    if beats.size >= 3:
        local_intervals = np.diff(beats[: min(6, beats.size)]).astype(np.float64)
        local_period = float(np.median(local_intervals)) if local_intervals.size else period
    else:
        local_period = period
    local_period = max(2.0, local_period)

    # Only attempt recovery when the first beat appears noticeably late.
    if first < int(round(0.40 * local_period)):
        return beats

    expected = max(0, int(round(first - local_period)))
    # Wider search improves recall when the tracker phase is shifted.
    radius = max(3, int(round(0.30 * local_period)))
    left = max(0, expected - radius)
    right = min(len(odf_norm), expected + radius + 1)
    if right <= left:
        return beats

    local = odf_norm[left:right]
    if local.size == 0:
        return beats
    candidate = int(left + int(np.argmax(local)))

    nearby_left = max(0, candidate - max(radius, int(round(0.22 * local_period))))
    nearby_right = min(len(odf_norm), candidate + max(radius, int(round(0.22 * local_period))) + 1)
    candidate_baseline = float(np.median(odf_norm[nearby_left:nearby_right]))
    candidate_prominence = float(odf_norm[candidate] - candidate_baseline)
    reference_strength = float(np.quantile(odf_norm[beats], 0.20))
    strength_floor = max(float(min_onset) * 0.20, min(0.30, reference_strength * 0.45))

    if (
        float(odf_norm[candidate]) >= strength_floor
        and candidate_prominence >= 0.002
        and int(round(0.55 * local_period)) <= (first - candidate) <= int(round(1.45 * local_period))
    ):
        combined = np.unique(np.concatenate([beats, np.array([candidate], dtype=np.int32)]))
        return np.array(sorted(int(frame) for frame in combined), dtype=np.int32)

    # Fallback: when tracking starts about one full period late, recover the
    # strongest onset in the very beginning of the track.
    if first >= int(round(0.80 * local_period)):
        head_end = max(1, min(len(odf_norm), int(round(0.40 * local_period))))
        head_peak = int(np.argmax(odf_norm[:head_end]))
        head_strength = float(odf_norm[head_peak])
        global_floor = float(np.quantile(odf_norm, 0.75))
        head_floor = max(float(min_onset) * 0.20, global_floor * 0.20)
        if head_peak <= int(round(0.25 * local_period)) and head_strength >= head_floor:
            combined = np.unique(np.concatenate([beats, np.array([head_peak], dtype=np.int32)]))
            return np.array(sorted(int(frame) for frame in combined), dtype=np.int32)

    # Periodic fallback: when the track is strongly periodic and first beat is
    # about one period in, add the extrapolated beat at the start.
    rhythmic_confidence = float(np.clip(periodicity if periodicity is not None else 0.0, 0.0, 1.0))
    if (
        rhythmic_confidence >= 0.35
        and first >= int(round(0.65 * local_period))
        and first <= int(round(1.45 * local_period))
    ):
        extrapolated = max(0, int(round(first - local_period)))
        combined = np.unique(np.concatenate([beats, np.array([extrapolated], dtype=np.int32)]))
        return np.array(sorted(int(frame) for frame in combined), dtype=np.int32)

    # Strong-periodicity fallback: recover exactly one pre-beat even when the
    # onset evidence is weak (common with compressed audio/transients).
    if rhythmic_confidence >= 0.60 and beats.size >= 4 and first >= int(round(0.70 * local_period)):
        extrapolated = max(0, int(round(first - local_period)))
        if extrapolated < first:
            combined = np.unique(np.concatenate([beats, np.array([extrapolated], dtype=np.int32)]))
            return np.array(sorted(int(frame) for frame in combined), dtype=np.int32)

    return beats


def _stats_dict(values: np.ndarray) -> dict[str, float]:
    return {
        "min": round(float(np.min(values)), 6),
        "max": round(float(np.max(values)), 6),
        "mean": round(float(np.mean(values)), 6),
        "median": round(float(np.median(values)), 6),
        "std": round(float(np.std(values)), 6),
    }


def _ensure_odd(value: int) -> int:
    return value if value % 2 == 1 else value + 1


def _frame_start_time(frame_index: int, hop_size: int, sample_rate: int) -> float:
    return float(frame_index * hop_size / sample_rate)


def _refine_peak_index(
    peak_index: int,
    activation_curve: np.ndarray,
    threshold_curve: np.ndarray,
    max_lookback_frames: int,
) -> int:
    search_start = max(0, peak_index - max_lookback_frames)
    local_activation = activation_curve[search_start : peak_index + 1]
    peak_value = float(activation_curve[peak_index])
    cutoff = max(float(threshold_curve[peak_index]), peak_value * 0.20)
    below_cutoff = np.where(local_activation <= cutoff)[0]

    if below_cutoff.size == 0:
        return int(peak_index)

    refined_index = search_start + int(below_cutoff[-1]) + 1
    return int(min(max(refined_index, 0), peak_index))


def _refine_onset_time_seconds(
    amplitude_envelope: np.ndarray,
    frame_index: int,
    hop_size: int,
    sample_rate: int,
    refinement_lookback_frames: int,
    window_size: int,
) -> float:
    coarse_sample_index = min(len(amplitude_envelope) - 1, frame_index * hop_size)
    lookback_samples = refinement_lookback_frames * hop_size
    search_start = max(0, coarse_sample_index - lookback_samples)
    search_end = min(len(amplitude_envelope), coarse_sample_index + window_size)

    baseline_region = amplitude_envelope[search_start:coarse_sample_index]
    baseline = float(np.median(baseline_region)) if baseline_region.size else 0.0
    local_peak = float(np.max(amplitude_envelope[coarse_sample_index:search_end])) if search_end > coarse_sample_index else baseline
    onset_level = baseline + 0.30 * max(local_peak - baseline, 0.0)

    candidate_region = amplitude_envelope[search_start:search_end]
    above_threshold = np.where(candidate_region >= onset_level)[0]
    if above_threshold.size == 0:
        onset_sample_index = coarse_sample_index
    else:
        onset_sample_index = search_start + int(above_threshold[0])

    return float(onset_sample_index / sample_rate)
