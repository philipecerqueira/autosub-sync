"""FFT cross-correlation alignment for fixed offset and framerate drift."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pysubs2
from scipy import signal

from autosub_sync.core.audio_extractor import (
    SAMPLE_RATE,
    extract_audio_window,
    is_http_source,
    probe_duration,
)
from autosub_sync.core.srt_processor import (
    find_dialogue_rich_start,
    subtitle_span_seconds,
    subtitles_to_timeline,
)
from autosub_sync.core.vad_engine import SileroOnnxVAD, detect_speech_timeline

# Common cinema/PAL/NTSC framerate conversion ratios.
COMMON_SCALES: tuple[float, ...] = (
    1.0,
    23.976 / 25.0,
    25.0 / 23.976,
    24.0 / 23.976,
    23.976 / 24.0,
    25.0 / 24.0,
    24.0 / 25.0,
)


@dataclass(frozen=True)
class AlignmentResult:
    """Result of aligning subtitles against audio: t_audio = scale * t_sub + offset_ms."""

    offset_ms: float
    scale: float
    confidence: float
    speech_seconds: float
    windows_used: int

    @property
    def is_reliable(self) -> bool:
        return self.confidence >= 3.5 and self.speech_seconds >= 3.0


def correlate_timelines(
    audio_activity: np.ndarray,
    sub_activity_padded: np.ndarray,
    pad_sec: float,
    resolution_ms: int = 10,
) -> tuple[float, float]:
    """Compute (offset_ms, z_score_confidence) using FFT cross-correlation.

    `audio_activity` covers [t0, t0 + W].
    `sub_activity_padded` covers [t0 - pad_sec, t0 + W + pad_sec].
    Positive offset_ms means subtitles are too early and must be shifted forward.
    """
    if audio_activity.size < 10 or sub_activity_padded.size < audio_activity.size:
        return 0.0, 0.0

    a = audio_activity.astype(np.float32)
    b = sub_activity_padded.astype(np.float32)
    a_std = float(a.std())
    b_std = float(b.std())
    if a_std < 1e-6 or b_std < 1e-6:
        return 0.0, 0.0

    a = (a - float(a.mean())) / a_std
    b = (b - float(b.mean())) / b_std

    corr = signal.correlate(a, b, mode="full", method="fft")

    pad_frames = int(round(pad_sec * 1000.0 / resolution_ms))
    # lag_frames = pad_frames + (k - (len(b) - 1)), restricted to [-pad_frames, +pad_frames]
    k_min = (len(b) - 1) - 2 * pad_frames
    k_max = len(b) - 1
    k_min = max(0, k_min)
    k_max = min(len(corr) - 1, k_max)
    if k_max <= k_min:
        return 0.0, 0.0

    valid = corr[k_min : k_max + 1]
    best_rel = int(np.argmax(valid))
    peak = float(valid[best_rel])
    mean = float(valid.mean())
    std = float(valid.std())
    z_score = (peak - mean) / std if std > 1e-6 else 0.0

    best_k = k_min + best_rel
    lag_frames = pad_frames + (best_k - (len(b) - 1))
    offset_ms = float(lag_frames * resolution_ms)
    return offset_ms, z_score


def align_window_to_subtitles(
    audio_activity: np.ndarray,
    subs: pysubs2.SSAFile,
    window_start_sec: float,
    window_duration_sec: float,
    resolution_ms: int = 10,
    max_offset_sec: float = 60.0,
    scales: tuple[float, ...] = (1.0,),
) -> AlignmentResult:
    """Align a single pre-computed audio VAD timeline against subtitles."""
    speech_sec = float(audio_activity.sum()) * (resolution_ms / 1000.0)
    if speech_sec < 2.0:
        return AlignmentResult(0.0, 1.0, 0.0, speech_sec, 1)

    best_offset = 0.0
    best_scale = 1.0
    best_conf = -1.0

    # Account for scale shifting the subtitle time that corresponds to window_start_sec.
    for scale in scales:
        sub_tl = subtitles_to_timeline(
            subs,
            start_sec=window_start_sec - max_offset_sec,
            duration_sec=window_duration_sec + 2.0 * max_offset_sec,
            resolution_ms=resolution_ms,
            scale=scale,
        )
        offset_ms, conf = correlate_timelines(
            audio_activity,
            sub_tl,
            pad_sec=max_offset_sec,
            resolution_ms=resolution_ms,
        )
        # Prefer scale=1.0 slightly when confidence is essentially tied.
        adjusted_conf = conf + (0.15 if abs(scale - 1.0) < 1e-6 else 0.0)
        if adjusted_conf > best_conf:
            best_conf = adjusted_conf
            best_offset = offset_ms
            best_scale = scale

    # Report raw confidence without the tiny tie-breaker bonus.
    reported_conf = max(0.0, best_conf - (0.15 if abs(best_scale - 1.0) < 1e-6 else 0.0))
    return AlignmentResult(
        offset_ms=best_offset,
        scale=best_scale,
        confidence=reported_conf,
        speech_seconds=speech_sec,
        windows_used=1,
    )


def align_subtitles(
    media_source: str | Path,
    subs: pysubs2.SSAFile,
    mode: str = "auto",
    start_sec: float | None = None,
    window_sec: float = 90.0,
    max_offset_sec: float = 60.0,
    resolution_ms: int = 10,
    vad_backend: str = "silero",
    check_framerate: bool = True,
    bandpass: bool = True,
) -> AlignmentResult:
    """Synchronize `subs` to `media_source` (local file or HTTP stream).

    Modes:
    - "single": fast single window (ideal for live torrent streaming via MPV).
    - "dual": early (~10%) + late (~85%) windows with framerate drift estimation.
    - "auto": "single" for HTTP streams unless duration is probed and local, else "dual".
    """
    duration = probe_duration(media_source)
    sub_start, sub_end = subtitle_span_seconds(subs)
    effective_duration = duration or sub_end

    if mode == "auto":
        # Avoid seeking to 85% of a torrent stream on localhost:11470.
        mode = "single" if is_http_source(media_source) else "dual"

    vad_instance = SileroOnnxVAD(sample_rate=SAMPLE_RATE) if vad_backend == "silero" else None

    if mode == "single" or effective_duration < window_sec * 3.0:
        win_len = min(window_sec, max(15.0, effective_duration * 0.8)) if effective_duration else window_sec
        if start_sec is None:
            anchor = effective_duration * 0.10 if effective_duration > 0 else sub_start
            win_start = find_dialogue_rich_start(
                subs,
                target_sec=anchor,
                window_sec=win_len,
                max_sec=effective_duration or None,
            )
        else:
            win_start = max(0.0, start_sec)

        audio = extract_audio_window(
            media_source, win_start, win_len, sample_rate=SAMPLE_RATE, bandpass=bandpass
        )
        vad_tl = detect_speech_timeline(
            audio,
            sample_rate=SAMPLE_RATE,
            resolution_ms=resolution_ms,
            backend=vad_backend,
            vad_instance=vad_instance,
        )
        scales = COMMON_SCALES if (check_framerate and win_len <= 90.0) else (1.0,)
        return align_window_to_subtitles(
            vad_tl,
            subs,
            window_start_sec=win_start,
            window_duration_sec=len(audio) / SAMPLE_RATE,
            resolution_ms=resolution_ms,
            max_offset_sec=max_offset_sec,
            scales=scales,
        )

    # Dual-window mode: pick dialogue-rich windows near 10% and 85%.
    # Use 60-90s windows so moderate FPS drift does not smear the correlation peak.
    win_len = min(window_sec, 90.0)
    early_start = find_dialogue_rich_start(
        subs,
        target_sec=effective_duration * 0.10,
        window_sec=win_len,
        min_sec=0.0,
        max_sec=effective_duration * 0.45,
    )
    late_start = find_dialogue_rich_start(
        subs,
        target_sec=effective_duration * 0.85,
        window_sec=win_len,
        min_sec=effective_duration * 0.55,
        max_sec=effective_duration,
    )

    audio_early = extract_audio_window(
        media_source, early_start, win_len, sample_rate=SAMPLE_RATE, bandpass=bandpass
    )
    vad_early = detect_speech_timeline(
        audio_early,
        sample_rate=SAMPLE_RATE,
        resolution_ms=resolution_ms,
        backend=vad_backend,
        vad_instance=vad_instance,
    )
    audio_late = extract_audio_window(
        media_source, late_start, win_len, sample_rate=SAMPLE_RATE, bandpass=bandpass
    )
    vad_late = detect_speech_timeline(
        audio_late,
        sample_rate=SAMPLE_RATE,
        resolution_ms=resolution_ms,
        backend=vad_backend,
        vad_instance=vad_instance,
    )

    candidate_scales = COMMON_SCALES if check_framerate else (1.0,)
    best_pair: tuple[float, float, float, float, float] | None = None
    # Tuple: (combined_score, coarse_scale, off_early_ms, off_late_ms, avg_conf)

    # Evaluate each candidate scale jointly across early and late windows.
    # For the true scale, early and late residual offsets agree closely and both peaks are strong.
    for scale in candidate_scales:
        r1 = align_window_to_subtitles(
            vad_early,
            subs,
            window_start_sec=early_start,
            window_duration_sec=len(audio_early) / SAMPLE_RATE,
            resolution_ms=resolution_ms,
            max_offset_sec=max_offset_sec,
            scales=(scale,),
        )
        r2 = align_window_to_subtitles(
            vad_late,
            subs,
            window_start_sec=late_start,
            window_duration_sec=len(audio_late) / SAMPLE_RATE,
            resolution_ms=resolution_ms,
            max_offset_sec=max_offset_sec,
            scales=(scale,),
        )
        avg_conf = 0.5 * (r1.confidence + r2.confidence)
        # Small bonus when both windows agree on residual offset within 2s.
        diff_sec = abs(r2.offset_ms - r1.offset_ms) / 1000.0
        consistency_bonus = max(0.0, 2.0 - diff_sec) * 0.5
        scale_prior = 0.25 if abs(scale - 1.0) < 1e-6 else 0.0
        score = avg_conf + consistency_bonus + scale_prior
        if best_pair is None or score > best_pair[0]:
            best_pair = (score, scale, r1.offset_ms, r2.offset_ms, avg_conf)

    assert best_pair is not None
    _, coarse_scale, off1_ms, off2_ms, avg_conf = best_pair
    total_speech = (float(vad_early.sum()) + float(vad_late.sum())) * (resolution_ms / 1000.0)

    # Fine linear regression across window midpoints to catch slight non-standard drift.
    t1_ms = (early_start + 0.5 * (len(audio_early) / SAMPLE_RATE)) * 1000.0
    t2_ms = (late_start + 0.5 * (len(audio_late) / SAMPLE_RATE)) * 1000.0
    # Corresponding original subtitle timestamps before coarse_scale:
    # t_audio = coarse_scale * t_sub + off => t_sub = (t_audio - off) / coarse_scale
    s1_ms = (t1_ms - off1_ms) / coarse_scale
    s2_ms = (t2_ms - off2_ms) / coarse_scale

    if check_framerate and abs(s2_ms - s1_ms) > 60_000.0 and abs(off2_ms - off1_ms) <= 10_000.0:
        refined_scale = (t2_ms - t1_ms) / (s2_ms - s1_ms)
        if 0.90 <= refined_scale <= 1.10:
            # Snap to exact 1.0 if residual drift across the entire movie is negligible (<150ms).
            if abs(refined_scale - 1.0) * effective_duration * 1000.0 < 150.0:
                final_scale = 1.0
                final_offset_ms = 0.5 * (
                    (t1_ms - s1_ms) + (t2_ms - s2_ms)
                )
            else:
                final_scale = refined_scale
                final_offset_ms = t1_ms - final_scale * s1_ms
        else:
            final_scale = coarse_scale
            final_offset_ms = 0.5 * (off1_ms + off2_ms)
    else:
        final_scale = coarse_scale
        final_offset_ms = 0.5 * (off1_ms + off2_ms)

    return AlignmentResult(
        offset_ms=round(final_offset_ms, 1),
        scale=round(final_scale, 6),
        confidence=round(avg_conf, 2),
        speech_seconds=round(total_speech, 2),
        windows_used=2,
    )
