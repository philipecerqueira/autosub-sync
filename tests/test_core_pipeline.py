"""Tests for core subtitle decoding, ffmpeg audio extraction, Silero ONNX, and alignment."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

import numpy as np
import pysubs2
import pytest

from autosub_sync.core.aligner import align_subtitles
from autosub_sync.core.audio_extractor import compute_opensubtitles_hash, extract_audio_window
from autosub_sync.core.srt_processor import (
    apply_timing,
    decode_subtitle_bytes,
    load_subtitles,
    serialize_subtitles,
)
from autosub_sync.core.vad_engine import SileroOnnxVAD, detect_speech_timeline


def _write_synthetic_speech_wav(
    path: Path,
    intervals_sec: list[tuple[float, float]],
    total_sec: float,
    sample_rate: int = 16000,
) -> None:
    """Create a WAV containing bandpass-friendly harmonic bursts at `intervals_sec`."""
    n_samples = int(total_sec * sample_rate)
    t = np.arange(n_samples, dtype=np.float32) / sample_rate
    # Modulated 440Hz + 880Hz + 1320Hz tone passes the 300-3400Hz voice bandpass filter.
    carrier = (
        0.4 * np.sin(2.0 * math.pi * 440.0 * t)
        + 0.3 * np.sin(2.0 * math.pi * 880.0 * t)
        + 0.2 * np.sin(2.0 * math.pi * 1320.0 * t)
    )
    audio = np.zeros(n_samples, dtype=np.float32)
    for start, end in intervals_sec:
        i0 = max(0, int(start * sample_rate))
        i1 = min(n_samples, int(end * sample_rate))
        audio[i0:i1] = carrier[i0:i1]

    pcm = np.clip(audio * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _build_subs(intervals_sec: list[tuple[float, float]]) -> pysubs2.SSAFile:
    subs = pysubs2.SSAFile()
    for idx, (s, e) in enumerate(intervals_sec, start=1):
        subs.events.append(
            pysubs2.SSAEvent(start=int(round(s * 1000)), end=int(round(e * 1000)), text=f"Line {idx}")
        )
    return subs


def test_ptbr_windows1252_decoding_and_utf8_output() -> None:
    srt_text = (
        "1\n"
        "00:00:01,000 --> 00:00:03,500\n"
        "Ação, coração, não é possível — ônibus!\n"
    )
    raw_cp1252 = srt_text.encode("cp1252")
    decoded = decode_subtitle_bytes(raw_cp1252)
    assert "Ação, coração, não é possível" in decoded

    subs = load_subtitles(raw_cp1252)
    shifted = apply_timing(subs, offset_ms=1500.0, scale=1.0)
    assert shifted.events[0].start == 2500
    assert shifted.events[0].end == 5000
    out_text = serialize_subtitles(shifted, fmt="srt")
    assert "coração" in out_text


def test_opensubtitles_hash_local_file(tmp_path: Path) -> None:
    video = tmp_path / "sample.bin"
    video.write_bytes(b"\x01\x02\x03\x04" * 50_000)  # 200 KB (> 128 KB minimum)
    v_hash, v_size = compute_opensubtitles_hash(video)
    assert len(v_hash) == 16
    assert v_size == 200_000


def test_fixed_offset_alignment_with_ffmpeg(tmp_path: Path) -> None:
    # Irregular dialogue cadence so cross-correlation has an unambiguous peak.
    true_intervals = [
        (4.0, 6.2),
        (8.5, 11.0),
        (13.0, 14.3),
        (17.5, 21.0),
        (23.0, 24.5),
        (29.0, 32.8),
        (35.0, 36.2),
        (40.0, 43.5),
    ]
    wav_path = tmp_path / "movie.wav"
    _write_synthetic_speech_wav(wav_path, true_intervals, total_sec=55.0)

    # Shift subtitles 3.2s too early (expected correction: +3200ms).
    misaligned = [(s - 3.2, e - 3.2) for s, e in true_intervals]
    subs = _build_subs(misaligned)

    extracted = extract_audio_window(wav_path, start_sec=0.0, duration_sec=50.0)
    assert extracted.size > 16000 * 40

    result = align_subtitles(
        wav_path,
        subs,
        mode="single",
        start_sec=0.0,
        window_sec=50.0,
        vad_backend="energy",
        check_framerate=False,
    )
    assert abs(result.offset_ms - 3200.0) <= 60.0
    assert result.is_reliable


def test_framerate_drift_alignment_dual_window(tmp_path: Path) -> None:
    # Simulate 300s movie where subtitles were authored at 25fps for a 23.976fps video.
    true_scale = 25.0 / 23.976
    true_offset_sec = 2.4

    base_pattern = [
        (0.0, 2.1),
        (4.5, 7.0),
        (10.0, 11.4),
        (15.0, 18.8),
        (22.0, 23.5),
        (28.0, 32.0),
        (35.5, 37.2),
        (42.0, 46.0),
    ]
    # Place dialogue clusters in both early (~30s) and late (~240s) regions.
    sub_intervals = (
        [(25.0 + s, 25.0 + e) for s, e in base_pattern]
        + [(225.0 + s, 225.0 + e) for s, e in base_pattern]
    )
    audio_intervals = [
        (s * true_scale + true_offset_sec, e * true_scale + true_offset_sec)
        for s, e in sub_intervals
    ]

    wav_path = tmp_path / "drift.wav"
    _write_synthetic_speech_wav(wav_path, audio_intervals, total_sec=310.0)
    subs = _build_subs(sub_intervals)

    result = align_subtitles(
        wav_path,
        subs,
        mode="dual",
        window_sec=60.0,
        vad_backend="energy",
        check_framerate=True,
    )
    assert abs(result.scale - true_scale) < 0.003
    assert abs(result.offset_ms - (true_offset_sec * 1000.0)) < 250.0
    assert result.windows_used == 2
    assert result.is_reliable


def test_silero_onnx_vad_loads_and_runs_without_torch() -> None:
    vad = SileroOnnxVAD(sample_rate=16000)
    silence = np.zeros(16000 * 2, dtype=np.float32)
    timeline = detect_speech_timeline(silence, sample_rate=16000, backend="silero", vad_instance=vad)
    assert timeline.shape == (200,)
    assert float(timeline.sum()) == 0.0
