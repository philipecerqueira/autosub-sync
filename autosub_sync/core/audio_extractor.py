"""FFmpeg/FFprobe audio extraction and OpenSubtitles file hashing."""

from __future__ import annotations

import json
import os
import struct
import subprocess
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
_HASH_CHUNK_SIZE = 65536


def is_http_source(source: str | Path) -> bool:
    s = str(source)
    return s.startswith("http://") or s.startswith("https://")


def _safe_media_arg(source: str | Path) -> str:
    """Prevent ffmpeg/ffprobe option injection from filenames starting with '-'."""
    if is_http_source(source):
        return str(source)
    return str(Path(source).resolve())


def probe_duration(source: str | Path, timeout: float = 15.0) -> float | None:
    """Return media duration in seconds via ffprobe, or None if unavailable."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        _safe_media_arg(source),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=True,
        )
        data = json.loads(proc.stdout)
        raw = data.get("format", {}).get("duration")
        return float(raw) if raw is not None else None
    except (subprocess.SubprocessError, ValueError, KeyError, OSError):
        return None


def compute_opensubtitles_hash(path: str | Path) -> tuple[str, int]:
    """Compute the standard OpenSubtitles 64-bit hash and byte size for a local file."""
    file_path = Path(path)
    file_size = os.path.getsize(file_path)
    if file_size < _HASH_CHUNK_SIZE * 2:
        raise ValueError(f"File too small for OpenSubtitles hash: {file_size} bytes")

    longlong_format = "<q"
    bytesize = struct.calcsize(longlong_format)
    hash_val = file_size

    with file_path.open("rb") as f:
        for _ in range(_HASH_CHUNK_SIZE // bytesize):
            (val,) = struct.unpack(longlong_format, f.read(bytesize))
            hash_val = (hash_val + val) & 0xFFFFFFFFFFFFFFFF

        f.seek(max(0, file_size - _HASH_CHUNK_SIZE), os.SEEK_SET)
        for _ in range(_HASH_CHUNK_SIZE // bytesize):
            (val,) = struct.unpack(longlong_format, f.read(bytesize))
            hash_val = (hash_val + val) & 0xFFFFFFFFFFFFFFFF

    return f"{hash_val:016x}", file_size


def extract_audio_window(
    source: str | Path,
    start_sec: float,
    duration_sec: float,
    sample_rate: int = SAMPLE_RATE,
    bandpass: bool = True,
    timeout: float = 45.0,
) -> np.ndarray:
    """Extract a mono float32 [-1, 1] audio window directly from ffmpeg stdout."""
    start_sec = max(0.0, float(start_sec))
    duration_sec = max(1.0, float(duration_sec))

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        # Putting -ss before -i enables fast keyframe / HTTP Range seeking.
        "-ss",
        f"{start_sec:.3f}",
        "-t",
        f"{duration_sec:.3f}",
    ]
    if is_http_source(source):
        cmd += ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "2"]

    cmd += [
        "-i",
        _safe_media_arg(source),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
    ]
    if bandpass:
        cmd += ["-af", "highpass=f=300,lowpass=f=3400"]

    cmd += ["-f", "s16le", "pipe:1"]

    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg audio extraction failed ({proc.returncode}): {err}")

    pcm = np.frombuffer(proc.stdout, dtype="<i2")
    if pcm.size == 0:
        raise RuntimeError(f"ffmpeg returned empty audio for {source} at {start_sec}s")
    return pcm.astype(np.float32) / 32768.0
