"""Subtitle decoding (PT-BR encoding safe), parsing, timing shifts, and timelines."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

import pysubs2
from charset_normalizer import from_bytes

if TYPE_CHECKING:
    import numpy as np


def decode_subtitle_bytes(raw: bytes) -> str:
    """Decode subtitle bytes safely to UTF-8 str, handling Windows-1252 / ISO-8859-1."""
    if not raw:
        return ""
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass

    matches = from_bytes(raw)
    best = matches.best()
    if best is not None and best.encoding:
        # charset-normalizer ties cp1250 ahead of cp1252 alphabetically on short PT-BR samples.
        cp1252_match = next((m for m in matches if m.encoding == "cp1252"), None)
        if cp1252_match is not None and (
            best.coherence < 0.5 or cp1252_match.coherence >= best.coherence - 0.15
        ):
            chosen = "cp1252"
        else:
            chosen = best.encoding
        try:
            return raw.decode(chosen)
        except (UnicodeDecodeError, LookupError):
            pass

    return raw.decode("cp1252", errors="replace")


def subtitle_content_hash(content: bytes | str) -> str:
    """Return stable SHA-256 hex digest (first 24 chars) for subtitle content."""
    data = content.encode("utf-8") if isinstance(content, str) else content
    return hashlib.sha256(data).hexdigest()[:24]


def load_subtitles(source: str | Path | bytes, fmt: str | None = None) -> pysubs2.SSAFile:
    """Load subtitles from a file path or raw bytes with automatic encoding detection."""
    if isinstance(source, (str, Path)):
        raw = Path(source).read_bytes()
    else:
        raw = source
    text = decode_subtitle_bytes(raw)
    return pysubs2.SSAFile.from_string(text, format_=fmt)


def apply_timing(
    subs: pysubs2.SSAFile,
    offset_ms: float,
    scale: float = 1.0,
) -> pysubs2.SSAFile:
    """Return a copy of `subs` transformed by `t_new = round(t * scale + offset_ms)`."""
    out = copy.deepcopy(subs)
    for event in out.events:
        if event.is_comment:
            continue
        new_start = max(0, int(round(event.start * scale + offset_ms)))
        new_end = max(new_start + 100, int(round(event.end * scale + offset_ms)))
        event.start = new_start
        event.end = new_end
    return out


def serialize_subtitles(subs: pysubs2.SSAFile, fmt: str = "srt") -> str:
    """Serialize subtitles to a UTF-8 string (default SRT)."""
    return subs.to_string(fmt)


def save_subtitles(subs: pysubs2.SSAFile, path: str | Path, fmt: str | None = None) -> Path:
    """Write subtitles as UTF-8 to disk."""
    target = Path(path)
    inferred = fmt or target.suffix.lstrip(".").lower() or "srt"
    if inferred not in ("srt", "vtt", "ass", "ssa"):
        inferred = "srt"
    target.write_text(serialize_subtitles(subs, fmt=inferred), encoding="utf-8")
    return target


def subtitles_to_timeline(
    subs: pysubs2.SSAFile,
    start_sec: float,
    duration_sec: float,
    resolution_ms: int = 10,
    scale: float = 1.0,
) -> np.ndarray:
    """Rasterize subtitle intervals into a binary float32 array over [start_sec, start_sec + duration_sec]."""
    import numpy as np

    n_bins = int(round(duration_sec * 1000.0 / resolution_ms))
    timeline = np.zeros(max(0, n_bins), dtype=np.float32)
    if n_bins <= 0:
        return timeline

    win_start_ms = start_sec * 1000.0
    win_end_ms = (start_sec + duration_sec) * 1000.0

    for event in subs.events:
        if event.is_comment or not event.plaintext.strip():
            continue
        ev_start = event.start * scale
        ev_end = event.end * scale
        if ev_end <= win_start_ms or ev_start >= win_end_ms:
            continue
        i0 = max(0, int((ev_start - win_start_ms) // resolution_ms))
        i1 = min(n_bins, int((ev_end - win_start_ms) // resolution_ms) + 1)
        if i1 > i0:
            timeline[i0:i1] = 1.0

    return timeline


def subtitle_span_seconds(subs: pysubs2.SSAFile) -> tuple[float, float]:
    """Return (first_dialogue_sec, last_dialogue_sec) in the subtitle file."""
    starts = [e.start for e in subs.events if not e.is_comment and e.plaintext.strip()]
    ends = [e.end for e in subs.events if not e.is_comment and e.plaintext.strip()]
    if not starts or not ends:
        return 0.0, 0.0
    return min(starts) / 1000.0, max(ends) / 1000.0


def find_dialogue_rich_start(
    subs: pysubs2.SSAFile,
    target_sec: float,
    window_sec: float,
    min_sec: float = 0.0,
    max_sec: float | None = None,
    search_radius_sec: float = 180.0,
    step_sec: float = 30.0,
) -> float:
    """Pick a window start near `target_sec` that contains the densest subtitle dialogue."""
    low = max(min_sec, target_sec - search_radius_sec)
    high = target_sec + search_radius_sec
    if max_sec is not None:
        high = min(high, max(min_sec, max_sec - window_sec))
    if high <= low:
        return max(min_sec, target_sec)

    best_start = max(low, min(target_sec, high))
    best_density = -1.0

    pos = low
    while pos <= high + 1e-6:
        tl = subtitles_to_timeline(subs, pos, window_sec, resolution_ms=100)
        density = float(tl.mean()) if tl.size else 0.0
        # Slight preference for staying close to target_sec when densities tie.
        score = density - 0.0001 * abs(pos - target_sec)
        if score > best_density:
            best_density = score
            best_start = pos
        pos += step_sec

    return best_start
