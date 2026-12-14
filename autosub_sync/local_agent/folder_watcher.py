"""Watch a downloads directory and automatically synchronize video + subtitle pairs."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from autosub_sync.core.aligner import AlignmentResult, align_subtitles
from autosub_sync.core.srt_processor import (
    apply_timing,
    load_subtitles,
    save_subtitles,
)

logger = logging.getLogger(__name__)

VIDEO_EXTS = {".mkv", ".mp4", ".avi", ".mov", ".webm"}
SUB_EXTS = {".srt", ".ass", ".ssa", ".vtt"}


def sync_file_pair(
    video_path: Path,
    sub_path: Path,
    *,
    output_path: Path | None = None,
    mode: str = "dual",
    vad_backend: str = "silero",
) -> tuple[AlignmentResult, Path]:
    """Synchronize a local video + subtitle pair and write a UTF-8 .synced.srt."""
    raw_bytes = sub_path.read_bytes()
    subs = load_subtitles(raw_bytes)
    result = align_subtitles(video_path, subs, mode=mode, vad_backend=vad_backend)
    synced = apply_timing(subs, offset_ms=result.offset_ms, scale=result.scale)

    target = output_path or sub_path.with_name(f"{sub_path.stem}.synced.srt")
    save_subtitles(synced, target)
    return result, target


class _SubtitlePairHandler(FileSystemEventHandler):
    def __init__(self, *, vad_backend: str = "silero") -> None:
        self.vad_backend = vad_backend
        self._processed: set[tuple[Path, Path]] = set()

    def on_created(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._handle_path(Path(str(event.src_path)))

    def on_moved(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._handle_path(Path(str(event.dest_path)))

    def _find_pair(self, path: Path) -> tuple[Path, Path] | None:
        if path.name.endswith(".synced.srt"):
            return None
        ext = path.suffix.lower()
        if ext in SUB_EXTS:
            for vext in VIDEO_EXTS:
                candidate = path.with_suffix(vext)
                if candidate.is_file():
                    return candidate, path
        elif ext in VIDEO_EXTS:
            for sext in SUB_EXTS:
                candidate = path.with_suffix(sext)
                if candidate.is_file() and not candidate.name.endswith(".synced.srt"):
                    return path, candidate
        return None

    def _handle_path(self, path: Path) -> None:
        pair = self._find_pair(path)
        if not pair or pair in self._processed:
            return

        # Debounce briefly so downloads/copies finish flushing to disk.
        time.sleep(1.5)
        video_path, sub_path = pair
        if not (video_path.is_file() and sub_path.is_file()):
            return

        self._processed.add(pair)
        try:
            result, out = sync_file_pair(
                video_path,
                sub_path,
                vad_backend=self.vad_backend,
            )
            print(
                f"[watcher] Synced {sub_path.name} -> {out.name} "
                f"(offset={result.offset_ms:+.0f}ms, scale={result.scale:.5f}, conf={result.confidence:.1f})"
            )
        except Exception as exc:
            logger.error("Failed to sync %s: %s", sub_path, exc)
            self._processed.discard(pair)


def watch_folder(
    directory: str | Path,
    *,
    vad_backend: str = "silero",
) -> None:
    """Start blocking directory watcher until Ctrl+C."""
    root = Path(directory).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {root}")

    handler = _SubtitlePairHandler(vad_backend=vad_backend)
    observer = Observer()
    observer.schedule(handler, str(root), recursive=True)
    observer.start()
    print(f"[watcher] Monitoring {root} (Ctrl+C to stop)...")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()
