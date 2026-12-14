"""Command-line interface for autosub-sync (sync, watch, mpv, serve)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def _cmd_sync(args: argparse.Namespace) -> int:
    from autosub_sync.local_agent.folder_watcher import sync_file_pair

    result, out_path = sync_file_pair(
        Path(args.video),
        Path(args.subtitle),
        output_path=Path(args.output) if args.output else None,
        mode=args.mode,
        vad_backend=args.vad,
    )
    print(f"Output:     {out_path}")
    print(f"Offset:     {result.offset_ms:+.1f} ms ({result.offset_ms / 1000.0:+.2f} s)")
    print(f"Scale:      {result.scale:.6f}")
    print(f"Confidence: {result.confidence:.2f} (reliable={result.is_reliable})")
    print(f"Speech:     {result.speech_seconds:.1f}s across {result.windows_used} window(s)")
    return 0


def _cmd_watch(args: argparse.Namespace) -> int:
    from autosub_sync.local_agent.folder_watcher import watch_folder

    watch_folder(
        args.directory,
        vad_backend=args.vad,
    )
    return 0


def _cmd_mpv(args: argparse.Namespace) -> int:
    from autosub_sync.local_agent.mpv_ipc import sync_active_mpv, watch_mpv_session

    if args.watch:
        watch_mpv_session(
            socket_path=args.socket,
            window_sec=args.window,
            vad_backend=args.vad,
            resync_interval=args.resync_interval,
            ui_port=args.ui_port,
        )
        return 0

    result = sync_active_mpv(
        socket_path=args.socket,
        sub_path=args.sub,
        imdb_id=args.imdb,
        media_type=args.media_type,
        lang=args.lang,
        window_sec=args.window,
        vad_backend=args.vad,
    )
    status = "synced" if result.is_reliable else "skipped (low confidence)"
    print(
        f"MPV {status}: offset={result.offset_ms:+.1f}ms, "
        f"scale={result.scale:.6f}, confidence={result.confidence:.2f}"
    )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    if args.public_url:
        os.environ["ADDON_PUBLIC_URL"] = args.public_url
    uvicorn.run(
        "autosub_sync.cloud_addon.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="autosub-sync",
        description="Automatic subtitle synchronization engine + Stremio addon.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_sync = subparsers.add_parser("sync", help="Synchronize a local video and subtitle file")
    p_sync.add_argument("video", help="Path to video file (.mkv, .mp4, etc.)")
    p_sync.add_argument("subtitle", help="Path to subtitle file (.srt, .ass, .vtt)")
    p_sync.add_argument("-o", "--output", help="Output subtitle path (default: <stem>.synced.srt)")
    p_sync.add_argument("--mode", choices=("auto", "single", "dual"), default="dual")
    p_sync.add_argument("--vad", choices=("silero", "energy"), default="silero")
    p_sync.set_defaults(func=_cmd_sync)

    p_watch = subparsers.add_parser("watch", help="Monitor a folder and auto-sync video+sub pairs")
    p_watch.add_argument("directory", help="Directory to watch recursively")
    p_watch.add_argument("--vad", choices=("silero", "energy"), default="silero")
    p_watch.set_defaults(func=_cmd_watch)

    p_mpv = subparsers.add_parser("mpv", help="Sync subtitles live in MPV (incl. Stremio streams)")
    p_mpv.add_argument("--socket", default="/tmp/mpvsocket", help="MPV IPC socket path")
    p_mpv.add_argument("--sub", help="Local subtitle file to sync/attach")
    p_mpv.add_argument("--imdb", help="IMDb ID (e.g. tt0133093 or tt0903747:1:1) to fetch sub")
    p_mpv.add_argument("--media-type", choices=("movie", "series"), default="movie")
    p_mpv.add_argument("--lang", default="pob", help="Preferred 3-letter language code (default: pob)")
    p_mpv.add_argument("--window", type=float, default=60.0, help="Audio sample window in seconds")
    p_mpv.add_argument("--vad", choices=("silero", "energy"), default="silero")
    p_mpv.add_argument("--watch", action="store_true", help="Continuously watch MPV for new files")
    p_mpv.add_argument(
        "--resync-interval",
        type=float,
        default=120.0,
        help="Seconds between automatic re-syncs in --watch mode (0 to disable)",
    )
    p_mpv.add_argument(
        "--ui-port",
        type=int,
        default=8765,
        help="Local HTTP port for manual sync button in --watch mode (0 to disable)",
    )
    p_mpv.set_defaults(func=_cmd_mpv)

    p_serve = subparsers.add_parser("serve", help="Run the Stremio cloud addon server")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--public-url", help="Public base URL for subtitle download links")
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
