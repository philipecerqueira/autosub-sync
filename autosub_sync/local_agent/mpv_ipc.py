"""Real-time MPV JSON IPC bridge for Stremio Desktop external player streams."""

from __future__ import annotations

import asyncio
import html
import json
import re
import socket
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from autosub_sync.cloud_addon.provider import (
    StremioOpenSubtitlesProvider,
    SubtitleCandidate,
    fetch_subtitle_bytes,
)
from autosub_sync.cloud_addon.release_matcher import score_release_match
from autosub_sync.core.aligner import AlignmentResult, align_subtitles
from autosub_sync.core.audio_extractor import is_http_source
from autosub_sync.core.srt_processor import (
    apply_timing,
    load_subtitles,
    save_subtitles,
)


class MpvIpcClient:
    """Minimal stdlib JSON IPC client for MPV (`--input-ipc-server=/tmp/mpvsocket`)."""

    def __init__(self, socket_path: str = "/tmp/mpvsocket", timeout: float = 5.0) -> None:
        self.socket_path = socket_path
        self.timeout = timeout
        self._req_id = 0

    def command(self, *args: Any) -> Any:
        self._req_id += 1
        req_id = self._req_id
        payload = json.dumps({"command": list(args), "request_id": req_id}) + "\n"

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(self.timeout)
            sock.connect(self.socket_path)
            sock.sendall(payload.encode("utf-8"))

            buf = b""
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if not line.strip():
                        continue
                    msg = json.loads(line.decode("utf-8"))
                    if msg.get("request_id") == req_id:
                        if msg.get("error") != "success":
                            raise RuntimeError(f"MPV IPC error: {msg.get('error')}")
                        return msg.get("data")

        raise RuntimeError("MPV IPC closed before responding")

    def get_property(self, name: str) -> Any:
        return self.command("get_property", name)

    def set_property(self, name: str, value: Any) -> Any:
        return self.command("set_property", name, value)

    def show_text(self, message: str, duration_ms: int = 3500) -> None:
        try:
            self.command("show-text", message, duration_ms)
        except RuntimeError:
            pass


def _find_active_external_sub(client: MpvIpcClient) -> Path | None:
    tracks = client.get_property("track-list") or []
    for track in tracks:
        if track.get("type") == "sub" and track.get("selected") and track.get("external-filename"):
            candidate = Path(track["external-filename"])
            if candidate.is_file():
                return candidate
    return None


async def _fetch_best_subtitle_for_imdb(
    imdb_id: str,
    media_type: str,
    filename: str | None,
    lang: str,
) -> tuple[SubtitleCandidate, bytes]:
    provider = StremioOpenSubtitlesProvider()
    candidates = await provider.search(
        media_type,
        imdb_id,
        filename=filename,
        languages=(lang, "pob", "por", "eng"),
    )
    if not candidates:
        raise RuntimeError(f"No subtitles found for {imdb_id} ({lang})")

    candidates.sort(
        key=lambda c: (
            0 if c.lang == lang else 1,
            -score_release_match(filename, c.release_name or c.filename),
        )
    )
    best = candidates[0]
    raw = await fetch_subtitle_bytes(best.url, headers=best.headers)
    return best, raw


def sync_active_mpv(
    *,
    socket_path: str = "/tmp/mpvsocket",
    sub_path: str | Path | None = None,
    imdb_id: str | None = None,
    media_type: str = "movie",
    lang: str = "pob",
    window_sec: float = 60.0,
    vad_backend: str = "silero",
    min_delta_ms: float = 0.0,
) -> AlignmentResult:
    """Sync the currently playing MPV media (including Stremio http://127.0.0.1:11470 streams)."""
    client = MpvIpcClient(socket_path=socket_path)
    media_path = str(client.get_property("path") or "")
    if not media_path:
        raise RuntimeError("MPV is not playing any media.")

    media_title = str(client.get_property("media-title") or Path(media_path).name)
    try:
        time_pos = float(client.get_property("time-pos") or 0.0)
    except RuntimeError:
        time_pos = 0.0
    try:
        duration = float(client.get_property("duration") or 0.0)
    except RuntimeError:
        duration = 0.0

    selected_candidate: SubtitleCandidate | None = None
    active_sub_file: Path | None = Path(sub_path) if sub_path else _find_active_external_sub(client)

    # Stremio external player does not forward addon subtitles to MPV; fetch & attach if imdb_id is given.
    if active_sub_file is None:
        if not imdb_id:
            raise RuntimeError(
                "No external subtitle loaded in MPV. Pass --sub <file.srt> or --imdb <tt...> "
                "(Stremio does not pass addon subtitles to external players)."
            )
        client.show_text(f"AutoSub Sync: fetching {lang} subtitle...")
        selected_candidate, raw_bytes = asyncio.run(
            _fetch_best_subtitle_for_imdb(imdb_id, media_type, media_title, lang)
        )
        tmp_dir = (Path(tempfile.gettempdir()) / "autosub_sync").resolve()
        tmp_dir.mkdir(parents=True, exist_ok=True)
        safe_imdb = re.sub(r"[^A-Za-z0-9_-]", "_", imdb_id)[:48]
        safe_sub = re.sub(r"[^A-Za-z0-9_-]", "_", selected_candidate.external_sub_id)[:64]
        active_sub_file = (tmp_dir / f"{safe_imdb}_{safe_sub}.srt").resolve()
        if not active_sub_file.is_relative_to(tmp_dir):
            raise ValueError("Unsafe temporary subtitle path")
        subs_initial = load_subtitles(raw_bytes)
        save_subtitles(subs_initial, active_sub_file)
        client.command("sub-add", str(active_sub_file), "select")
    else:
        raw_bytes = active_sub_file.read_bytes()

    subs = load_subtitles(raw_bytes)
    client.show_text("AutoSub Sync: analyzing audio...")

    # For Stremio HTTP/torrent streams, sample right around playback-time so bytes are already buffered.
    streaming = is_http_source(media_path)

    def _window_start(win: float) -> float | None:
        if not streaming:
            return None
        start = max(0.0, time_pos - 10.0)
        if duration > win:
            start = min(start, duration - win)
        return max(0.0, start)

    result = align_subtitles(
        media_path,
        subs,
        mode="single" if streaming else "dual",
        start_sec=_window_start(window_sec),
        window_sec=window_sec,
        vad_backend=vad_backend,
        check_framerate=not streaming,
    )

    if not result.is_reliable and window_sec < 180.0:
        # Short windows on laugh-track sitcoms or quiet scenes can miss the 3.5 confidence floor.
        expanded_win = max(window_sec * 3.0, 180.0)
        client.show_text(f"AutoSub Sync: expanding window to {int(expanded_win)}s...")
        retry = align_subtitles(
            media_path,
            subs,
            mode="single" if streaming else "dual",
            start_sec=_window_start(expanded_win),
            window_sec=expanded_win,
            vad_backend=vad_backend,
            check_framerate=not streaming,
        )
        if retry.confidence > result.confidence:
            result = retry

    if not result.is_reliable:
        msg = f"AutoSub Sync: low confidence ({result.confidence:.1f}), skipping"
        client.show_text(msg)
        return result

    if abs(result.scale - 1.0) > 1e-4:
        # sub-delay alone cannot fix framerate drift; write a rescaled temp SRT and load it.
        tmp_dir = (Path(tempfile.gettempdir()) / "autosub_sync").resolve()
        tmp_dir.mkdir(parents=True, exist_ok=True)
        safe_stem = re.sub(r"[^A-Za-z0-9_-]", "_", active_sub_file.stem)[:80] or "sub"
        scaled_path = (tmp_dir / f"{safe_stem}.synced.srt").resolve()
        if not scaled_path.is_relative_to(tmp_dir):
            raise ValueError("Unsafe temporary subtitle path")
        save_subtitles(apply_timing(subs, result.offset_ms, result.scale), scaled_path)
        client.command("sub-add", str(scaled_path), "select")
        client.set_property("sub-delay", 0.0)
    else:
        new_delay = round(result.offset_ms / 1000.0, 3)
        if min_delta_ms > 0.0:
            try:
                current_delay = float(client.get_property("sub-delay") or 0.0)
            except RuntimeError:
                current_delay = 0.0
            if abs(new_delay - current_delay) * 1000.0 < min_delta_ms:
                return result
        client.set_property("sub-delay", new_delay)

    client.show_text(
        f"AutoSub Sync: {result.offset_ms / 1000.0:+.2f}s "
        f"(scale {result.scale:.4f}, conf {result.confidence:.1f})"
    )

    return result


def start_control_server(
    port: int,
    get_status: Callable[[], str],
    trigger_sync: Callable[[], str],
) -> ThreadingHTTPServer:
    """Start a minimal local-only HTTP page with a manual 'Sincronizar agora' button."""

    class _Handler(BaseHTTPRequestHandler):
        def _render(self, status_text: str) -> bytes:
            safe = html.escape(status_text)
            return (
                "<!doctype html><html lang='pt-BR'><head><meta charset='utf-8'>"
                "<meta name='viewport' content='width=device-width,initial-scale=1'>"
                "<meta name='color-scheme' content='dark light'>"
                "<title>AutoSub Sync</title>"
                "<style>"
                ":root{--bg:#f2faf5;--text:#071f12;--btn:#0f8a43;--btn-hover:#0a6e34;--btn-text:#fff;"
                "color-scheme:light dark;font-family:system-ui,sans-serif}"
                "@media (prefers-color-scheme:dark){:root{"
                "--bg:#050a07;--text:#e2fbe8;--btn:#00c853;--btn-hover:#18e06b;--btn-text:#03150a}}"
                "body{display:grid;place-items:center;min-height:100svh;margin:0;padding:1rem;"
                "background:var(--bg);color:var(--text)}"
                "main{text-align:center;max-width:26rem;width:100%}"
                "button{font:600 1.15rem system-ui,sans-serif;padding:.9rem 1.8rem;"
                "border-radius:.75rem;border:0;cursor:pointer;background:var(--btn);color:var(--btn-text)}"
                "button:hover{background:var(--btn-hover)}"
                "p{opacity:.85;line-height:1.5;word-break:break-word}"
                "</style></head><body><main>"
                "<h1>AutoSub Sync</h1>"
                f"<p>{safe}</p>"
                "<form method='post' action='/sync'>"
                "<button type='submit'>Sincronizar agora</button>"
                "</form></main></body></html>"
            ).encode("utf-8")

        def do_GET(self) -> None:  # noqa: N802
            body = self._render(get_status())
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/sync":
                self.send_error(404)
                return
            sec_fetch_site = (self.headers.get("Sec-Fetch-Site") or "").lower()
            origin = self.headers.get("Origin")
            bound_port = self.server.server_address[1]
            allowed_origins = {f"http://127.0.0.1:{bound_port}", f"http://localhost:{bound_port}"}
            if sec_fetch_site == "cross-site" or (origin is not None and origin not in allowed_origins):
                self.send_error(403, "Cross-origin POST blocked")
                return
            trigger_sync()
            self.send_response(303)
            self.send_header("Location", "/")
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def watch_mpv_session(
    *,
    socket_path: str = "/tmp/mpvsocket",
    window_sec: float = 60.0,
    vad_backend: str = "silero",
    resync_interval: float = 120.0,
    min_delta_ms: float = 250.0,
    ui_port: int = 8765,
) -> None:
    """Watch MPV IPC, auto-resync on file load / seeks / commercial breaks, and expose a manual button."""
    client = MpvIpcClient(socket_path=socket_path)
    sync_lock = threading.Lock()
    last_key: tuple[str, str] | None = None
    last_sync_pos: float | None = None
    last_seen_pos: float | None = None
    status_text = "Aguardando MPV com vídeo e legenda..."

    def _run_sync(*, manual: bool, sub_file: Path | None = None, apply_delta_guard: bool = False) -> str:
        nonlocal last_sync_pos, status_text
        if not sync_lock.acquire(blocking=False):
            return "Sincronização já em andamento..."
        try:
            res = sync_active_mpv(
                socket_path=socket_path,
                sub_path=sub_file,
                window_sec=window_sec,
                vad_backend=vad_backend,
                min_delta_ms=min_delta_ms if (apply_delta_guard and not manual) else 0.0,
            )
            try:
                last_sync_pos = float(client.get_property("time-pos") or 0.0)
            except (OSError, RuntimeError):
                pass
            tag = "manual" if manual else "auto"
            if res.is_reliable:
                status_text = (
                    f"Sincronizado ({tag}): {res.offset_ms / 1000.0:+.2f}s "
                    f"(conf {res.confidence:.1f})"
                )
            else:
                status_text = f"Ignorado ({tag}): confiança baixa ({res.confidence:.1f})"
            print(f"[mpv] {status_text}", flush=True)
            return status_text
        except (OSError, RuntimeError) as exc:
            status_text = f"Erro ao sincronizar: {exc}"
            print(f"[mpv] {status_text}", flush=True)
            return status_text
        finally:
            sync_lock.release()

    def _get_status() -> str:
        try:
            delay = float(client.get_property("sub-delay") or 0.0)
            pos = float(client.get_property("time-pos") or 0.0)
            return f"{status_text} | Posição: {int(pos // 60):02d}:{int(pos % 60):02d} | Delay atual: {delay:+.2f}s"
        except (OSError, RuntimeError):
            return status_text

    server: ThreadingHTTPServer | None = None
    if ui_port > 0:
        server = start_control_server(
            ui_port,
            get_status=_get_status,
            trigger_sync=lambda: _run_sync(manual=True),
        )
        print(f"[mpv] Manual sync button: http://127.0.0.1:{ui_port}", flush=True)

    print(
        f"[mpv] Watching {socket_path} (resync every {int(resync_interval)}s, Ctrl+C to stop)...",
        flush=True,
    )

    try:
        while True:
            try:
                media_path = str(client.get_property("path") or "")
                sub_file = _find_active_external_sub(client)
                if media_path and sub_file:
                    time_pos = float(client.get_property("time-pos") or 0.0)
                    paused = bool(client.get_property("pause"))
                    key = (media_path, str(sub_file))
                    if key != last_key:
                        last_key = key
                        last_seen_pos = time_pos
                        _run_sync(manual=False, sub_file=sub_file, apply_delta_guard=False)
                    elif not paused and resync_interval > 0.0:
                        seeked = last_seen_pos is not None and abs(time_pos - last_seen_pos) > 30.0
                        due = last_sync_pos is None or abs(time_pos - last_sync_pos) >= resync_interval
                        if seeked or due:
                            _run_sync(manual=False, sub_file=sub_file, apply_delta_guard=True)
                    last_seen_pos = time_pos
            except (OSError, RuntimeError):
                pass
            time.sleep(2.0)
    except KeyboardInterrupt:
        pass
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
