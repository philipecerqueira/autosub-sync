"""Tests for MPV IPC window fallback, delta guard, and manual control button."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch
from urllib.request import Request, urlopen

from autosub_sync.core.aligner import AlignmentResult
from autosub_sync.local_agent.mpv_ipc import start_control_server, sync_active_mpv


class _FakeMpvClient:
    def __init__(self, props: dict[str, object]) -> None:
        self.props = dict(props)
        self.messages: list[str] = []

    def get_property(self, name: str) -> object:
        return self.props.get(name)

    def set_property(self, name: str, value: object) -> None:
        self.props[name] = value

    def command(self, *args: object) -> None:
        pass

    def show_text(self, message: str, duration_ms: int = 3500) -> None:
        self.messages.append(message)


def _write_srt(path: Path) -> Path:
    path.write_text("1\n00:00:01,000 --> 00:00:03,000\nHello world\n", encoding="utf-8")
    return path


def test_sync_active_mpv_expands_window_when_initial_confidence_low(tmp_path: Path) -> None:
    sub_file = _write_srt(tmp_path / "ep.srt")
    fake = _FakeMpvClient(
        {
            "path": "http://127.0.0.1:11470/abc/0?",
            "media-title": "ep",
            "time-pos": 240.0,
            "duration": 1095.0,
            "sub-delay": 0.0,
        }
    )
    calls: list[float] = []

    def fake_align(*args: object, **kwargs: object) -> AlignmentResult:
        win = float(kwargs["window_sec"])
        calls.append(win)
        if win < 100.0:
            return AlignmentResult(1180.0, 1.0, 3.3, 18.0, 1)
        return AlignmentResult(-3220.0, 1.0, 6.4, 65.0, 1)

    with (
        patch("autosub_sync.local_agent.mpv_ipc.MpvIpcClient", return_value=fake),
        patch("autosub_sync.local_agent.mpv_ipc.align_subtitles", side_effect=fake_align),
    ):
        res = sync_active_mpv(sub_path=sub_file, window_sec=60.0)

    assert calls == [60.0, 180.0]
    assert res.offset_ms == -3220.0
    assert fake.props["sub-delay"] == -3.22


def test_sync_active_mpv_respects_min_delta_ms(tmp_path: Path) -> None:
    sub_file = _write_srt(tmp_path / "ep.srt")
    fake = _FakeMpvClient(
        {
            "path": "http://127.0.0.1:11470/abc/0?",
            "media-title": "ep",
            "time-pos": 500.0,
            "duration": 1095.0,
            "sub-delay": -3.22,
        }
    )

    with (
        patch("autosub_sync.local_agent.mpv_ipc.MpvIpcClient", return_value=fake),
        patch(
            "autosub_sync.local_agent.mpv_ipc.align_subtitles",
            return_value=AlignmentResult(-3350.0, 1.0, 5.5, 40.0, 1),
        ),
    ):
        sync_active_mpv(sub_path=sub_file, min_delta_ms=250.0)

    assert fake.props["sub-delay"] == -3.22


def test_control_server_renders_button_and_triggers_manual_sync() -> None:
    triggered = {"count": 0}

    def trigger() -> str:
        triggered["count"] += 1
        return "Sincronizado (manual): -5.32s"

    server = start_control_server(0, get_status=lambda: "Pronto", trigger_sync=trigger)
    try:
        port = server.server_address[1]
        with urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            body = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "Sincronizar agora" in body
            assert "Pronto" in body

        req = Request(f"http://127.0.0.1:{port}/sync", data=b"", method="POST")
        with urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            assert triggered["count"] == 1
    finally:
        server.shutdown()
        server.server_close()
