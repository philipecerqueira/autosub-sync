"""Security regression tests for SSRF, Zip Bombs, injection, CSRF, error leakage, and rate limiting."""

from __future__ import annotations

import asyncio
import io
import zipfile
from unittest.mock import AsyncMock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import httpx
import pytest
from fastapi.testclient import TestClient

from autosub_sync.cloud_addon.main import AddonConfig, create_app
from autosub_sync.cloud_addon.provider import (
    SubtitleCandidate,
    SubtitleProvider,
    _extract_subtitle_from_zip,
    _is_public_ip,
    fetch_subtitle_bytes,
    is_allowed_subtitle_url,
)
from autosub_sync.local_agent.mpv_ipc import start_control_server


class _SingleCandidateProvider(SubtitleProvider):
    name = "stremio_opensubtitles"

    async def search(self, media_type, media_id, **kwargs):
        return [
            SubtitleCandidate(
                provider=self.name,
                external_sub_id="101",
                url="https://subs5.strem.io/en/download/file/101",
                lang="pob",
            )
        ]


def test_public_ip_and_url_allowlist_guards() -> None:
    assert not _is_public_ip("127.0.0.1")
    assert not _is_public_ip("169.254.169.254")
    assert not _is_public_ip("10.0.0.5")
    assert not _is_public_ip("192.168.1.1")
    assert not _is_public_ip("::1")
    assert not _is_public_ip("::ffff:127.0.0.1")
    assert not _is_public_ip("fe80::1")
    assert _is_public_ip("1.1.1.1")

    assert is_allowed_subtitle_url("https://subs5.strem.io/file/1")
    assert not is_allowed_subtitle_url("https://user:pass@subs5.strem.io/file/1")
    assert not is_allowed_subtitle_url("http://169.254.169.254/latest/meta-data/")
    assert not is_allowed_subtitle_url("file:///etc/passwd")


def test_fetch_blocks_redirect_to_internal_metadata() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "http://169.254.169.254/latest/meta-data/"})

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(ValueError, match="Blocked untrusted subtitle URL"):
                await fetch_subtitle_bytes(
                    "https://subs5.strem.io/sub.srt",
                    client=client,
                    check_dns=False,
                )

    asyncio.run(_run())


def test_fetch_blocks_oversized_download_and_zip_bomb() -> None:
    def big_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"A" * 4096)

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(big_handler)) as client:
            with pytest.raises(ValueError, match="exceeds size limit"):
                await fetch_subtitle_bytes(
                    "https://subs5.strem.io/sub.srt",
                    client=client,
                    max_bytes=1024,
                    check_dns=False,
                )

    asyncio.run(_run())

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("bomb.srt", b"0" * 100_000)
    with pytest.raises(ValueError, match="exceeds size limit"):
        _extract_subtitle_from_zip(buf.getvalue(), max_bytes=1024)


def test_addon_rejects_invalid_media_id_hides_502_details_and_enforces_rate_limit() -> None:
    cfg = AddonConfig(
        public_url="http://testserver",
        signing_secret="fixed-secret",
        languages=("pob",),
        rate_limit_rpm=5,
    )
    client = TestClient(create_app(config=cfg, providers=[_SingleCandidateProvider()]))

    # Malformed media_id blocked before hitting upstream
    bad = client.get("/subtitles/movie/..%2Fmanifest.json")
    assert bad.status_code == 400
    assert bad.headers.get("x-content-type-options") == "nosniff"

    # Malformed sub_key (log injection attempt) blocked with 400
    bad_key = client.get("/download/bad%0Akey.srt?u=abc&sig=123")
    assert bad_key.status_code == 400

    # Valid lookup -> download failure must NOT leak internal exception text
    subs = client.get("/subtitles/movie/tt0133093.json").json()["subtitles"]
    dl_path = subs[0]["url"].replace("http://testserver", "")
    with patch(
        "autosub_sync.cloud_addon.main.fetch_subtitle_bytes",
        new=AsyncMock(side_effect=RuntimeError("SECRET_INTERNAL_HOST:8080 refused")),
    ):
        err = client.get(dl_path)
    assert err.status_code == 502
    assert "SECRET_INTERNAL_HOST" not in err.text
    assert err.json()["detail"] == "Failed to process subtitle"

    # Exhaust remaining rate-limit budget (5 rpm: 4 used above + 1 more -> 6th gets 429)
    assert client.get("/manifest.json").status_code == 200
    assert client.get("/manifest.json").status_code == 429


def test_local_control_server_blocks_cross_origin_post() -> None:
    triggered = {"count": 0}
    server = start_control_server(
        0,
        get_status=lambda: "ok",
        trigger_sync=lambda: (triggered.__setitem__("count", triggered["count"] + 1) or "done"),
    )
    try:
        port = server.server_address[1]
        req = Request(
            f"http://127.0.0.1:{port}/sync",
            data=b"",
            method="POST",
            headers={"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"},
        )
        with pytest.raises(HTTPError) as exc_info:
            urlopen(req, timeout=5)
        assert exc_info.value.code == 403
        assert triggered["count"] == 0
    finally:
        server.shutdown()
        server.server_close()
