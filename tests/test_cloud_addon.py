"""Tests for the stateless FastAPI Stremio cloud addon protocol, CORS, signing, and download."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from autosub_sync.cloud_addon.main import AddonConfig, create_app
from autosub_sync.cloud_addon.provider import SubtitleCandidate, SubtitleProvider


class _FakeProvider(SubtitleProvider):
    name = "stremio_opensubtitles"

    async def search(self, media_type, media_id, **kwargs):
        return [
            SubtitleCandidate(
                provider=self.name,
                external_sub_id="202",
                url="https://subs5.strem.io/en/download/file/202",
                lang="pob",
                filename="Movie.2024.HDCAM.srt",
                release_name="Movie.2024.HDCAM",
            ),
            SubtitleCandidate(
                provider=self.name,
                external_sub_id="101",
                url="https://subs5.strem.io/en/download/file/101",
                lang="pob",
                filename="Movie.2024.1080p.WEB-DL-YTS.srt",
                release_name="Movie.2024.1080p.WEB-DL-YTS",
            ),
        ]


def _make_client() -> TestClient:
    cfg = AddonConfig(
        public_url="http://testserver",
        signing_secret="signing-secret",
        languages=("pob", "eng"),
    )
    app = create_app(config=cfg, providers=[_FakeProvider()])
    return TestClient(app)


def test_manifest_and_cors_headers() -> None:
    client = _make_client()
    resp = client.get("/manifest.json", headers={"Origin": "https://web.stremio.com"})
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "*"
    body = resp.json()
    assert "subtitles" in body["resources"]
    assert "movie" in body["types"]


def test_subtitles_ranking_utf8_download_and_signature_guard() -> None:
    client = _make_client()

    # 1. Route WITHOUT extra works cleanly
    resp_plain = client.get("/subtitles/movie/tt0133093.json")
    assert resp_plain.status_code == 200
    assert len(resp_plain.json()["subtitles"]) == 2

    # 2. Route WITH extra ranks the matching WEB-DL-YTS release ahead of HDCAM
    resp_extra = client.get(
        "/subtitles/movie/tt0133093/videoHash=abcdef1234567890&filename=Movie.2024.1080p.WEB-DL-YTS.mkv.json"
    )
    assert resp_extra.status_code == 200
    subs = resp_extra.json()["subtitles"]
    assert subs[0]["id"] == "match-stremio_opensubtitles-101"
    assert subs[1]["id"] == "match-stremio_opensubtitles-202"

    # 3. Downloading converts CP1252 -> UTF-8 in memory
    sample_cp1252 = (
        "1\n00:00:01,000 --> 00:00:03,000\nOlá, coração!\n"
    ).encode("cp1252")
    download_path = subs[0]["url"].replace("http://testserver", "")
    with patch(
        "autosub_sync.cloud_addon.main.fetch_subtitle_bytes",
        new=AsyncMock(return_value=sample_cp1252),
    ):
        dl_resp = client.get(download_path)
    assert dl_resp.status_code == 200
    assert "00:00:01,000 --> 00:00:03,000" in dl_resp.text
    assert "Olá, coração!" in dl_resp.text

    # 4. Tampered signature is rejected (SSRF protection)
    tampered = download_path.replace("sig=", "sig=deadbeef")
    assert client.get(tampered).status_code == 403
