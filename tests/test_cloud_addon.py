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
            SubtitleCandidate(
                provider=self.name,
                external_sub_id="303",
                url="https://subs5.strem.io/en/download/file/303",
                lang="eng",
                filename="Movie.2024.720p.WEBRip.srt",
                release_name="Movie.2024.720p.WEBRip",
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
    assert len(resp_plain.json()["subtitles"]) == 3

    # 2. Route WITH extra ranks pob (priority 1) ahead of eng (priority 2),
    #    and within pob ranks matching WEB-DL-YTS ahead of HDCAM.
    resp_extra = client.get(
        "/subtitles/movie/tt0133093/videoHash=abcdef1234567890&filename=Movie.2024.1080p.WEB-DL-YTS.mkv.json"
    )
    assert resp_extra.status_code == 200
    subs = resp_extra.json()["subtitles"]
    assert subs[0]["id"] == "match-stremio_opensubtitles-101"
    assert subs[1]["id"] == "match-stremio_opensubtitles-202"
    assert subs[2]["id"] == "match-stremio_opensubtitles-303"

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


def test_configure_page_language_priority_fallback_and_validation() -> None:
    client = _make_client()

    # Landing and configure pages render with install button and CSP headers
    for path in ("/", "/configure", "/eng,pob/configure"):
        page = client.get(path)
        assert page.status_code == 200
        assert "Instalar no Stremio" in page.text
        assert "lang1" in page.text and "lang3" in page.text
        assert "default-src 'none'" in page.headers.get("content-security-policy", "")
        assert page.headers.get("referrer-policy") == "no-referrer"

    # Custom manifest encodes priority chain (max 3) and marks configurable
    m = client.get("/eng,pob,spa/manifest.json")
    assert m.status_code == 200
    body = m.json()
    assert body["name"] == "AutoSub Sync (ENG › POB › SPA)"
    assert body["behaviorHints"]["configurable"] is True

    # Language priority: eng comes first when configured as /eng,pob/...
    eng_first = client.get(
        "/eng,pob/subtitles/movie/tt0133093/filename=Movie.2024.1080p.WEB-DL-YTS.mkv.json"
    )
    assert eng_first.status_code == 200
    ids = [s["id"] for s in eng_first.json()["subtitles"]]
    assert ids == [
        "match-stremio_opensubtitles-303",
        "match-stremio_opensubtitles-101",
        "match-stremio_opensubtitles-202",
    ]

    # Fallback: spa has no results -> falls back to 2nd priority (pob) and excludes unselected eng
    fallback = client.get("/spa,pob/subtitles/movie/tt0133093.json")
    assert fallback.status_code == 200
    assert [s["lang"] for s in fallback.json()["subtitles"]] == ["pob", "pob"]

    # Validation: >3 languages or unknown/malicious codes are rejected with 400
    assert client.get("/pob,eng,spa,fre/manifest.json").status_code == 400
    assert client.get("/xyz/manifest.json").status_code == 400
    assert client.get("/%3Cscript%3E/configure").status_code == 400


def test_browser_accept_language_sets_ui_i18n_and_default_priority() -> None:
    client = _make_client()

    # Spanish browser -> ES UI + spa (1st) / eng (2nd)
    es = client.get("/", headers={"Accept-Language": "es-MX,es;q=0.9,en;q=0.8"})
    assert es.status_code == 200
    assert "<html lang='es'>" in es.text
    assert "Instalar en Stremio" in es.text
    assert '<option value="spa" selected>' in es.text
    assert "Accept-Language" in es.headers.get("vary", "")

    # European Portuguese browser -> PT UI + por (1st) / eng (2nd)
    pt_pt = client.get("/", headers={"Accept-Language": "pt-PT,pt;q=0.9"})
    assert "<html lang='pt'>" in pt_pt.text
    assert '<option value="por" selected>' in pt_pt.text

    # French browser -> EN UI fallback + fre (1st) / eng (2nd)
    fr = client.get("/", headers={"Accept-Language": "fr-FR,fr;q=0.9"})
    assert "<html lang='en'>" in fr.text
    assert "Install in Stremio" in fr.text
    assert '<option value="fre" selected>' in fr.text

    # Explicit /{langs}/configure keeps URL languages while adapting UI language
    explicit = client.get("/pob,jpn/configure", headers={"Accept-Language": "es-ES,es;q=0.9"})
    assert "<html lang='es'>" in explicit.text
    assert '<option value="pob" selected>' in explicit.text
    assert '<option value="jpn" selected>' in explicit.text
