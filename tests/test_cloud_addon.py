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

    # 1. Route WITHOUT extra drops HDCAM (202) because clean pob (101) exists -> 2 clean subs
    resp_plain = client.get("/subtitles/movie/tt0133093.json")
    assert resp_plain.status_code == 200
    assert [s["id"] for s in resp_plain.json()["subtitles"]] == [
        "match-stremio_opensubtitles-101",
        "match-stremio_opensubtitles-303",
    ]

    # 2. Route WITH extra ranks pob (priority 1, WEB-DL-YTS) ahead of eng (priority 2), excluding HDCAM
    resp_extra = client.get(
        "/subtitles/movie/tt0133093/videoHash=abcdef1234567890&filename=Movie.2024.1080p.WEB-DL-YTS.mkv.json"
    )
    assert resp_extra.status_code == 200
    subs = resp_extra.json()["subtitles"]
    assert [s["id"] for s in subs] == [
        "match-stremio_opensubtitles-101",
        "match-stremio_opensubtitles-303",
    ]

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
    ]

    # Fallback: spa has no results -> falls back to 2nd priority (pob, clean only) and excludes eng
    fallback = client.get("/spa,pob/subtitles/movie/tt0133093.json")
    assert fallback.status_code == 200
    assert [s["lang"] for s in fallback.json()["subtitles"]] == ["pob"]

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


def test_junk_filtering_hash_priority_and_top3_cap() -> None:
    class _NoisyProvider(SubtitleProvider):
        name = "stremio_opensubtitles"

        async def search(self, media_type, media_id, **kwargs):
            return [
                SubtitleCandidate(
                    provider=self.name,
                    external_sub_id="trailer",
                    url="https://subs5.strem.io/file/t",
                    lang="pob",
                    release_name="Movie Official Teaser Trailer",
                    release_other="Trailer",
                ),
                SubtitleCandidate(
                    provider=self.name,
                    external_sub_id="cam",
                    url="https://subs5.strem.io/file/c",
                    lang="pob",
                    release_name="Movie.2024.CAM.XVID",
                    release_format="Cam",
                ),
                *[
                    SubtitleCandidate(
                        provider=self.name,
                        external_sub_id=f"clean-{i}",
                        url=f"https://subs5.strem.io/file/{i}",
                        lang="pob",
                        release_name=f"Movie.2024.1080p.BluRay.x264-GRP{i}",
                    )
                    for i in range(5)
                ],
                SubtitleCandidate(
                    provider=self.name,
                    external_sub_id="hash-hit",
                    url="https://subs5.strem.io/file/hash",
                    lang="pob",
                    release_name="Movie.2024.720p.WEBRip",
                    hash_matched=True,
                ),
            ]

    cfg = AddonConfig(public_url="http://testserver", signing_secret="s", languages=("pob",))
    client = TestClient(create_app(config=cfg, providers=[_NoisyProvider()]))
    resp = client.get("/subtitles/movie/tt0133093/filename=Movie.2024.1080p.BluRay.x264-GRP1.mkv.json")
    assert resp.status_code == 200
    ids = [s["id"] for s in resp.json()["subtitles"]]
    assert len(ids) == 3
    assert ids[0] == "match-stremio_opensubtitles-hash-hit"
    assert ids[1] == "match-stremio_opensubtitles-clean-1"
    assert "match-stremio_opensubtitles-trailer" not in ids
    assert "match-stremio_opensubtitles-cam" not in ids


def test_opensubtitles_v1_lazy_download_and_link_cache() -> None:
    import asyncio
    import httpx
    from autosub_sync.cloud_addon.provider import OpenSubtitlesRestProvider

    post_calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/download"):
            post_calls["count"] += 1
            return httpx.Response(
                200,
                json={"link": "https://www.opensubtitles.com/download/temp/921136.srt"},
            )
        return httpx.Response(404)

    async def _run() -> None:
        provider = OpenSubtitlesRestProvider("test-key")
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            link1 = await provider.resolve_download_url(921136, client=client)
            link2 = await provider.resolve_download_url(921136, client=client)
        assert link1 == "https://www.opensubtitles.com/download/temp/921136.srt"
        assert link2 == link1
        assert post_calls["count"] == 1

    asyncio.run(_run())

    # End-to-end signed osfile:// download in FastAPI
    provider = OpenSubtitlesRestProvider("test-key")
    provider._link_cache[921136] = (9e18, "https://www.opensubtitles.com/download/temp/921136.srt")
    provider.search = AsyncMock(  # type: ignore[method-assign]
        return_value=[
            SubtitleCandidate(
                provider="opensubtitles",
                external_sub_id="921136",
                url="osfile://921136",
                lang="pob",
                release_name="Avengers.2015.1080p.BluRay.x264-SPARKS",
                download_count=27870,
            )
        ]
    )
    cfg = AddonConfig(public_url="http://testserver", signing_secret="s", languages=("pob",))
    client = TestClient(create_app(config=cfg, providers=[provider]))
    subs = client.get("/subtitles/movie/tt2395427/filename=Avengers.2015.1080p.BluRay.mkv.json").json()[
        "subtitles"
    ]
    assert subs[0]["id"] == "match-opensubtitles-921136"
    dl_path = subs[0]["url"].replace("http://testserver", "")
    with patch(
        "autosub_sync.cloud_addon.main.fetch_subtitle_bytes",
        new=AsyncMock(return_value=b"1\n00:00:01,000 --> 00:00:03,000\nOi!\n"),
    ):
        resp = client.get(dl_path)
    assert resp.status_code == 200
    assert "Oi!" in resp.text
