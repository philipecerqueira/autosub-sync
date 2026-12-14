"""Subtitle providers (Stremio OpenSubtitles v3 zero-config, SubDL, OpenSubtitles REST v1)."""

from __future__ import annotations

import io
import os
import urllib.parse
import zipfile
from dataclasses import dataclass, field

import httpx

ALLOWED_DOWNLOAD_HOST_SUFFIXES = (
    ".strem.io",
    ".opensubtitles.com",
    ".opensubtitles.org",
    ".subdl.com",
)


@dataclass(frozen=True)
class SubtitleCandidate:
    provider: str
    external_sub_id: str
    url: str
    lang: str
    filename: str = ""
    release_name: str = ""
    headers: dict[str, str] = field(default_factory=dict)


def _normalize_lang(lang: str) -> str:
    """Normalize common ISO 639-1/2 language codes to Stremio 3-letter codes."""
    code = (lang or "und").strip().lower()
    mapping = {
        "pt-br": "pob",
        "pt_br": "pob",
        "pb": "pob",
        "br": "pob",
        "brazilian": "pob",
        "portuguese (brazil)": "pob",
        "pt": "por",
        "en": "eng",
        "es": "spa",
        "fr": "fre",
        "de": "ger",
        "it": "ita",
        "ja": "jpn",
        "ko": "kor",
    }
    return mapping.get(code, code[:3] if len(code) >= 3 else code)


def is_allowed_subtitle_url(url: str) -> bool:
    """Guard against SSRF by allowing only known subtitle provider hosts over HTTP(S)."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    return any(
        host == suffix.lstrip(".") or host.endswith(suffix)
        for suffix in ALLOWED_DOWNLOAD_HOST_SUFFIXES
    )


def _extract_subtitle_from_zip(raw: bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            low = info.filename.lower()
            if low.endswith((".srt", ".vtt", ".ass", ".ssa")):
                return zf.read(info)
    raise ValueError("ZIP archive contained no supported subtitle file")


async def fetch_subtitle_bytes(
    url: str,
    headers: dict[str, str] | None = None,
    client: httpx.AsyncClient | None = None,
) -> bytes:
    """Download subtitle bytes from a provider URL, transparently extracting ZIP archives."""
    if not is_allowed_subtitle_url(url):
        raise ValueError(f"Blocked untrusted subtitle URL host: {url}")

    own_client = client is None
    http = client or httpx.AsyncClient(timeout=20.0, follow_redirects=True)
    try:
        resp = await http.get(url, headers=headers or {})
        resp.raise_for_status()
        raw = resp.content
        if raw[:2] == b"PK":
            return _extract_subtitle_from_zip(raw)
        return raw
    finally:
        if own_client:
            await http.aclose()


class SubtitleProvider:
    name: str = "base"

    async def search(
        self,
        media_type: str,
        media_id: str,
        *,
        video_hash: str | None = None,
        video_size: int | None = None,
        filename: str | None = None,
        languages: tuple[str, ...] = ("pob", "por", "eng"),
        client: httpx.AsyncClient | None = None,
    ) -> list[SubtitleCandidate]:
        raise NotImplementedError


class StremioOpenSubtitlesProvider(SubtitleProvider):
    """Zero-config provider querying Stremio's public OpenSubtitles v3 addon."""

    name = "stremio_opensubtitles"
    base_url = "https://opensubtitles-v3.strem.io"

    async def search(
        self,
        media_type: str,
        media_id: str,
        *,
        video_hash: str | None = None,
        video_size: int | None = None,
        filename: str | None = None,
        languages: tuple[str, ...] = ("pob", "por", "eng"),
        client: httpx.AsyncClient | None = None,
    ) -> list[SubtitleCandidate]:
        extra_parts: list[str] = []
        if video_hash:
            extra_parts.append(f"videoHash={urllib.parse.quote(video_hash)}")
        if video_size:
            extra_parts.append(f"videoSize={video_size}")
        if filename:
            extra_parts.append(f"filename={urllib.parse.quote(filename)}")

        if extra_parts:
            url = f"{self.base_url}/subtitles/{media_type}/{media_id}/{'&'.join(extra_parts)}.json"
        else:
            url = f"{self.base_url}/subtitles/{media_type}/{media_id}.json"

        own_client = client is None
        http = client or httpx.AsyncClient(timeout=15.0, follow_redirects=True)
        try:
            resp = await http.get(url)
            if resp.status_code != 200:
                return []
            payload = resp.json()
        except (httpx.HTTPError, ValueError):
            return []
        finally:
            if own_client:
                await http.aclose()

        allowed_langs = {_normalize_lang(l) for l in languages} if languages else set()
        candidates: list[SubtitleCandidate] = []
        for item in payload.get("subtitles", []):
            sub_url = item.get("url")
            sub_id = str(item.get("id") or "")
            lang = _normalize_lang(item.get("lang", "und"))
            if not sub_url or not sub_id:
                continue
            if allowed_langs and lang not in allowed_langs:
                continue
            candidates.append(
                SubtitleCandidate(
                    provider=self.name,
                    external_sub_id=sub_id,
                    url=sub_url,
                    lang=lang,
                    filename=item.get("subtitleFileName") or "",
                    release_name=item.get("movieReleaseName") or item.get("subtitleFileName") or "",
                )
            )
        return candidates


class SubDLProvider(SubtitleProvider):
    """Official SubDL REST API provider (requires SUBDL_API_KEY)."""

    name = "subdl"
    api_url = "https://api.subdl.com/api/v1/subtitles"
    dl_base = "https://dl.subdl.com"

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key

    async def search(
        self,
        media_type: str,
        media_id: str,
        *,
        video_hash: str | None = None,
        video_size: int | None = None,
        filename: str | None = None,
        languages: tuple[str, ...] = ("pob", "por", "eng"),
        client: httpx.AsyncClient | None = None,
    ) -> list[SubtitleCandidate]:
        parts = media_id.split(":")
        imdb_id = parts[0]
        params: dict[str, str] = {
            "api_key": self.api_key,
            "imdb_id": imdb_id,
            "type": "tv" if media_type == "series" else "movie",
        }
        if len(parts) >= 3:
            params["season_number"] = parts[1]
            params["episode_number"] = parts[2]
        if languages:
            subdl_langs = []
            for lang in languages:
                norm = _normalize_lang(lang)
                if norm == "pob":
                    subdl_langs.append("BR_PT")
                elif norm == "por":
                    subdl_langs.append("PT")
                elif norm == "eng":
                    subdl_langs.append("EN")
            if subdl_langs:
                params["languages"] = ",".join(dict.fromkeys(subdl_langs))

        own_client = client is None
        http = client or httpx.AsyncClient(timeout=15.0, follow_redirects=True)
        try:
            resp = await http.get(self.api_url, params=params)
            if resp.status_code != 200:
                return []
            payload = resp.json()
        except (httpx.HTTPError, ValueError):
            return []
        finally:
            if own_client:
                await http.aclose()

        candidates: list[SubtitleCandidate] = []
        for item in payload.get("subtitles", []):
            rel_url = item.get("url")
            sub_id = str(item.get("sd_id") or rel_url or "")
            if not rel_url or not sub_id:
                continue
            full_url = rel_url if rel_url.startswith("http") else f"{self.dl_base}{rel_url}"
            candidates.append(
                SubtitleCandidate(
                    provider=self.name,
                    external_sub_id=sub_id,
                    url=full_url,
                    lang=_normalize_lang(item.get("lang", "und")),
                    filename=item.get("name") or "",
                    release_name=item.get("release_name") or item.get("name") or "",
                )
            )
        return candidates


class OpenSubtitlesRestProvider(SubtitleProvider):
    """Official OpenSubtitles.com REST API v1 provider (requires OPENSUBTITLES_API_KEY)."""

    name = "opensubtitles"
    api_url = "https://api.opensubtitles.com/api/v1"

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key

    async def search(
        self,
        media_type: str,
        media_id: str,
        *,
        video_hash: str | None = None,
        video_size: int | None = None,
        filename: str | None = None,
        languages: tuple[str, ...] = ("pob", "por", "eng"),
        client: httpx.AsyncClient | None = None,
    ) -> list[SubtitleCandidate]:
        parts = media_id.split(":")
        imdb_digits = parts[0].lstrip("tt")
        params: dict[str, str] = {"imdb_id": imdb_digits}
        if len(parts) >= 3:
            params["season_number"] = parts[1]
            params["episode_number"] = parts[2]
        if video_hash:
            params["moviehash"] = video_hash
        if languages:
            os_langs = []
            for lang in languages:
                norm = _normalize_lang(lang)
                os_langs.append("pt-br" if norm == "pob" else norm[:2])
            params["languages"] = ",".join(dict.fromkeys(os_langs))

        headers = {
            "Api-Key": self.api_key,
            "User-Agent": "AutoSubSync v0.1.0",
            "Accept": "application/json",
        }
        own_client = client is None
        http = client or httpx.AsyncClient(timeout=15.0, follow_redirects=True)
        try:
            resp = await http.get(f"{self.api_url}/subtitles", params=params, headers=headers)
            if resp.status_code != 200:
                return []
            payload = resp.json()
        except (httpx.HTTPError, ValueError):
            return []
        finally:
            if own_client:
                await http.aclose()

        # shortcut: OpenSubtitles v1 requires a separate POST /download per file_id (quota-limited);
        # expose download endpoint URL or skip items without direct file links.
        candidates: list[SubtitleCandidate] = []
        for item in payload.get("data", []):
            attrs = item.get("attributes", {})
            files = attrs.get("files") or []
            if not files:
                continue
            file_id = str(files[0].get("file_id") or "")
            if not file_id:
                continue
            direct_url = attrs.get("url") or ""
            if not direct_url:
                continue
            candidates.append(
                SubtitleCandidate(
                    provider=self.name,
                    external_sub_id=file_id,
                    url=direct_url,
                    lang=_normalize_lang(attrs.get("language", "und")),
                    filename=files[0].get("file_name") or "",
                    release_name=attrs.get("release") or files[0].get("file_name") or "",
                    headers=headers,
                )
            )
        return candidates


def build_configured_providers() -> list[SubtitleProvider]:
    """Instantiate providers according to environment variables."""
    names = [
        p.strip().lower()
        for p in os.getenv("SUBTITLE_PROVIDERS", "stremio_opensubtitles").split(",")
        if p.strip()
    ]
    providers: list[SubtitleProvider] = []
    for name in names:
        if name == "stremio_opensubtitles":
            providers.append(StremioOpenSubtitlesProvider())
        elif name == "subdl" and os.getenv("SUBDL_API_KEY"):
            providers.append(SubDLProvider(os.environ["SUBDL_API_KEY"]))
        elif name == "opensubtitles" and os.getenv("OPENSUBTITLES_API_KEY"):
            providers.append(OpenSubtitlesRestProvider(os.environ["OPENSUBTITLES_API_KEY"]))
    if not providers:
        providers.append(StremioOpenSubtitlesProvider())
    return providers
