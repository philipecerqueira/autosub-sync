"""Subtitle providers (Stremio OpenSubtitles v3 zero-config, SubDL, OpenSubtitles REST v1)."""

from __future__ import annotations

import io
import ipaddress
import os
import re
import socket
import time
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
MAX_SUBTITLE_BYTES = 2 * 1024 * 1024  # 2 MiB hard cap against OOM / zip bombs
MAX_REDIRECTS = 3
_OS_FILE_RE = re.compile(r"^osfile://(\d{1,12})$")
_OPENSUBTITLES_LANG_MAP = {
    "pob": "pt-br",
    "por": "pt-pt",
    "eng": "en",
    "spa": "es",
    "fre": "fr",
    "ger": "de",
    "ita": "it",
    "jpn": "ja",
    "kor": "ko",
}


@dataclass(frozen=True)
class SubtitleCandidate:
    provider: str
    external_sub_id: str
    url: str
    lang: str
    filename: str = ""
    release_name: str = ""
    release_group: str = ""
    release_format: str = ""
    release_other: str = ""
    hash_matched: bool = False
    download_count: int = 0
    headers: dict[str, str] = field(default_factory=dict)


def _normalize_lang(lang: str) -> str:
    """Normalize common ISO 639-1/2 language codes to Stremio 3-letter codes."""
    code = (lang or "und").strip().lower()
    mapping = {
        "pt-br": "pob",
        "pt_br": "pob",
        "pt-pt": "por",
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


def _is_public_ip(ip_str: str) -> bool:
    """Return True only for globally routable IPv4/IPv6 addresses (blocks loopback/private/metadata)."""
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_global


def _ensure_public_host(hostname: str) -> None:
    """Resolve `hostname` and reject any internal, private, loopback, or link-local IP."""
    try:
        infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve subtitle host: {hostname}") from exc
    if not infos:
        raise ValueError(f"No DNS records for subtitle host: {hostname}")
    for _, _, _, _, sockaddr in infos:
        if not _is_public_ip(str(sockaddr[0])):
            raise ValueError(f"Blocked non-public IP for subtitle host: {hostname}")


def parse_opensubtitles_file_id(url: str) -> int | None:
    """Return numeric file_id if `url` is an internal `osfile://<id>` reference."""
    m = _OS_FILE_RE.fullmatch(url)
    return int(m.group(1)) if m else None


def is_allowed_subtitle_url(url: str) -> bool:
    """Guard against SSRF by allowing only known subtitle provider hosts over HTTP(S)."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    host = parsed.hostname.lower().rstrip(".")
    return any(
        host == suffix.lstrip(".") or host.endswith(suffix)
        for suffix in ALLOWED_DOWNLOAD_HOST_SUFFIXES
    )


def _extract_subtitle_from_zip(raw: bytes, max_bytes: int = MAX_SUBTITLE_BYTES) -> bytes:
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            low = info.filename.lower()
            if low.endswith((".srt", ".vtt", ".ass", ".ssa")):
                if info.file_size > max_bytes:
                    raise ValueError("Decompressed subtitle exceeds size limit")
                with zf.open(info) as member:
                    data = member.read(max_bytes + 1)
                if len(data) > max_bytes:
                    raise ValueError("Decompressed subtitle exceeds size limit")
                return data
    raise ValueError("ZIP archive contained no supported subtitle file")


async def fetch_subtitle_bytes(
    url: str,
    headers: dict[str, str] | None = None,
    client: httpx.AsyncClient | None = None,
    *,
    max_bytes: int = MAX_SUBTITLE_BYTES,
    check_dns: bool = True,
) -> bytes:
    """Download subtitle bytes safely with redirect allowlist validation and size caps."""
    own_client = client is None
    http = client or httpx.AsyncClient(timeout=20.0, follow_redirects=False)
    current_url = url
    initial_host = (urllib.parse.urlparse(url).hostname or "").lower()
    req_headers = dict(headers or {})
    try:
        for _ in range(MAX_REDIRECTS + 1):
            if not is_allowed_subtitle_url(current_url):
                raise ValueError(f"Blocked untrusted subtitle URL host: {current_url}")
            parsed = urllib.parse.urlparse(current_url)
            host = (parsed.hostname or "").lower()
            if check_dns:
                _ensure_public_host(host)
            # Never leak provider auth headers across hosts after redirects.
            active_headers = req_headers if host == initial_host else {}

            async with http.stream(
                "GET",
                current_url,
                headers=active_headers,
                follow_redirects=False,
            ) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    location = resp.headers.get("location")
                    if not location:
                        raise ValueError("Redirect response missing Location header")
                    current_url = urllib.parse.urljoin(current_url, location)
                    continue

                resp.raise_for_status()
                chunks: list[bytes] = []
                total = 0
                async for chunk in resp.aiter_bytes():
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError("Subtitle download exceeds size limit")
                    chunks.append(chunk)
                raw = b"".join(chunks)
                if raw[:2] == b"PK":
                    return _extract_subtitle_from_zip(raw, max_bytes=max_bytes)
                return raw

        raise ValueError("Too many redirects while fetching subtitle")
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
            extra_parts.append(f"videoHash={urllib.parse.quote(video_hash[:64], safe='')}")
        if video_size:
            extra_parts.append(f"videoSize={video_size}")
        if filename:
            extra_parts.append(f"filename={urllib.parse.quote(filename[:255], safe='')}")

        safe_type = "series" if media_type == "series" else "movie"
        safe_id = urllib.parse.quote(media_id, safe=":")
        if extra_parts:
            url = f"{self.base_url}/subtitles/{safe_type}/{safe_id}/{'&'.join(extra_parts)}.json"
        else:
            url = f"{self.base_url}/subtitles/{safe_type}/{safe_id}.json"

        own_client = client is None
        http = client or httpx.AsyncClient(timeout=15.0, follow_redirects=False)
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
                    release_group=str(item.get("releaseGroup") or ""),
                    release_format=str(item.get("releaseFormat") or ""),
                    release_other=str(item.get("releaseOther") or ""),
                    hash_matched=(str(item.get("m") or "").lower() == "h"),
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
        http = client or httpx.AsyncClient(timeout=15.0, follow_redirects=False)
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
    _CACHE_TTL_SEC = 900.0
    _MAX_CACHE_ENTRIES = 256

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key
        self._link_cache: dict[int, tuple[float, str]] = {}

    def _headers(self, *, json_body: bool = False) -> dict[str, str]:
        headers = {
            "Api-Key": self.api_key,
            "User-Agent": "AutoSubSync v0.2.0",
            "Accept": "application/json",
        }
        if json_body:
            headers["Content-Type"] = "application/json"
        return headers

    async def resolve_download_url(
        self,
        file_id: int,
        client: httpx.AsyncClient | None = None,
    ) -> str:
        """Exchange an OpenSubtitles file_id for a temporary download link (cached 15m in RAM)."""
        now = time.monotonic()
        cached = self._link_cache.get(file_id)
        if cached and cached[0] > now:
            return cached[1]

        own_client = client is None
        http = client or httpx.AsyncClient(timeout=15.0, follow_redirects=False)
        try:
            resp = await http.post(
                f"{self.api_url}/download",
                json={"file_id": file_id},
                headers=self._headers(json_body=True),
            )
            resp.raise_for_status()
            link = str(resp.json().get("link") or "")
        finally:
            if own_client:
                await http.aclose()

        if not is_allowed_subtitle_url(link):
            raise ValueError("OpenSubtitles returned an untrusted download link")

        if len(self._link_cache) >= self._MAX_CACHE_ENTRIES:
            self._link_cache.clear()
        self._link_cache[file_id] = (now + self._CACHE_TTL_SEC, link)
        return link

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
        raw_params: dict[str, str] = {"order_by": "download_count"}
        if media_type == "series" and len(parts) >= 3:
            raw_params["parent_imdb_id"] = imdb_digits
            raw_params["season_number"] = parts[1]
            raw_params["episode_number"] = parts[2]
        else:
            raw_params["imdb_id"] = imdb_digits
        if video_hash:
            raw_params["moviehash"] = video_hash
        if languages:
            os_langs = sorted(
                {
                    _OPENSUBTITLES_LANG_MAP.get(_normalize_lang(lang), _normalize_lang(lang)[:2])
                    for lang in languages
                }
            )
            raw_params["languages"] = ",".join(os_langs)

        # OpenSubtitles v1 returns HTTP 301 unless query parameters are alphabetically sorted.
        params = dict(sorted(raw_params.items()))
        own_client = client is None
        http = client or httpx.AsyncClient(timeout=15.0, follow_redirects=False)
        try:
            resp = await http.get(
                f"{self.api_url}/subtitles",
                params=params,
                headers=self._headers(),
            )
            if resp.status_code != 200:
                return []
            payload = resp.json()
        except (httpx.HTTPError, ValueError):
            return []
        finally:
            if own_client:
                await http.aclose()

        candidates: list[SubtitleCandidate] = []
        for item in payload.get("data", []):
            attrs = item.get("attributes", {})
            files = attrs.get("files") or []
            if not files:
                continue
            file_id = str(files[0].get("file_id") or "")
            if not file_id.isdigit():
                continue
            candidates.append(
                SubtitleCandidate(
                    provider=self.name,
                    external_sub_id=file_id,
                    url=f"osfile://{file_id}",
                    lang=_normalize_lang(attrs.get("language", "und")),
                    filename=files[0].get("file_name") or "",
                    release_name=attrs.get("release") or files[0].get("file_name") or "",
                    hash_matched=bool(attrs.get("moviehash_match")),
                    download_count=int(attrs.get("download_count") or 0),
                )
            )
        return candidates


def build_configured_providers() -> list[SubtitleProvider]:
    """Instantiate providers according to environment variables."""
    default_order = (
        "opensubtitles,stremio_opensubtitles"
        if os.getenv("OPENSUBTITLES_API_KEY")
        else "stremio_opensubtitles"
    )
    names = [
        p.strip().lower()
        for p in os.getenv("SUBTITLE_PROVIDERS", default_order).split(",")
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
