"""Stateless FastAPI server implementing the Stremio Subtitle Addon protocol."""

from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import os
import re
import secrets
import time
import urllib.parse
from collections import deque
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse

from autosub_sync.cloud_addon.provider import (
    SubtitleCandidate,
    SubtitleProvider,
    build_configured_providers,
    fetch_subtitle_bytes,
    is_allowed_subtitle_url,
)
from autosub_sync.cloud_addon.release_matcher import score_release_match
from autosub_sync.core.srt_processor import (
    apply_timing,
    load_subtitles,
    serialize_subtitles,
)

logger = logging.getLogger(__name__)

_IMDB_ID_RE = re.compile(r"^tt\d{5,12}(?::\d{1,4}:\d{1,4})?$")
_SUB_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_MAX_EXTRA_LEN = 2048
_MAX_RATE_LIMIT_IPS = 10_000

MANIFEST: dict[str, Any] = {
    "id": "org.autosubsync.stremio",
    "version": "0.1.0",
    "name": "AutoSub Sync",
    "description": (
        "Stateless Stremio subtitle addon with fuzzy release matching and "
        "UTF-8 normalization (paired with local VAD + FFT live sync for MPV)."
    ),
    "resources": ["subtitles"],
    "types": ["movie", "series"],
    "idPrefixes": ["tt"],
    "catalogs": [],
}


@dataclass
class AddonConfig:
    public_url: str | None = None
    signing_secret: str | None = None
    languages: tuple[str, ...] = ("pob", "por", "eng")
    rate_limit_rpm: int = 60


def _parse_extra_path(extra: str | None) -> dict[str, str]:
    if not extra:
        return {}
    if len(extra) > _MAX_EXTRA_LEN:
        raise HTTPException(status_code=400, detail="Extra path too long")
    parsed = urllib.parse.parse_qs(extra, keep_blank_values=False)
    return {k: v[0] for k, v in parsed.items() if v}


def _sign_download(secret: bytes, url_b64: str, offset_ms: float, scale: float, fmt: str) -> str:
    msg = f"{url_b64}|{offset_ms:.1f}|{scale:.6f}|{fmt}".encode("utf-8")
    return hmac.new(secret, msg, hashlib.sha256).hexdigest()[:24]


def create_app(
    config: AddonConfig | None = None,
    providers: list[SubtitleProvider] | None = None,
) -> FastAPI:
    cfg = config or AddonConfig(
        public_url=os.getenv("ADDON_PUBLIC_URL"),
        languages=tuple(
            x.strip()
            for x in os.getenv("SUBTITLE_LANGUAGES", "pob,por,eng").split(",")
            if x.strip()
        ),
        rate_limit_rpm=int(os.getenv("AUTOSUB_RATE_LIMIT_RPM", "60")),
    )
    active_providers = providers if providers is not None else build_configured_providers()
    signing_key = (
        cfg.signing_secret
        or os.getenv("AUTOSUB_SIGNING_SECRET")
        or secrets.token_hex(16)
    ).encode("utf-8")

    app = FastAPI(title="AutoSub Sync Stremio Addon", version=MANIFEST["version"])

    # Stremio Web and Smart TV clients require permissive CORS on every route.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET", "OPTIONS"],
        allow_headers=["*"],
    )

    rate_buckets: dict[str, deque[float]] = {}

    @app.middleware("http")
    async def _security_and_rate_limit(request: Request, call_next: Any) -> Any:
        if cfg.rate_limit_rpm > 0 and request.url.path != "/health":
            client_ip = request.client.host if request.client else "unknown"
            now = time.monotonic()
            if len(rate_buckets) >= _MAX_RATE_LIMIT_IPS and client_ip not in rate_buckets:
                rate_buckets.clear()
            bucket = rate_buckets.setdefault(client_ip, deque())
            cutoff = now - 60.0
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= cfg.rate_limit_rpm:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded"},
                    headers={"X-Content-Type-Options": "nosniff"},
                )
            bucket.append(now)

        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    def _base_url(request: Request) -> str:
        if cfg.public_url:
            return cfg.public_url.rstrip("/")
        return str(request.base_url).rstrip("/")

    def _build_download_url(
        request: Request,
        candidate: SubtitleCandidate,
        offset_ms: float = 0.0,
        scale: float = 1.0,
        fmt: str = "srt",
    ) -> str:
        url_b64 = base64.urlsafe_b64encode(candidate.url.encode("utf-8")).decode("ascii")
        sig = _sign_download(signing_key, url_b64, offset_ms, scale, fmt)
        safe_sub_id = re.sub(r"[^A-Za-z0-9_-]", "_", candidate.external_sub_id)[:64]
        qs = urllib.parse.urlencode(
            {
                "u": url_b64,
                "offset": f"{offset_ms:.1f}",
                "scale": f"{scale:.6f}",
                "fmt": fmt,
                "sig": sig,
            }
        )
        return f"{_base_url(request)}/download/{candidate.provider}_{safe_sub_id}.{fmt}?{qs}"

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/manifest.json")
    async def manifest() -> dict[str, Any]:
        return MANIFEST

    async def _handle_subtitles(
        request: Request,
        media_type: str,
        media_id: str,
        extra: str | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        if media_type not in ("movie", "series"):
            return {"subtitles": []}
        if not _IMDB_ID_RE.fullmatch(media_id):
            raise HTTPException(status_code=400, detail="Invalid media_id format")

        params = _parse_extra_path(extra)
        video_hash = params.get("videoHash")
        video_size = int(params["videoSize"]) if params.get("videoSize", "").isdigit() else None
        filename = params.get("filename")

        candidates: list[SubtitleCandidate] = []
        for provider in active_providers:
            found = await provider.search(
                media_type,
                media_id,
                video_hash=video_hash,
                video_size=video_size,
                filename=filename,
                languages=cfg.languages,
            )
            candidates.extend(found)

        if not candidates:
            return {"subtitles": []}

        lang_rank = {lang: i for i, lang in enumerate(cfg.languages)}

        ranked: list[tuple[tuple[float, int], dict[str, Any]]] = []
        for cand in candidates:
            if not is_allowed_subtitle_url(cand.url):
                continue
            rel_score = score_release_match(filename, cand.release_name or cand.filename)
            l_rank = lang_rank.get(cand.lang, 99)
            # Route through /download to guarantee UTF-8 decoding (Windows-1252/ISO-8859-1 -> UTF-8).
            sub_url = _build_download_url(request, cand)
            ranked.append(
                (
                    (-rel_score, l_rank),
                    {
                        "id": f"match-{cand.provider}-{cand.external_sub_id}",
                        "url": sub_url,
                        "lang": cand.lang,
                    },
                )
            )

        ranked.sort(key=lambda item: item[0])
        return {"subtitles": [entry for _, entry in ranked[:25]]}

    # Stremio calls both routes depending on whether videoHash/filename extras are available.
    @app.get("/subtitles/{media_type}/{media_id}.json")
    async def subtitles_no_extra(
        request: Request,
        media_type: str,
        media_id: str,
    ) -> dict[str, list[dict[str, Any]]]:
        return await _handle_subtitles(request, media_type, media_id, extra=None)

    @app.get("/subtitles/{media_type}/{media_id}/{extra:path}.json")
    async def subtitles_with_extra(
        request: Request,
        media_type: str,
        media_id: str,
        extra: str,
    ) -> dict[str, list[dict[str, Any]]]:
        return await _handle_subtitles(request, media_type, media_id, extra=extra)

    @app.get("/download/{sub_key}.{fmt}")
    async def download_synced_subtitle(
        sub_key: str,
        fmt: str,
        u: str = Query(..., max_length=2048),
        offset: float = Query(0.0, ge=-600_000.0, le=600_000.0),
        scale: float = Query(1.0, ge=0.90, le=1.10),
        sig: str = Query(..., max_length=64),
    ) -> PlainTextResponse:
        if not _SUB_KEY_RE.fullmatch(sub_key):
            raise HTTPException(status_code=400, detail="Invalid subtitle key")
        if fmt not in ("srt", "vtt"):
            raise HTTPException(status_code=400, detail="Unsupported subtitle format")
        expected = _sign_download(signing_key, u, offset, scale, fmt)
        if not hmac.compare_digest(sig, expected):
            raise HTTPException(status_code=403, detail="Invalid signature")

        try:
            source_url = base64.urlsafe_b64decode(u.encode("ascii")).decode("utf-8")
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Malformed subtitle URL") from exc

        if not is_allowed_subtitle_url(source_url):
            raise HTTPException(status_code=403, detail="Subtitle host not allowed")

        try:
            raw_bytes = await fetch_subtitle_bytes(source_url)
            subs = load_subtitles(raw_bytes)
            if abs(offset) > 1e-3 or abs(scale - 1.0) > 1e-6:
                subs = apply_timing(subs, offset_ms=offset, scale=scale)
            output_text = serialize_subtitles(subs, fmt=fmt)
        except Exception:
            logger.warning("Failed to fetch/process subtitle for key=%s", sub_key)
            raise HTTPException(status_code=502, detail="Failed to process subtitle") from None

        media_type = "text/vtt; charset=utf-8" if fmt == "vtt" else "text/plain; charset=utf-8"
        return PlainTextResponse(content=output_text, media_type=media_type)

    return app


app = create_app()
