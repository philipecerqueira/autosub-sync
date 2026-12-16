"""Stateless FastAPI server implementing the Stremio Subtitle Addon protocol."""

from __future__ import annotations

import base64
import hashlib
import hmac
import html
import json
import logging
import math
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
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse

from autosub_sync.cloud_addon.provider import (
    OpenSubtitlesRestProvider,
    SubtitleCandidate,
    SubtitleProvider,
    build_configured_providers,
    fetch_subtitle_bytes,
    is_allowed_subtitle_url,
    parse_opensubtitles_file_id,
)
from autosub_sync.cloud_addon.release_matcher import (
    is_cam_release,
    is_trailer_release,
    score_release_match,
)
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
MAX_CONFIG_LANGUAGES = 3
MAX_SUBTITLES_PER_LANGUAGE = 3

SUPPORTED_LANGUAGES: dict[str, str] = {
    "pob": "Português (Brasil)",
    "por": "Português (Portugal)",
    "eng": "English",
    "spa": "Español",
    "fre": "Français",
    "ger": "Deutsch",
    "ita": "Italiano",
    "jpn": "日本語 (Japanese)",
    "kor": "한국어 (Korean)",
}

_BROWSER_TO_SUB_LANG: dict[str, str] = {
    "pt-pt": "por",
    "pt": "pob",
    "es": "spa",
    "fr": "fre",
    "de": "ger",
    "it": "ita",
    "ja": "jpn",
    "ko": "kor",
    "en": "eng",
}

_UI_STRINGS: dict[str, dict[str, str]] = {
    "pt": {
        "title": "AutoSub Sync — Configurar Addon Stremio",
        "subtitle": (
            "Escolha até 3 idiomas em ordem de prioridade. Se não houver legenda no 1º idioma, "
            "o Stremio recebe o próximo na fila, sempre ranqueado por release e em UTF-8."
        ),
        "lang1": "1º idioma (prioridade máxima)",
        "lang2": "2º idioma (fallback opcional)",
        "lang3": "3º idioma (fallback opcional)",
        "none": "Nenhum",
        "install_app": "Instalar no Stremio",
        "install_web": "Abrir no Stremio Web",
        "copy": "Copiar URL do Manifest",
        "copied": "URL copiada!",
        "copy_prompt": "Copie a URL do manifest:",
        "cache_note": (
            "Para mudar a ordem dos idiomas depois, clique em Configure no addon dentro do Stremio "
            "(ou remova e instale a nova URL, pois o Stremio pode manter a configuração anterior em cache)."
        ),
        "privacy_note": "100% stateless — não armazenamos dados pessoais, histórico nem banco de dados.",
    },
    "en": {
        "title": "AutoSub Sync — Configure Stremio Addon",
        "subtitle": (
            "Pick up to 3 subtitle languages in priority order. If the 1st language is unavailable, "
            "Stremio falls back to the next one, ranked by release match and normalized to UTF-8."
        ),
        "lang1": "1st language (highest priority)",
        "lang2": "2nd language (optional fallback)",
        "lang3": "3rd language (optional fallback)",
        "none": "None",
        "install_app": "Install in Stremio",
        "install_web": "Open in Stremio Web",
        "copy": "Copy Manifest URL",
        "copied": "URL copied!",
        "copy_prompt": "Copy the manifest URL:",
        "cache_note": (
            "To change language order later, click Configure on the addon inside Stremio "
            "(or uninstall and install the new URL, as Stremio may cache the previous config)."
        ),
        "privacy_note": "100% stateless — no personal data, watch history, or database stored.",
    },
    "es": {
        "title": "AutoSub Sync — Configurar Addon de Stremio",
        "subtitle": (
            "Elige hasta 3 idiomas en orden de prioridad. Si no hay subtítulos en el 1º idioma, "
            "Stremio pasa al siguiente, siempre ordenados por release y en UTF-8."
        ),
        "lang1": "1º idioma (prioridad máxima)",
        "lang2": "2º idioma (alternativa opcional)",
        "lang3": "3º idioma (alternativa opcional)",
        "none": "Ninguno",
        "install_app": "Instalar en Stremio",
        "install_web": "Abrir en Stremio Web",
        "copy": "Copiar URL del Manifest",
        "copied": "¡URL copiada!",
        "copy_prompt": "Copia la URL del manifest:",
        "cache_note": (
            "Para cambiar el orden de idiomas después, haz clic en Configure en el addon dentro de Stremio "
            "(o desinstala e instala la nueva URL, ya que Stremio puede guardar en caché la configuración anterior)."
        ),
        "privacy_note": "100% stateless — no guardamos datos personales, historial ni base de datos.",
    },
}


def detect_browser_locale(
    accept_language: str | None,
    fallback_langs: tuple[str, ...] = ("pob", "por", "eng"),
) -> tuple[str, tuple[str, ...]]:
    """Parse Accept-Language into (ui_lang, default_subtitle_langs)."""
    if not accept_language:
        first = fallback_langs[0] if fallback_langs else "eng"
        ui = "pt" if first in ("pob", "por") else "es" if first == "spa" else "en"
        return ui, fallback_langs

    weighted: list[tuple[float, int, str]] = []
    for idx, part in enumerate(accept_language.split(",")):
        token = part.strip()
        if not token:
            continue
        pieces = [p.strip() for p in token.split(";")]
        tag = pieces[0].lower().replace("_", "-")
        q = 1.0
        for param in pieces[1:]:
            if param.lower().startswith("q="):
                try:
                    q = float(param[2:])
                except ValueError:
                    q = 0.0
        if q > 0.0:
            weighted.append((q, -idx, tag))

    weighted.sort(reverse=True)
    for _, _, tag in weighted:
        primary = tag.split("-", 1)[0]
        ui = "pt" if primary == "pt" else "es" if primary == "es" else "en"
        sub_primary = _BROWSER_TO_SUB_LANG.get(tag) or _BROWSER_TO_SUB_LANG.get(primary)
        if sub_primary:
            langs = (sub_primary,) if sub_primary == "eng" else (sub_primary, "eng")
            return ui, langs

    return "en", ("eng",)

MANIFEST: dict[str, Any] = {
    "id": "org.autosubsync.stremio",
    "version": "0.2.0",
    "name": "AutoSub Sync",
    "description": (
        "Smart Stremio subtitle selector: picks the top 3 release/hash-matched subtitles per "
        "language in UTF-8, filtering out CAM/Trailer junk (live audio sync runs via local MPV agent)."
    ),
    "resources": ["subtitles"],
    "types": ["movie", "series"],
    "idPrefixes": ["tt"],
    "catalogs": [],
    "behaviorHints": {
        "configurable": True,
        "configurationRequired": False,
    },
}


@dataclass
class AddonConfig:
    public_url: str | None = None
    signing_secret: str | None = None
    languages: tuple[str, ...] = ("pob", "por", "eng")
    rate_limit_rpm: int = 60


def parse_languages_param(langs_param: str) -> tuple[str, ...]:
    """Validate and deduplicate up to 3 comma-separated ISO 639-2/B language codes."""
    raw_items = [item.strip().lower() for item in langs_param.split(",") if item.strip()]
    if not raw_items or len(raw_items) > MAX_CONFIG_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Select between 1 and {MAX_CONFIG_LANGUAGES} languages",
        )
    deduped: list[str] = []
    for code in raw_items:
        if code not in SUPPORTED_LANGUAGES:
            raise HTTPException(status_code=400, detail="Unsupported language code")
        if code not in deduped:
            deduped.append(code)
    return tuple(deduped)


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


def _build_manifest(languages: tuple[str, ...] | None = None) -> dict[str, Any]:
    data = dict(MANIFEST)
    if languages:
        chain = " › ".join(code.upper() for code in languages)
        data["name"] = f"AutoSub Sync ({chain})"
        data["description"] = (
            f"Priority: {chain}. Stateless Stremio subtitle addon with fuzzy release matching "
            "and UTF-8 normalization."
        )
    return data


def _render_configure_html(
    base_url: str,
    default_langs: tuple[str, ...],
    ui_lang: str = "en",
) -> str:
    lang_code = ui_lang if ui_lang in _UI_STRINGS else "en"
    t = _UI_STRINGS[lang_code]
    safe_base = html.escape(base_url.rstrip("/"), quote=True)
    initial = [c for c in default_langs if c in SUPPORTED_LANGUAGES][:MAX_CONFIG_LANGUAGES]
    if not initial:
        initial = ["eng"]

    def _options(selected: str, *, allow_none: bool) -> str:
        parts: list[str] = []
        if allow_none:
            sel = " selected" if not selected else ""
            parts.append(f'<option value="" data-i18n-none{sel}>{html.escape(t["none"])}</option>')
        for code, label in SUPPORTED_LANGUAGES.items():
            sel = " selected" if code == selected else ""
            parts.append(f'<option value="{code}"{sel}>{html.escape(label)} ({code.upper()})</option>')
        return "".join(parts)

    sel1 = initial[0]
    sel2 = initial[1] if len(initial) > 1 else ""
    sel3 = initial[2] if len(initial) > 2 else ""
    i18n_json = json.dumps(_UI_STRINGS, ensure_ascii=False).replace("<", "\\u003c")

    lang_buttons = "".join(
        f"<button type='button' class='lang-btn' data-ui='{code}' "
        f"aria-pressed='{'true' if code == lang_code else 'false'}'>{code.upper()}</button>"
        for code in ("pt", "en", "es")
    )

    return (
        f"<!doctype html><html lang='{lang_code}'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<meta name='color-scheme' content='light dark'>"
        f"<title>{html.escape(t['title'])}</title>"
        "<style>"
        ":root{"
        "--bg:#f5f8f6;--card:#ffffff;--text:#16221c;--muted:#52665c;--border:#d3dfd8;"
        "--brand:#226e4a;--brand-hover:#1c5c3e;--brand-text:#ffffff;--code-bg:#edf3ef;--code-text:#1d5e3f;"
        "color-scheme:light dark;font-family:system-ui,-apple-system,sans-serif"
        "}"
        "@media (prefers-color-scheme:dark){:root{"
        "--bg:#0c110f;--card:#121a16;--text:#e6ede9;--muted:#8fa399;--border:#23322b;"
        "--brand:#247a52;--brand-hover:#2c8f60;--brand-text:#f2fbf6;--code-bg:#0d1411;--code-text:#72c499"
        "}}"
        "*{box-sizing:border-box}"
        "body{margin:0;min-height:100svh;display:grid;place-items:center;padding:1.25rem;"
        "background:var(--bg);color:var(--text)}"
        "main{width:100%;max-width:30rem;background:var(--card);border:1px solid var(--border);"
        "border-radius:1rem;padding:1.5rem;display:grid;gap:1rem}"
        ".top{display:flex;justify-content:space-between;align-items:center;gap:.75rem}"
        ".lang-switch{display:inline-flex;gap:.25rem}"
        ".lang-btn{padding:.28rem .55rem;border-radius:.45rem;border:1px solid var(--border);"
        "background:transparent;color:var(--muted);font:600 .78rem ui-monospace,monospace;cursor:pointer}"
        ".lang-btn[aria-pressed='true']{background:var(--brand);border-color:var(--brand);color:var(--brand-text)}"
        "h1{margin:0;font-size:1.45rem;letter-spacing:-.02em}"
        "p{margin:0;color:var(--muted);line-height:1.5;font-size:.95rem}"
        ".field{display:grid;gap:.35rem}"
        "label{font-size:.88rem;font-weight:600}"
        "select{width:100%;padding:.65rem .75rem;border-radius:.6rem;border:1px solid var(--border);"
        "background:var(--bg);color:var(--text);font:inherit}"
        ".actions{display:grid;gap:.6rem;margin-top:.25rem}"
        ".btn{display:inline-flex;justify-content:center;align-items:center;padding:.8rem 1rem;"
        "border-radius:.65rem;font:600 .98rem system-ui,sans-serif;text-decoration:none;cursor:pointer;"
        "border:1px solid transparent}"
        ".btn-primary{background:var(--brand);color:var(--brand-text)}"
        ".btn-primary:hover{background:var(--brand-hover)}"
        ".btn-secondary{background:transparent;color:var(--text);border-color:var(--border)}"
        ".btn-secondary:hover{border-color:var(--brand)}"
        ".url-box{background:var(--code-bg);border:1px solid var(--border);border-radius:.6rem;"
        "padding:.65rem .75rem;font:500 .8rem ui-monospace,monospace;word-break:break-all;color:var(--code-text)}"
        ".note{font-size:.82rem;color:var(--muted);text-align:center;margin-top:.25rem}"
        "</style></head><body>"
        f"<main data-base='{safe_base}' data-ui='{lang_code}'>"
        f"<div class='top'><h1>AutoSub Sync</h1><div class='lang-switch' role='group' aria-label='Interface language'>{lang_buttons}</div></div>"
        f"<p id='i18n-subtitle'>{html.escape(t['subtitle'])}</p>"
        f"<div class='field'><label id='i18n-lang1' for='lang1'>{html.escape(t['lang1'])}</label>"
        f"<select id='lang1'>{_options(sel1, allow_none=False)}</select></div>"
        f"<div class='field'><label id='i18n-lang2' for='lang2'>{html.escape(t['lang2'])}</label>"
        f"<select id='lang2'>{_options(sel2, allow_none=True)}</select></div>"
        f"<div class='field'><label id='i18n-lang3' for='lang3'>{html.escape(t['lang3'])}</label>"
        f"<select id='lang3'>{_options(sel3, allow_none=True)}</select></div>"
        "<div class='actions'>"
        f"<a id='install-app' class='btn btn-primary' href='#'>{html.escape(t['install_app'])}</a>"
        f"<a id='install-web' class='btn btn-secondary' href='#' target='_blank' rel='noopener'>{html.escape(t['install_web'])}</a>"
        f"<button id='copy-btn' class='btn btn-secondary' type='button'>{html.escape(t['copy'])}</button>"
        "</div>"
        "<div id='manifest-url' class='url-box' aria-live='polite'></div>"
        f"<p id='i18n-cache' class='note'>{html.escape(t['cache_note'])}</p>"
        f"<p id='i18n-privacy' class='note'>{html.escape(t['privacy_note'])}</p>"
        "</main>"
        "<script>"
        "(()=>{"
        f"const I18N={i18n_json};"
        "const main=document.querySelector('main');"
        "const base=(main.dataset.base||window.location.origin).replace(/\\/+$/,'');"
        "const selects=['lang1','lang2','lang3'].map(id=>document.getElementById(id));"
        "const appLink=document.getElementById('install-app');"
        "const webLink=document.getElementById('install-web');"
        "const copyBtn=document.getElementById('copy-btn');"
        "const urlBox=document.getElementById('manifest-url');"
        "const langBtns=[...document.querySelectorAll('.lang-btn')];"
        "let ui=main.dataset.ui||'en';"
        "let currentUrl='';"
        "function applyUi(code){"
        "if(!I18N[code])return;"
        "ui=code;"
        "const s=I18N[code];"
        "document.documentElement.lang=code;"
        "document.title=s.title;"
        "document.getElementById('i18n-subtitle').textContent=s.subtitle;"
        "document.getElementById('i18n-lang1').textContent=s.lang1;"
        "document.getElementById('i18n-lang2').textContent=s.lang2;"
        "document.getElementById('i18n-lang3').textContent=s.lang3;"
        "document.querySelectorAll('option[data-i18n-none]').forEach(o=>o.textContent=s.none);"
        "appLink.textContent=s.install_app;"
        "webLink.textContent=s.install_web;"
        "copyBtn.textContent=s.copy;"
        "document.getElementById('i18n-cache').textContent=s.cache_note;"
        "document.getElementById('i18n-privacy').textContent=s.privacy_note;"
        "langBtns.forEach(b=>b.setAttribute('aria-pressed',b.dataset.ui===code?'true':'false'));"
        "}"
        "function update(){"
        "const chosen=[];"
        "for(const s of selects){if(s.value&&!chosen.includes(s.value))chosen.push(s.value);}"
        "const path='/'+chosen.join(',')+'/manifest.json';"
        "currentUrl=base+path;"
        "const stripped=currentUrl.replace(/^https?:\\/\\//,'');"
        "appLink.href='stremio://'+stripped;"
        "webLink.href='https://web.stremio.com/#/addons?addon='+encodeURIComponent(currentUrl);"
        "urlBox.textContent=currentUrl;"
        "}"
        "langBtns.forEach(b=>b.addEventListener('click',()=>applyUi(b.dataset.ui)));"
        "selects.forEach(s=>s.addEventListener('change',update));"
        "copyBtn.addEventListener('click',async()=>{"
        "const s=I18N[ui]||I18N.en;"
        "try{await navigator.clipboard.writeText(currentUrl);copyBtn.textContent=s.copied;"
        "setTimeout(()=>copyBtn.textContent=(I18N[ui]||I18N.en).copy,1800);}"
        "catch{window.prompt(s.copy_prompt,currentUrl);}"
        "});"
        "update();"
        "})();"
        "</script></body></html>"
    )


def create_app(
    config: AddonConfig | None = None,
    providers: list[SubtitleProvider] | None = None,
) -> FastAPI:
    cfg = config or AddonConfig(
        public_url=os.getenv("ADDON_PUBLIC_URL"),
        languages=tuple(
            x.strip().lower()
            for x in os.getenv("SUBTITLE_LANGUAGES", "pob,por,eng").split(",")
            if x.strip()
        )[:MAX_CONFIG_LANGUAGES],
        rate_limit_rpm=int(os.getenv("AUTOSUB_RATE_LIMIT_RPM", "60")),
    )
    active_providers = providers if providers is not None else build_configured_providers()
    os_rest_provider = next(
        (p for p in active_providers if isinstance(p, OpenSubtitlesRestProvider)),
        None,
    )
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

    def _configure_response(request: Request, langs: tuple[str, ...] | None = None) -> HTMLResponse:
        ui_lang, detected_langs = detect_browser_locale(
            request.headers.get("accept-language"),
            fallback_langs=cfg.languages,
        )
        # Use configured public URL when set; otherwise let the browser use window.location.origin.
        page = _render_configure_html(cfg.public_url or "", langs or detected_langs, ui_lang=ui_lang)
        return HTMLResponse(
            content=page,
            headers={
                "Content-Security-Policy": (
                    "default-src 'none'; style-src 'unsafe-inline'; "
                    "script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'"
                ),
                "Referrer-Policy": "no-referrer",
                "Vary": "Accept-Language",
            },
        )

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

    @app.get("/", response_class=HTMLResponse)
    @app.get("/configure", response_class=HTMLResponse)
    async def configure_default(request: Request) -> HTMLResponse:
        return _configure_response(request)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/manifest.json")
    async def manifest() -> dict[str, Any]:
        return _build_manifest()

    async def _handle_subtitles(
        request: Request,
        media_type: str,
        media_id: str,
        extra: str | None = None,
        languages: tuple[str, ...] | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        if media_type not in ("movie", "series"):
            return {"subtitles": []}
        if not _IMDB_ID_RE.fullmatch(media_id):
            raise HTTPException(status_code=400, detail="Invalid media_id format")

        active_langs = languages or cfg.languages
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
                languages=active_langs,
            )
            candidates.extend(found)

        if not candidates:
            return {"subtitles": []}

        lang_rank = {lang: i for i, lang in enumerate(active_langs)}
        video_is_cam = is_cam_release(filename)

        by_lang: dict[str, list[tuple[tuple[int, float], dict[str, Any]]]] = {
            lang: [] for lang in active_langs
        }
        for cand in candidates:
            is_os_file = parse_opensubtitles_file_id(cand.url) is not None
            if (not is_os_file and not is_allowed_subtitle_url(cand.url)) or cand.lang not in lang_rank:
                continue
            cand_label = cand.release_name or cand.filename
            if is_trailer_release(cand_label, cand.release_other):
                continue

            cand_is_cam = is_cam_release(cand_label, cand.release_format)
            cam_penalty = 1 if (cand_is_cam and not video_is_cam) else 0
            rel_score = score_release_match(
                filename,
                cand_label,
                release_group=cand.release_group,
                release_format=cand.release_format,
                hash_matched=cand.hash_matched,
            )
            pop_bonus = min(5.0, math.log10(cand.download_count + 1)) if cand.download_count > 0 else 0.0
            # Route through /download to guarantee UTF-8 decoding (Windows-1252/ISO-8859-1 -> UTF-8).
            sub_url = _build_download_url(request, cand)
            by_lang[cand.lang].append(
                (
                    (cam_penalty, -(rel_score + pop_bonus)),
                    {
                        "id": f"match-{cand.provider}-{cand.external_sub_id}",
                        "url": sub_url,
                        "lang": cand.lang,
                    },
                )
            )

        selected: list[dict[str, Any]] = []
        for lang in active_langs:
            entries = by_lang[lang]
            if not entries:
                continue
            # Drop CAM/TS/TC subtitles whenever at least one clean release exists for this language.
            clean_entries = [item for item in entries if item[0][0] == 0]
            pool = clean_entries if clean_entries else entries
            pool.sort(key=lambda item: item[0])
            selected.extend(entry for _, entry in pool[:MAX_SUBTITLES_PER_LANGUAGE])

        return {"subtitles": selected}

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

        os_file_id = parse_opensubtitles_file_id(source_url)
        if os_file_id is None and not is_allowed_subtitle_url(source_url):
            raise HTTPException(status_code=403, detail="Subtitle host not allowed")

        try:
            target_url = source_url
            if os_file_id is not None:
                if os_rest_provider is None:
                    raise ValueError("OpenSubtitles provider not configured")
                target_url = await os_rest_provider.resolve_download_url(os_file_id)
            raw_bytes = await fetch_subtitle_bytes(target_url)
            subs = load_subtitles(raw_bytes)
            if abs(offset) > 1e-3 or abs(scale - 1.0) > 1e-6:
                subs = apply_timing(subs, offset_ms=offset, scale=scale)
            output_text = serialize_subtitles(subs, fmt=fmt)
        except Exception:
            logger.warning("Failed to fetch/process subtitle for key=%s", sub_key)
            raise HTTPException(status_code=502, detail="Failed to process subtitle") from None

        media_type = "text/vtt; charset=utf-8" if fmt == "vtt" else "text/plain; charset=utf-8"
        return PlainTextResponse(content=output_text, media_type=media_type)

    # Per-user configurable routes (up to 3 prioritized languages encoded in the manifest URL).
    @app.get("/{langs}/configure", response_class=HTMLResponse)
    async def configure_with_langs(request: Request, langs: str) -> HTMLResponse:
        return _configure_response(request, parse_languages_param(langs))

    @app.get("/{langs}/manifest.json")
    async def manifest_with_langs(langs: str) -> dict[str, Any]:
        return _build_manifest(parse_languages_param(langs))

    @app.get("/{langs}/subtitles/{media_type}/{media_id}.json")
    async def subtitles_with_langs_no_extra(
        request: Request,
        langs: str,
        media_type: str,
        media_id: str,
    ) -> dict[str, list[dict[str, Any]]]:
        return await _handle_subtitles(
            request,
            media_type,
            media_id,
            extra=None,
            languages=parse_languages_param(langs),
        )

    @app.get("/{langs}/subtitles/{media_type}/{media_id}/{extra:path}.json")
    async def subtitles_with_langs_extra(
        request: Request,
        langs: str,
        media_type: str,
        media_id: str,
        extra: str,
    ) -> dict[str, list[dict[str, Any]]]:
        return await _handle_subtitles(
            request,
            media_type,
            media_id,
            extra=extra,
            languages=parse_languages_param(langs),
        )

    return app


app = create_app()
