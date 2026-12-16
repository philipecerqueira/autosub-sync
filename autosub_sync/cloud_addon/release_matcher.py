"""Fuzzy release matcher scoring subtitle filenames against video releases."""

from __future__ import annotations

import re
from dataclasses import dataclass

_SOURCES = {
    "web-dl": ("web-dl", "webdl", "web.dl"),
    "webrip": ("webrip", "web-rip", "web.rip"),
    "bluray": ("bluray", "blu-ray", "bdrip", "brrip", "bdremux", "blurip"),
    "remux": ("remux",),
    "hdtv": ("hdtv", "pdtv"),
    "dvdrip": ("dvdrip", "dvd-rip"),
    "cam": ("cam", "hdcam", "telesync", "telecine", "hdts", "hd-ts"),
}
_JUNK_FORMATS = {"cam", "telesync", "telecine", "ts", "tc"}
_TRAILER_TOKENS = {"trailer", "teaser", "sample"}

_RESOLUTIONS = ("2160p", "4k", "1080p", "720p", "480p")

_CODECS = {
    "hevc": ("x265", "h265", "h.265", "hevc"),
    "avc": ("x264", "h264", "h.264", "avc"),
    "av1": ("av1",),
    "xvid": ("xvid", "divx"),
}

_KNOWN_GROUPS = {
    "yts",
    "yify",
    "rarbg",
    "sparks",
    "ntb",
    "flux",
    "galaxyrg",
    "tigole",
    "qxr",
    "psa",
    "cmrg",
    "fgt",
    "geckos",
    "ettv",
    "eztv",
    "syncopy",
    "framestor",
    "epsilon",
    "ntg",
    "deflate",
    "successfulcrab",
    "amzn",
    "nf",
    "dsnp",
    "hmax",
    "atvp",
    "tgx",
    "mx",
}


@dataclass(frozen=True)
class ReleaseInfo:
    tokens: frozenset[str]
    group: str | None
    source: str | None
    resolution: str | None
    codec: str | None


def parse_release(name: str | None) -> ReleaseInfo:
    if not name:
        return ReleaseInfo(frozenset(), None, None, None, None)

    cleaned = re.sub(r"\.(mkv|mp4|avi|mov|wmv|webm|srt|vtt|ass|ssa)$", "", name.strip(), flags=re.I)
    lower = cleaned.lower()
    raw_tokens = re.findall(r"[a-z0-9]+", lower)
    token_set = frozenset(raw_tokens)

    source = None
    for canonical, patterns in _SOURCES.items():
        if any(p in lower for p in patterns):
            source = canonical
            break
    if source is None and ({"ts", "tc"} & token_set):
        source = "cam"

    resolution = None
    for res in _RESOLUTIONS:
        if res in token_set:
            resolution = "2160p" if res == "4k" else res
            break

    codec = None
    for canonical, patterns in _CODECS.items():
        if any(p in lower for p in patterns):
            codec = canonical
            break

    # Detect release group: known group token or trailing "-GROUP" tag.
    group = None
    for tok in reversed(raw_tokens):
        if tok in _KNOWN_GROUPS:
            group = "yts" if tok == "yify" else tok
            break
    if group is None:
        m = re.search(r"-([a-z0-9]{2,16})(?:\[[^\]]+\])?$", lower)
        if m and m.group(1) not in {"dl", "rip", "ray", "264", "265"}:
            group = m.group(1)

    return ReleaseInfo(
        tokens=token_set,
        group=group,
        source=source,
        resolution=resolution,
        codec=codec,
    )


def is_trailer_release(
    candidate_name: str | None,
    release_other: str | None = None,
) -> bool:
    """Return True if subtitle is a trailer/teaser/sample rather than a full feature."""
    if release_other and release_other.strip().lower() in _TRAILER_TOKENS:
        return True
    if not candidate_name:
        return False
    tokens = set(re.findall(r"[a-z0-9]+", candidate_name.lower()))
    return bool(tokens & _TRAILER_TOKENS)


def is_cam_release(
    candidate_name: str | None,
    release_format: str | None = None,
) -> bool:
    """Return True if subtitle targets a CAM/Telesync/Telecine recording."""
    if release_format and release_format.strip().lower() in _JUNK_FORMATS:
        return True
    return parse_release(candidate_name).source == "cam"


def score_release_match(
    video_filename: str | None,
    candidate_name: str | None,
    *,
    release_group: str | None = None,
    release_format: str | None = None,
    hash_matched: bool = False,
) -> float:
    """Return similarity score between a video filename and a subtitle release name."""
    score = 100.0 if hash_matched else 0.0
    if not video_filename or not candidate_name:
        return score

    vid = parse_release(video_filename)
    cand = parse_release(candidate_name)
    cand_group = cand.group or (release_group.strip().lower() if release_group else None)
    cand_source = cand.source
    if cand_source is None and release_format:
        cand_source = parse_release(release_format).source

    if not vid.tokens or not cand.tokens:
        return score

    if vid.group and cand_group and vid.group == cand_group:
        score += 40.0
    if vid.source and cand_source:
        if vid.source == cand_source:
            score += 25.0
        elif {vid.source, cand_source} == {"web-dl", "webrip"}:
            score += 15.0
        elif cand_source == "cam" and vid.source != "cam":
            score -= 40.0
    if vid.resolution and cand.resolution and vid.resolution == cand.resolution:
        score += 10.0
    if vid.codec and cand.codec and vid.codec == cand.codec:
        score += 10.0

    union = len(vid.tokens | cand.tokens)
    if union > 0:
        jaccard = len(vid.tokens & cand.tokens) / union
        score += 15.0 * jaccard

    return round(score, 2)
