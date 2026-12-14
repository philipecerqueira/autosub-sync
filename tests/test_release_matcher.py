"""Tests for fuzzy release matching."""

from __future__ import annotations

from autosub_sync.cloud_addon.release_matcher import score_release_match


def test_fuzzy_release_matcher_ranks_matching_group_and_source_highest() -> None:
    video = "Inception.2010.1080p.BluRay.x264-SPARKS.mkv"
    good = "Inception.2010.1080p.BluRay.x264-SPARKS.srt"
    partial = "Inception.2010.1080p.WEB-DL.x265-RARBG.srt"
    bad = "Inception.2010.HDCAM.XviD-UNKNOWN.srt"

    s_good = score_release_match(video, good)
    s_partial = score_release_match(video, partial)
    s_bad = score_release_match(video, bad)

    assert s_good > s_partial > s_bad
    assert s_good >= 90.0
