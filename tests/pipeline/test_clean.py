"""Tests for the clean step, driven by the committed 20-post sample.

The sample holds 18 genuine interview experiences and 2 off-topic posts (one
question bank, one competitive-exam story); it is the fixture that keeps the
filters honest as they are tuned.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from pipeline.clean import (
    clean_post,
    clean_text,
    count_words,
    drop_reason,
    format_summary,
    normalise_text,
    run,
)
from pipeline.io import read_jsonl, write_jsonl

SAMPLE_PATH = Path(__file__).resolve().parents[2] / "data" / "samples" / "gfg_posts_sample.jsonl"


@pytest.fixture(scope="module")
def sample_posts() -> list[dict[str, Any]]:
    return list(read_jsonl(SAMPLE_PATH))


# --- text normalisation -------------------------------------------------


def test_normalise_collapses_whitespace_and_unicode() -> None:
    raw = "Round 1:  online   test\r\n\r\n\r\n\r\nResult: “selected”  "
    assert normalise_text(raw) == 'Round 1: online test\n\nResult: "selected"'


def test_normalise_removes_zero_width_characters() -> None:
    assert normalise_text("off​campus﻿ drive") == "offcampus drive"


def test_clean_text_removes_boilerplate_lines() -> None:
    raw = "\n".join(
        [
            "Table of Content",
            "Round 1: Online Assessment",
            "Comment",
            "More info",
            "Advertise with us",
            "Try it",
            "I had to comment on my approach.",
            "Last Updated : 12 Mar, 2024",
        ]
    )
    cleaned = clean_text(raw)
    assert cleaned == "Round 1: Online Assessment\nI had to comment on my approach."


def test_clean_text_is_idempotent() -> None:
    raw = "Comment\nRound 1:  OA\n\n\n\nVerdict: Selected"
    once = clean_text(raw)
    assert clean_text(once) == once


def test_count_words() -> None:
    assert count_words("one two  three\nfour") == 4


# --- drop rules ---------------------------------------------------------


def test_short_post_is_dropped() -> None:
    body = "I applied and was selected after one interview round. " * 2
    assert count_words(body) < 120
    assert drop_reason("Infosys Interview Experience", body) == "too_short"


def test_long_enough_post_is_kept() -> None:
    body = "The interview round covered trees and graphs and I was selected. " * 20
    assert drop_reason("Infosys Interview Experience", body) is None


def test_empty_post_is_dropped() -> None:
    assert drop_reason("Infosys Interview Experience", "") == "empty_text"


def test_title_without_keyword_is_kept_when_body_has_signals() -> None:
    """~10% of real experiences have unusual titles, so the body gets a vote."""
    body = "Round 1 was an OA. The HR round went well and I was selected. " * 20
    assert drop_reason("IBM On Campus Drive 2025", body) is None


def test_off_topic_title_and_body_is_dropped() -> None:
    body = "This article explains how hash tables resize when the load factor grows. " * 20
    assert drop_reason("How Big Tech Checks Username Availability", body) == "not_interview"


@pytest.mark.parametrize(
    "title",
    [
        "Facebook(Meta) SDE Sheet: Interview Questions and Answers",
        "Top 50 Database Interview Questions and Answers for 2025",
        "90 Most Asked Aptitude and Reasoning Questions in Interviews",
        "Goldman Sachs SDE Sheet for Interview Preparation",
    ],
)
def test_question_banks_are_always_dropped(title: str) -> None:
    """Question banks are long and full of interview words, so they get a hard filter."""
    body = "Round 1 interview: the HR asked this and the technical interviewer asked that. " * 30
    assert drop_reason(title, body) == "question_bank"


@pytest.mark.parametrize(
    "title",
    [
        '"GATE CSE Exam Experience & Strategy: What Worked for Me"',
        "My JEE Main 2025 Experience",
        "UPSC Interview Experience 2016",
        "IBPS PO Interview Experience",
        "NDA - SSB Interview Experience",
        "My SSC CHSL Tier-I Exam Experience",
        "My NEET Experience",
    ],
)
def test_exam_stories_are_always_dropped(title: str) -> None:
    body = "Round 1 interview: I was selected after the technical and HR rounds. " * 30
    assert drop_reason(title, body) == "exam_story"


def test_clean_post_keeps_fields_and_adds_word_count() -> None:
    post = {
        "post_id": "abc",
        "url": "https://example.test/post",
        "title": "Zoho Interview Experience",
        "text": "Comment\nRound 1: OA.",
    }
    cleaned, reason = clean_post(post)
    assert cleaned["post_id"] == "abc"
    assert cleaned["url"] == "https://example.test/post"
    assert cleaned["title"] == "Zoho Interview Experience"
    assert cleaned["text"] == "Round 1: OA."
    assert cleaned["word_count"] == 3
    assert reason == "too_short"


# --- end to end on the sample ------------------------------------------


def test_run_on_sample_keeps_18_and_drops_2(tmp_path: Path) -> None:
    out_path = tmp_path / "posts.jsonl"
    dropped_path = tmp_path / "dropped.jsonl"

    counts = run(SAMPLE_PATH, out_path, dropped_path)

    assert counts["read"] == 20
    assert counts["kept"] == 18
    kept = list(read_jsonl(out_path))
    dropped = list(read_jsonl(dropped_path))
    assert len(kept) == 18
    assert len(dropped) == 2
    assert {row["reason"] for row in dropped} == {"question_bank", "exam_story"}
    assert [row["title"] for row in dropped] == [
        "Facebook(Meta) SDE Sheet: Interview Questions and Answers",
        '"GATE CSE Exam Experience & Strategy: What Worked for Me"',
    ]


def test_sample_keeps_posts_with_unusual_titles(tmp_path: Path) -> None:
    """The sample's keyword-free title must survive on body signals alone."""
    out_path = tmp_path / "posts.jsonl"
    run(SAMPLE_PATH, out_path, tmp_path / "dropped.jsonl")
    titles = {row["title"] for row in read_jsonl(out_path)}
    assert "IBM On Campus Drive 2025" in titles


def test_run_is_idempotent(tmp_path: Path) -> None:
    out_path = tmp_path / "posts.jsonl"
    dropped_path = tmp_path / "dropped.jsonl"
    run(SAMPLE_PATH, out_path, dropped_path)
    first = out_path.read_text(encoding="utf-8")
    run(SAMPLE_PATH, out_path, dropped_path)
    assert out_path.read_text(encoding="utf-8") == first


def test_every_dropped_post_has_a_reason(tmp_path: Path, sample_posts: list[dict[str, Any]]) -> None:
    dropped_path = tmp_path / "dropped.jsonl"
    run(SAMPLE_PATH, tmp_path / "posts.jsonl", dropped_path)
    sample_ids = {post["post_id"] for post in sample_posts}
    for row in read_jsonl(dropped_path):
        assert row["post_id"] in sample_ids
        assert row["reason"]
        assert row["url"]


def test_summary_lists_kept_and_each_drop_reason(tmp_path: Path) -> None:
    out_path = tmp_path / "posts.jsonl"
    dropped_path = tmp_path / "dropped.jsonl"
    counts = run(SAMPLE_PATH, out_path, dropped_path)
    summary = format_summary(counts, out_path, dropped_path)
    assert "kept:    18" in summary
    assert "dropped: 2" in summary
    for reason in ("question_bank", "exam_story", "empty_text", "too_short", "not_interview"):
        assert reason in summary


# --- io helpers ---------------------------------------------------------


def test_write_then_read_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "rows.jsonl"
    rows = [{"post_id": "1", "title": "Zoho Interview Experience — round 1"}, {"post_id": "2"}]
    assert write_jsonl(path, rows) == 2
    assert list(read_jsonl(path)) == rows


def test_read_jsonl_skips_blank_and_malformed_lines(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text('{"post_id": "1"}\n\nnot json\n{"post_id": "2"}\n', encoding="utf-8")
    assert [row["post_id"] for row in read_jsonl(path)] == ["1", "2"]


def test_write_jsonl_truncates_previous_output(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    write_jsonl(path, [{"post_id": str(index)} for index in range(5)])
    write_jsonl(path, [{"post_id": "only"}])
    assert [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] == [
        {"post_id": "only"}
    ]
