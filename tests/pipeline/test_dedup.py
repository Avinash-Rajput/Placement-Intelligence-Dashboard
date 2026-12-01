"""Tests for the dedup step.

The core fixture is the one the issue asks for: two near-identical posts (the
same story, reworded and with a sentence added) and one unrelated post, which
together pin down both halves of the behaviour — the repost is removed, the
different story survives.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from pipeline.dedup import (
    DEFAULT_THRESHOLD,
    build_matrix,
    dedup_posts,
    drop_exact_duplicates,
    drop_near_duplicates,
    fingerprint,
    format_summary,
    iter_similar_pairs,
    run,
    title_subject,
    titles_disagree,
)
from pipeline.io import read_jsonl, write_jsonl

AMAZON_STORY = (
    "I applied to Amazon through the campus drive in August 2025. "
    "Round 1 was an online assessment on HackerRank with two coding questions, "
    "one on sliding window maximum and one on a binary search tree traversal. "
    "Round 2 was a technical interview where the interviewer asked me to design "
    "an LRU cache and then discussed the time complexity of my solution. "
    "Round 3 was a bar raiser round focused on leadership principles, mostly "
    "behavioural questions about ownership and customer obsession. "
    "I received the offer two weeks later for the SDE 1 role."
)

# The same story reposted with a handful of phrases reworded. It scores ~0.94,
# the band the genuine reposts in the real corpus land in (0.91-1.00), so this
# fixture exercises the threshold rather than sitting far above it.
AMAZON_STORY_REPOST = (
    "I applied to Amazon through the campus placement drive in August 2025. "
    "Round 1 was an online assessment on HackerRank with two coding questions, "
    "one on sliding window maximum and one on a binary search tree traversal. "
    "Round 2 was a technical interview in which the interviewer asked me to design "
    "an LRU cache and then discussed the time complexity of my own solution. "
    "Round 3 was a bar raiser round centred on leadership principles, mostly "
    "behavioural questions about ownership and customer obsession. "
    "I received the offer two weeks later for the SDE 1 role at Amazon."
)

INFOSYS_STORY = (
    "Infosys visited our college for the Systems Engineer role in March 2025. "
    "The first stage was an aptitude test covering quantitative reasoning, "
    "verbal ability and logical puzzles, with a separate pseudocode section. "
    "After clearing it I had a technical interview about DBMS normalisation, "
    "joins in SQL and the difference between a process and a thread. "
    "The HR round asked about relocation, my family background and why Infosys. "
    "The results were announced on the college portal a month afterwards."
)


def make_post(post_id: str, text: str, title: str = "Interview Experience") -> dict[str, Any]:
    return {
        "post_id": post_id,
        "url": f"https://www.geeksforgeeks.org/{post_id}/",
        "title": title,
        "text": text,
    }


@pytest.fixture
def near_duplicate_corpus() -> list[dict[str, Any]]:
    """Two near-identical posts and one genuinely different post."""
    return [
        make_post("amazon-1", AMAZON_STORY),
        make_post("amazon-2", AMAZON_STORY_REPOST),
        make_post("infosys-1", INFOSYS_STORY),
    ]


# --- exact duplicates ---------------------------------------------------


def test_fingerprint_ignores_case_punctuation_and_spacing() -> None:
    assert fingerprint("Round 1: Online test.") == fingerprint("round 1  online   test")


def test_fingerprint_differs_for_different_stories() -> None:
    assert fingerprint(AMAZON_STORY) != fingerprint(INFOSYS_STORY)


def test_exact_duplicates_are_removed_once() -> None:
    posts = [
        make_post("a", AMAZON_STORY),
        make_post("b", AMAZON_STORY.upper()),  # same text, different case
        make_post("c", INFOSYS_STORY),
    ]
    kept, pairs = drop_exact_duplicates(posts)

    assert [post["post_id"] for post in kept] == ["a", "c"]
    assert len(pairs) == 1
    assert pairs[0]["kind"] == "exact"
    assert pairs[0]["kept_id"] == "a"
    assert pairs[0]["removed_id"] == "b"
    assert pairs[0]["score"] == 1.0


def test_exact_duplicates_keep_the_longer_original_in_place() -> None:
    """The longer copy wins the slot, but keeps the first copy's position."""
    short = make_post("short", AMAZON_STORY)
    long = make_post("long", AMAZON_STORY + "!!!")  # identical once folded
    kept, pairs = drop_exact_duplicates([short, make_post("other", INFOSYS_STORY), long])

    assert [post["post_id"] for post in kept] == ["long", "other"]
    assert pairs[0]["kept_id"] == "long"
    assert pairs[0]["removed_id"] == "short"


# --- near duplicates ----------------------------------------------------


def test_near_duplicate_pair_scores_above_threshold(
    near_duplicate_corpus: list[dict[str, Any]],
) -> None:
    matrix = build_matrix([post["text"] for post in near_duplicate_corpus])
    pairs = list(iter_similar_pairs(matrix, DEFAULT_THRESHOLD))

    assert [(i, j) for i, j, _ in pairs] == [(0, 1)]
    assert pairs[0][2] > DEFAULT_THRESHOLD


def test_different_story_is_not_similar(near_duplicate_corpus: list[dict[str, Any]]) -> None:
    """The unrelated post must stay well below the threshold, not just under it."""
    matrix = build_matrix([post["text"] for post in near_duplicate_corpus])
    pairs = list(iter_similar_pairs(matrix, threshold=0.0))
    scores = {(i, j): score for i, j, score in pairs}

    assert scores[(0, 2)] < 0.3
    assert scores[(1, 2)] < 0.3


def test_near_duplicates_keep_the_longer_post(
    near_duplicate_corpus: list[dict[str, Any]],
) -> None:
    kept, pairs = drop_near_duplicates(near_duplicate_corpus)

    # amazon-2 is the longer telling of the same story; infosys-1 is untouched.
    assert [post["post_id"] for post in kept] == ["amazon-2", "infosys-1"]
    assert len(pairs) == 1
    assert pairs[0]["kind"] == "near"
    assert pairs[0]["kept_id"] == "amazon-2"
    assert pairs[0]["removed_id"] == "amazon-1"
    assert pairs[0]["score"] > DEFAULT_THRESHOLD


def test_chunking_does_not_change_the_result(
    near_duplicate_corpus: list[dict[str, Any]],
) -> None:
    """A chunk size below the corpus size must find the same pairs."""
    whole, _ = drop_near_duplicates(near_duplicate_corpus, chunk_size=10)
    chunked, _ = drop_near_duplicates(near_duplicate_corpus, chunk_size=1)

    assert [post["post_id"] for post in whole] == [post["post_id"] for post in chunked]


def test_titles_are_never_compared() -> None:
    """Posts sharing a repeated title but telling different stories both stay."""
    posts = [
        make_post("a", AMAZON_STORY, title="Amazon Interview Experience"),
        make_post("b", INFOSYS_STORY, title="Amazon Interview Experience"),
    ]
    kept, pairs = drop_near_duplicates(posts)

    assert len(kept) == 2
    assert pairs == []


def test_single_post_corpus_is_left_alone() -> None:
    posts = [make_post("only", AMAZON_STORY)]
    kept, pairs = drop_near_duplicates(posts)

    assert kept == posts
    assert pairs == []


# --- the cross-company review flag --------------------------------------


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Infosys Interview Experience for SDE", {"infosys"}),
        ("My Accenture Interview Experience", {"accenture"}),
        ("C-DoT Interview Experience (On-Campus)", {"cdot"}),
        ("ZS Associates 2024 | DAA | On-Campus", {"zs", "associates", "2024", "daa", "oncampus"}),
    ],
)
def test_title_subject_keeps_the_naming_part(title: str, expected: set[str]) -> None:
    assert title_subject(title) == expected


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        # Same company, written differently: not a disagreement.
        ("My Accenture Interview Experience", "Accenture Interview Experience", False),
        ("C-DOT Interview Experience For M.TECH", "CDoT Interview Experience", False),
        # Two companies: the case the flag exists for.
        ("Cognizant Interview Experience", "HCL Interview Experience", True),
        ("Schlumberger Interview Experience For SDE-1", "WinZO Games Interview Experience", True),
        # A title that names nothing is not evidence either way.
        ("Interview Experience", "HCL Interview Experience", False),
    ],
)
def test_titles_disagree(first: str, second: str, expected: bool) -> None:
    assert titles_disagree(first, second) is expected


def test_pairs_carry_the_mismatch_flag() -> None:
    """Same body under two company names: still removed, but flagged."""
    posts = [
        make_post("cognizant", AMAZON_STORY, title="Cognizant Interview Experience"),
        make_post("hcl", AMAZON_STORY, title="HCL Interview Experience"),
    ]
    _, pairs = drop_exact_duplicates(posts)

    assert len(pairs) == 1
    assert pairs[0]["title_mismatch"] is True


def test_same_company_pairs_are_not_flagged(
    near_duplicate_corpus: list[dict[str, Any]],
) -> None:
    _, pairs = drop_near_duplicates(near_duplicate_corpus)

    assert pairs[0]["title_mismatch"] is False


# --- the whole step -----------------------------------------------------


def test_dedup_posts_counts_both_kinds(near_duplicate_corpus: list[dict[str, Any]]) -> None:
    posts = [*near_duplicate_corpus, make_post("amazon-copy", AMAZON_STORY)]
    kept, pairs, counts = dedup_posts(posts)

    assert counts["read"] == 4
    assert counts["exact"] == 1
    assert counts["near"] == 1
    assert counts["kept"] == 2
    assert counts["title_mismatch"] == 0
    assert len(pairs) == 2
    assert [post["post_id"] for post in kept] == ["amazon-2", "infosys-1"]


def test_run_writes_both_files(tmp_path: Path, near_duplicate_corpus: list[dict[str, Any]]) -> None:
    in_path = tmp_path / "posts.jsonl"
    out_path = tmp_path / "posts_dedup.jsonl"
    duplicates_path = tmp_path / "duplicates.jsonl"
    write_jsonl(in_path, near_duplicate_corpus)

    counts = run(in_path, out_path, duplicates_path)

    assert counts["near"] == 1
    assert [post["post_id"] for post in read_jsonl(out_path)] == ["amazon-2", "infosys-1"]
    logged = list(read_jsonl(duplicates_path))
    assert [row["removed_id"] for row in logged] == ["amazon-1"]


def test_rerunning_removes_nothing(tmp_path: Path, near_duplicate_corpus: list[dict[str, Any]]) -> None:
    """Idempotence: the step's own output is already duplicate-free."""
    first_in = tmp_path / "posts.jsonl"
    first_out = tmp_path / "posts_dedup.jsonl"
    second_out = tmp_path / "posts_dedup_again.jsonl"
    write_jsonl(first_in, near_duplicate_corpus)

    run(first_in, first_out, tmp_path / "duplicates.jsonl")
    counts = run(first_out, second_out, tmp_path / "duplicates_again.jsonl")

    assert counts["exact"] == 0
    assert counts["near"] == 0
    assert list(read_jsonl(first_out)) == list(read_jsonl(second_out))


def test_posts_are_passed_through_unchanged(near_duplicate_corpus: list[dict[str, Any]]) -> None:
    """Dedup only removes rows; it never rewrites the ones it keeps."""
    kept, _, _ = dedup_posts(near_duplicate_corpus)

    assert kept[0] == near_duplicate_corpus[1]


def test_format_summary_reports_each_count() -> None:
    counts = Counter({"read": 10, "kept": 7, "exact": 2, "near": 1, "title_mismatch": 1})
    summary = format_summary(counts, Path("out.jsonl"), Path("duplicates.jsonl"))

    assert "read:    10" in summary
    assert "kept:    7" in summary
    assert "removed: 3" in summary
    assert "exact          2" in summary
    assert "near           1" in summary
    assert "1 pairs have titles naming different subjects" in summary
