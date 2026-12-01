"""Clean raw scraped posts and drop anything that is not an interview experience.

Input is whatever the separate `interview-scraper` tool produced
(`data/raw/gfg_posts.jsonl`); output is `data/clean/posts.jsonl`, plus a
`dropped.jsonl` next to it that records *why* every rejected post was rejected
so the filters can be audited instead of trusted.

Filtering is deliberately asymmetric:

* Two hard filters run first, whatever the body says, because question banks
  ("Top 50 ... Interview Questions", "SDE Sheet") and competitive-exam stories
  (GATE/JEE/UPSC/...) are full of interview vocabulary and would otherwise sail
  through every content check.
* The topic filter then needs *both* signals to fail before dropping: roughly a
  tenth of genuine experiences have an unusual title ("IBM On Campus Drive
  2025"), so a missing title keyword alone is not evidence of off-topic content.

Usage:
    python -m pipeline.clean --in data/raw/gfg_posts.jsonl --out data/clean/posts.jsonl
"""

from __future__ import annotations

import argparse
import logging
import re
import unicodedata
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Final

from pipeline.io import read_jsonl, write_jsonl

log = logging.getLogger(__name__)

#: Posts shorter than this (in words, after cleaning) carry too little detail to
#: extract rounds and questions from.
MIN_WORDS: Final[int] = 120

#: Navigation and footer lines the scraper leaves behind. Matched as whole
#: lines, case-insensitively, so a sentence that merely contains the word
#: ("I had to comment on the design") is never touched.
BOILERPLATE_LINES: Final[frozenset[str]] = frozenset(
    {
        "advertise with us",
        "comment",
        "comments",
        "courses",
        "explore",
        "follow",
        "improve",
        "improve article",
        "like",
        "more info",
        "next",
        "next article",
        "practice",
        "previous",
        "read more",
        "related articles",
        "report issue",
        "save",
        "share your thoughts in the comments",
        "similar reads",
        "subscribe",
        "suggest changes",
        "suggest improvement",
        "table of content",
        "table of contents",
        "trending now",
        "try it",
        "view all",
    }
)

#: Whole-line boilerplate that carries a varying tail (a date, a count).
BOILERPLATE_PREFIXES: Final[tuple[str, ...]] = (
    "last updated :",
    "last updated:",
    "advertise with us",
)

#: Typographic punctuation NFKC leaves alone. Folding it to ASCII keeps one
#: spelling of a quote or dash across the corpus, so later string matching
#: (dedup hashes, alias lookups, prompts) does not have to special-case it.
_PUNCTUATION: Final[dict[int, str]] = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
    }
)

#: Zero-width and bidi control characters; NFKC keeps them, but they corrupt
#: word counts and later string matching.
_INVISIBLE_CHARS: Final[re.Pattern[str]] = re.compile(r"[​-‏  ﻿]")
_SPACES: Final[re.Pattern[str]] = re.compile(r"[ \t ]+")
_BLANK_RUNS: Final[re.Pattern[str]] = re.compile(r"\n{3,}")

#: A title that mentions any of these is on-topic on its face.
TITLE_KEYWORDS: Final[re.Pattern[str]] = re.compile(
    r"\b(interview\w*|experience\w*|experiance\w*|placement\w*|internship\w*|hiring)\b",
    re.IGNORECASE,
)

#: Body vocabulary that only an account of a real hiring process tends to use.
BODY_SIGNALS: Final[re.Pattern[str]] = re.compile(
    r"\b(round\w*|interview\w*|hr|technical|selected|rejected|offer\w*|"
    r"online assessment|shortlisted)\b",
    re.IGNORECASE,
)
#: "OA" is case-sensitive on purpose: lower-case "oa" is never the abbreviation.
_OA_SIGNAL: Final[re.Pattern[str]] = re.compile(r"\bOA\b")

#: Question banks and preparation sheets: never personal experiences.
QUESTION_BANK_TITLE: Final[re.Pattern[str]] = re.compile(
    r"(\binterview questions\b"
    r"|^\s*(top|to)?\s*\d+\s+(most\s+)?(asked\s+|commonly\s+asked\s+)?[^|]*\bquestions?\b"
    r"|\b(sde|dsa|cheat|preparation)\s+sheet\b"
    r"|\bsheet\s+for\b)",
    re.IGNORECASE,
)

#: Competitive and government exam stories: real experiences, wrong domain.
EXAM_TITLE: Final[re.Pattern[str]] = re.compile(
    r"\b(gate|jee|upsc|ssc|ibps|neet|nda)\b",
    re.IGNORECASE,
)

#: Human-readable order for the printed summary.
DROP_REASONS: Final[tuple[str, ...]] = (
    "question_bank",
    "exam_story",
    "empty_text",
    "too_short",
    "not_interview",
)


def normalise_text(text: str) -> str:
    """Return `text` with consistent unicode, spacing and line breaks.

    NFKC folds the compatibility variants GeeksforGeeks pages are full of
    (full-width punctuation, non-breaking spaces, ligatures); curly quotes and
    dashes are mapped separately, since NFKC keeps those as they are.
    """
    normalised = unicodedata.normalize("NFKC", text)
    normalised = normalised.translate(_PUNCTUATION)
    normalised = _INVISIBLE_CHARS.sub("", normalised)
    normalised = normalised.replace("\r\n", "\n").replace("\r", "\n")
    normalised = _SPACES.sub(" ", normalised)
    # Strip per-line, then collapse runs of blank lines: paragraph breaks are
    # meaningful to the extraction prompt, longer gaps are not.
    normalised = "\n".join(line.strip() for line in normalised.split("\n"))
    normalised = _BLANK_RUNS.sub("\n\n", normalised)
    return normalised.strip()


def strip_boilerplate(text: str) -> str:
    """Drop whole lines that are site furniture rather than post content."""
    kept: list[str] = []
    for line in text.split("\n"):
        lowered = line.strip().lower().rstrip(":")
        if lowered in BOILERPLATE_LINES:
            continue
        if lowered.startswith(BOILERPLATE_PREFIXES):
            continue
        kept.append(line)
    return _BLANK_RUNS.sub("\n\n", "\n".join(kept)).strip()


def clean_text(text: str) -> str:
    """Full text cleanup: normalise, then remove boilerplate lines."""
    return strip_boilerplate(normalise_text(text))


def count_words(text: str) -> int:
    """Whitespace word count; good enough to spot stubs, cheap on 5k posts."""
    return len(text.split())


def has_interview_signals(text: str) -> bool:
    """True if the body reads like an account of a hiring process."""
    return bool(BODY_SIGNALS.search(text) or _OA_SIGNAL.search(text))


def drop_reason(title: str, text: str, min_words: int = MIN_WORDS) -> str | None:
    """Return why this post should be dropped, or None to keep it.

    Order matters: the two hard filters come first because their targets are
    long and full of interview words, so no later check would catch them.
    """
    if QUESTION_BANK_TITLE.search(title):
        return "question_bank"
    if EXAM_TITLE.search(title):
        return "exam_story"
    if not text:
        return "empty_text"
    if count_words(text) < min_words:
        return "too_short"
    # Keep the post if either signal holds; only drop when both fail.
    if not TITLE_KEYWORDS.search(title) and not has_interview_signals(text):
        return "not_interview"
    return None


def clean_post(post: dict[str, Any], min_words: int = MIN_WORDS) -> tuple[dict[str, Any], str | None]:
    """Clean one raw post and decide its fate.

    Returns the cleaned record (all original fields kept, `text` replaced and
    `word_count` added) together with the drop reason, or None to keep it.
    """
    title = normalise_text(str(post.get("title") or ""))
    text = clean_text(str(post.get("text") or ""))
    cleaned = {**post, "title": title, "text": text, "word_count": count_words(text)}
    return cleaned, drop_reason(title, text, min_words)


def clean_posts(
    posts: Iterator[dict[str, Any]],
    dropped: list[dict[str, Any]],
    counts: Counter[str],
    min_words: int = MIN_WORDS,
) -> Iterator[dict[str, Any]]:
    """Yield kept posts, recording drops in `dropped` and tallies in `counts`."""
    for post in posts:
        counts["read"] += 1
        cleaned, reason = clean_post(post, min_words)
        if reason is None:
            counts["kept"] += 1
            yield cleaned
            continue
        counts[reason] += 1
        log.info("dropped %s (%s): %s", cleaned.get("post_id"), reason, cleaned.get("title"))
        dropped.append(
            {
                "post_id": cleaned.get("post_id"),
                "url": cleaned.get("url"),
                "title": cleaned.get("title"),
                "word_count": cleaned["word_count"],
                "reason": reason,
            }
        )


def run(
    in_path: Path,
    out_path: Path,
    dropped_path: Path,
    min_words: int = MIN_WORDS,
) -> Counter[str]:
    """Clean `in_path` into `out_path`, logging rejects to `dropped_path`."""
    counts: Counter[str] = Counter()
    dropped: list[dict[str, Any]] = []
    write_jsonl(out_path, clean_posts(read_jsonl(in_path), dropped, counts, min_words))
    write_jsonl(dropped_path, dropped)
    return counts


def format_summary(counts: Counter[str], out_path: Path, dropped_path: Path) -> str:
    """Build the CLI summary: read, kept, and dropped broken down by reason."""
    total_dropped = sum(counts[reason] for reason in DROP_REASONS)
    lines = [
        f"read:    {counts['read']}",
        f"kept:    {counts['kept']}  -> {out_path}",
        f"dropped: {total_dropped}  -> {dropped_path}",
    ]
    lines.extend(f"  {reason:<14} {counts[reason]}" for reason in DROP_REASONS)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Clean raw scraped posts and drop non-interview content.",
    )
    parser.add_argument("--in", dest="in_path", type=Path, required=True, help="raw JSONL input")
    parser.add_argument("--out", dest="out_path", type=Path, required=True, help="clean JSONL output")
    parser.add_argument(
        "--dropped",
        dest="dropped_path",
        type=Path,
        default=None,
        help="where to log dropped posts (default: dropped.jsonl beside --out)",
    )
    parser.add_argument(
        "--min-words",
        type=int,
        default=MIN_WORDS,
        help=f"drop posts with fewer words than this (default: {MIN_WORDS})",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="log every dropped post")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(message)s",
    )

    dropped_path = args.dropped_path or args.out_path.parent / "dropped.jsonl"
    counts = run(args.in_path, args.out_path, dropped_path, args.min_words)
    print(format_summary(counts, args.out_path, dropped_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
