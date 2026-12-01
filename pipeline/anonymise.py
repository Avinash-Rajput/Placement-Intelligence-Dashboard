"""Strip personal details from deduplicated posts before anything downstream.

This step sits between `dedup` and the LLM extraction step, which is the last
point where the full post text is still only on this machine: after it, text
goes to an LLM provider and into the database. An interviewer's name, a
recruiter's email or a "ping me on 98765..." sign-off has no bearing on what
a company asks, so it is removed here once rather than guarded for in every
later consumer (CLAUDE.md rule 6).

Both the `title` and the `text` are masked. Titles are mostly generic
("Infosys Interview Experience") but not always - some carry the author's
name - and a masked body under an unmasked title would leak exactly what the
body removed.

Nothing else is touched. In particular `url` keeps its link: it points at the
public GeeksforGeeks page the post came from, which the site must be able to
cite (CLAUDE.md rule 7), and it is not personal data.

All the judgement lives in `core.pii.mask_text`; this module is only the
file-handling shell around it, so the resume features can reuse the masking
without touching the pipeline.

Re-running is safe: the tags `mask_text` writes contain no address, digit or
unrecognised name, so a second pass over its own output changes nothing.

Usage:
    python -m pipeline.anonymise --in data/clean/posts_dedup.jsonl --out data/clean/posts_anon.jsonl
"""

from __future__ import annotations

import argparse
import logging
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, Final

from core.pii import EMAIL_TAG, NAME_TAG, PHONE_TAG, URL_TAG, mask_text
from pipeline.io import read_jsonl, write_jsonl

log = logging.getLogger(__name__)

#: Fields masked in every post. Both are free text written by the author;
#: every other field is machine-generated (ids, source, url, date).
MASKED_FIELDS: Final[tuple[str, ...]] = ("title", "text")

#: Tags counted for the CLI summary, so a run reports what it removed rather
#: than only how many posts it wrote.
_TAGS: Final[tuple[str, ...]] = (NAME_TAG, EMAIL_TAG, PHONE_TAG, URL_TAG)


def anonymise_post(post: dict[str, Any]) -> tuple[dict[str, Any], Counter[str]]:
    """Return a masked copy of `post` and a count of what was replaced.

    The input dict is never mutated: `profiles` and the extraction step read
    the same records, and a step that edits its input in place makes a
    partially-processed batch impossible to reason about.

    Counts are of tags *added*, measured as the difference across each field,
    so re-running over already-masked text reports zero instead of
    re-reporting last run's work.
    """
    masked = dict(post)
    counts: Counter[str] = Counter()

    for field in MASKED_FIELDS:
        original = post.get(field)
        if not isinstance(original, str) or not original:
            continue
        cleaned = mask_text(original)
        masked[field] = cleaned
        for tag in _TAGS:
            added = cleaned.count(tag) - original.count(tag)
            if added > 0:
                counts[tag] += added

    return masked, counts


def anonymise_posts(
    posts: Iterable[dict[str, Any]], counts: Counter[str]
) -> Iterator[dict[str, Any]]:
    """Yield masked posts, accumulating tag and post counts into `counts`.

    A generator so the corpus is never held in memory at once: the spaCy
    model is the memory cost of this step, and the posts should not add to it.
    """
    for post in posts:
        counts["read"] += 1
        masked, added = anonymise_post(post)
        counts.update(added)
        for tag in _TAGS:
            if added[tag]:
                # Per-post counts answer "how many posts named someone?",
                # which is the number worth auditing; the raw tag count is
                # dominated by a handful of link-heavy posts.
                counts[f"posts_{tag}"] += 1
        if added[NAME_TAG]:
            log.info("masked %d name(s) in %s", added[NAME_TAG], post.get("post_id"))
        yield masked


def run(in_path: Path, out_path: Path) -> Counter[str]:
    """Mask `in_path` into `out_path` and return the counts of what changed."""
    counts: Counter[str] = Counter()
    written = write_jsonl(out_path, anonymise_posts(read_jsonl(in_path), counts))
    counts["written"] = written
    return counts


def format_summary(counts: Counter[str], out_path: Path) -> str:
    """Build the CLI summary: posts handled, then posts and hits per tag."""
    lines = [
        f"read:    {counts['read']}",
        f"written: {counts['written']}  -> {out_path}",
        "masked (posts / occurrences):",
    ]
    lines += [
        f"  {tag:<8} {counts[f'posts_{tag}']:>6} / {counts[tag]}"
        for tag in _TAGS
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Replace names, emails, phone numbers and links in posts with tags.",
    )
    parser.add_argument("--in", dest="in_path", type=Path, required=True, help="deduplicated JSONL input")
    parser.add_argument("--out", dest="out_path", type=Path, required=True, help="anonymised JSONL output")
    parser.add_argument("-v", "--verbose", action="store_true", help="log every post that named someone")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(message)s",
    )

    counts = run(args.in_path, args.out_path)
    print(format_summary(counts, args.out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
