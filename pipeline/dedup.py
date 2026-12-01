"""Remove posts that tell the same story twice.

GeeksforGeeks carries the same experience more than once: a post re-published
under a new URL, a student who submits the same write-up twice, a lightly
edited repost. Left alone these inflate every count the site shows ("47 Amazon
experiences" when 40 are distinct), so they are dropped here, between `clean`
and the LLM extraction step, where removing one post also saves one LLM call.

Two kinds are removed:

* **Exact**: identical once the body is folded to bare words (case, punctuation
  and spacing removed). A SHA-256 of that folded text is the key, so the check
  costs one pass and no comparisons.
* **Near**: TF-IDF cosine similarity above `--threshold` (0.9 by default).
  A reposted story keeps most of its vocabulary, so this catches edits that an
  exact hash cannot.

Only the body is compared, never the title: ~187 titles in the corpus repeat
("Amazon Interview Experience") across posts that are genuinely different
stories, so a title would create false matches, not find real ones.

Posts are not grouped by company. The company field does not exist until the
extraction step, so every post is compared against every other; the similarity
matrix is therefore computed in row chunks (`--chunk-size`) instead of as one
n x n dense array, which would be ~190 MB at 4,900 posts and grows quadratically.

In each duplicate pair the longer post is kept, on the assumption that the
longer text is the fuller account of the same interview; ties keep the post
that appeared first, so re-running produces the same output (idempotent).
Every removal is logged to `duplicates.jsonl` beside the output so the pairs
can be audited rather than trusted.

A few pairs are the same body posted under two different companies (someone
copied a write-up and swapped the name), and removing one of those drops the
only post a company has. They cannot be told apart from a spelling variant of
one company until extraction fills in the company field, so they are removed
like any other duplicate but carry `title_mismatch: true` in the log: the
extraction step can then re-examine exactly those rows instead of recomputing
every similarity.

Usage:
    python -m pipeline.dedup --in data/clean/posts.jsonl --out data/clean/posts_dedup.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import re
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from pipeline.clean import normalise_text
from pipeline.io import read_jsonl, write_jsonl

log = logging.getLogger(__name__)

#: Cosine similarity above which two posts are treated as the same story.
DEFAULT_THRESHOLD: Final[float] = 0.9

#: Rows of the similarity matrix held in memory at once. 500 x 5,000 floats is
#: ~20 MB, small enough for a laptop and large enough that the sparse matrix
#: product is still done in few calls.
DEFAULT_CHUNK_SIZE: Final[int] = 500

#: Everything that is not a letter or digit, for the exact-duplicate key.
_NON_WORD: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9]+")

#: Where the company name in a GfG title ends: "Infosys Interview Experience
#: for SE" names its company before the first of these words.
_TITLE_GENERIC: Final[re.Pattern[str]] = re.compile(
    r"\b(interview\w*|experience\w*|experiance\w*|placement\w*|internship\w*|"
    r"hiring|admission\w*|recruitment)\b",
    re.IGNORECASE,
)

#: Words that sit in front of a company name without being part of it.
_TITLE_FILLER: Final[frozenset[str]] = frozenset({"a", "an", "at", "for", "in", "my", "of", "the", "with"})


def fingerprint(text: str) -> str:
    """Return the exact-duplicate key for a post body.

    Case, punctuation and spacing are discarded before hashing, so the same
    story re-published with different quote characters or line breaks collapses
    onto one key. Hashing rather than keeping the folded text means the lookup
    table stays small over thousands of long posts.
    """
    folded = _NON_WORD.sub(" ", normalise_text(text).lower()).strip()
    return hashlib.sha256(folded.encode("utf-8")).hexdigest()


def title_subject(title: str) -> set[str]:
    """Tokens of the title before its first generic word: roughly the company.

    Punctuation is dropped inside each token so "C-DoT" and "CDoT" come out the
    same. This is a weak signal and is never used to decide what to remove,
    only to flag a pair for review.
    """
    # A title with no generic word at all ("TCS NQT 2024 Aptitude Overview")
    # is used whole; one that *starts* with a generic word truly names nothing.
    match = _TITLE_GENERIC.search(title)
    head = title[: match.start()] if match else title
    tokens = {_NON_WORD.sub("", word.lower()) for word in head.split()}
    return {token for token in tokens if token and token not in _TITLE_FILLER}


def titles_disagree(first: str, second: str) -> bool:
    """True if two titles name no subject in common (possibly two companies)."""
    left, right = title_subject(first), title_subject(second)
    # Empty on either side means the title said nothing identifying, which is
    # not evidence of disagreement.
    return bool(left and right and not (left & right))


def post_text(post: dict[str, Any]) -> str:
    """Body text of a post, never the title (titles repeat across stories)."""
    return str(post.get("text") or "")


def _is_longer(candidate: dict[str, Any], current: dict[str, Any]) -> bool:
    """True if `candidate` is the fuller of two posts telling the same story."""
    return len(post_text(candidate)) > len(post_text(current))


def _pair_record(
    kind: str, kept: dict[str, Any], removed: dict[str, Any], score: float
) -> dict[str, Any]:
    """One audit row for `duplicates.jsonl`."""
    return {
        "kind": kind,
        "score": round(score, 4),
        "kept_id": kept.get("post_id"),
        "removed_id": removed.get("post_id"),
        "kept_url": kept.get("url"),
        "removed_url": removed.get("url"),
        # Review flag only: the two posts may belong to different companies.
        "title_mismatch": titles_disagree(
            str(kept.get("title") or ""), str(removed.get("title") or "")
        ),
    }


def drop_exact_duplicates(
    posts: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split `posts` into unique posts and the exact duplicates removed.

    The first post with a given fingerprint wins its slot and keeps its
    position; a later post with the same fingerprint replaces it only if its
    text is longer, which keeps the result independent of how many copies the
    corpus happens to hold.
    """
    kept: list[dict[str, Any]] = []
    slot_of: dict[str, int] = {}
    removed: list[dict[str, Any]] = []

    for post in posts:
        key = fingerprint(post_text(post))
        slot = slot_of.get(key)
        if slot is None:
            slot_of[key] = len(kept)
            kept.append(post)
            continue
        incumbent = kept[slot]
        if _is_longer(post, incumbent):
            kept[slot] = post
            removed.append(_pair_record("exact", post, incumbent, 1.0))
        else:
            removed.append(_pair_record("exact", incumbent, post, 1.0))
        log.info("exact duplicate: %s", removed[-1])

    return kept, removed


def build_matrix(texts: Sequence[str]) -> csr_matrix:
    """Vectorise post bodies as L2-normalised TF-IDF rows.

    Word unigrams, no bigrams: adding bigrams was tried on the 4,897-post
    corpus and pushed real reposts (the same story with a few phrases reworded)
    down to 0.72-0.89, below the threshold, because a reworded sentence breaks
    every bigram that crosses it. Unigrams keep those pairs above 0.9 while
    unrelated posts stay near 0.1.

    English stop words are dropped and term frequency is damped: every post in
    this corpus describes an interview, so the score has to turn on the
    specifics of the story rather than on shared filler or on one word repeated
    often. Rows are L2-normalised (the vectoriser's default), so a dot product
    between two rows *is* their cosine similarity.
    """
    vectoriser = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 1),
        sublinear_tf=True,  # a word repeated 20 times is not 20x the evidence
        min_df=1,
    )
    return vectoriser.fit_transform(texts)


def iter_similar_pairs(
    matrix: csr_matrix,
    threshold: float = DEFAULT_THRESHOLD,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> Iterator[tuple[int, int, float]]:
    """Yield `(i, j, score)` for every pair above `threshold`, with i < j.

    Only one triangle of the matrix is scanned: similarity is symmetric, and
    masking the lower triangle per chunk also removes the self-matches that sit
    on the diagonal at score 1.0.
    """
    total = matrix.shape[0]
    for start in range(0, total, chunk_size):
        stop = min(start + chunk_size, total)
        # Dense block of shape (chunk, total); rows are normalised, so this is
        # the cosine similarity of each row in the chunk against every post.
        block = linear_kernel(matrix[start:stop], matrix)
        for offset, i in enumerate(range(start, stop)):
            row = block[offset]
            row[: i + 1] = 0.0
            for j in np.flatnonzero(row > threshold):
                yield i, int(j), float(row[j])


def drop_near_duplicates(
    posts: Sequence[dict[str, Any]],
    threshold: float = DEFAULT_THRESHOLD,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split `posts` into survivors and the near duplicates removed.

    Pairs are resolved greedily in index order: the shorter post of a live pair
    is dropped, and a pair whose posts are already resolved is skipped. A post
    removed as a duplicate therefore cannot drag a third post out with it, so
    one long story and one short repost never remove a second distinct story
    that happens to resemble the repost.
    """
    if len(posts) < 2:
        return list(posts), []

    matrix = build_matrix([post_text(post) for post in posts])
    removed_rows: list[dict[str, Any]] = []
    dropped: set[int] = set()

    for i, j, score in iter_similar_pairs(matrix, threshold, chunk_size):
        if i in dropped or j in dropped:
            continue
        # Ties keep `i`, the post that came first in the input: deterministic.
        keep, drop = (j, i) if _is_longer(posts[j], posts[i]) else (i, j)
        dropped.add(drop)
        removed_rows.append(_pair_record("near", posts[keep], posts[drop], score))
        log.info("near duplicate: %s", removed_rows[-1])

    kept = [post for index, post in enumerate(posts) if index not in dropped]
    return kept, removed_rows


def dedup_posts(
    posts: Sequence[dict[str, Any]],
    threshold: float = DEFAULT_THRESHOLD,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Counter[str]]:
    """Remove exact then near duplicates; return kept posts, pairs and counts.

    Exact duplicates go first so the TF-IDF matrix is built over distinct texts
    only: identical copies would otherwise cost comparisons to rediscover.
    """
    counts: Counter[str] = Counter({"read": len(posts)})

    unique, exact_pairs = drop_exact_duplicates(posts)
    counts["exact"] = len(exact_pairs)

    kept, near_pairs = drop_near_duplicates(unique, threshold, chunk_size)
    counts["near"] = len(near_pairs)
    counts["kept"] = len(kept)

    pairs = exact_pairs + near_pairs
    counts["title_mismatch"] = sum(1 for pair in pairs if pair["title_mismatch"])

    return kept, pairs, counts


def run(
    in_path: Path,
    out_path: Path,
    duplicates_path: Path,
    threshold: float = DEFAULT_THRESHOLD,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> Counter[str]:
    """Deduplicate `in_path` into `out_path`, logging pairs to `duplicates_path`.

    Unlike the other steps this one reads the whole file into memory: TF-IDF
    needs the full corpus to compute document frequencies, and every post has
    to be comparable against every other, so streaming buys nothing here.
    """
    posts = list(read_jsonl(in_path))
    kept, pairs, counts = dedup_posts(posts, threshold, chunk_size)
    write_jsonl(out_path, kept)
    write_jsonl(duplicates_path, pairs)
    return counts


def format_summary(counts: Counter[str], out_path: Path, duplicates_path: Path) -> str:
    """Build the CLI summary: read, kept, and removals split by kind."""
    removed = counts["exact"] + counts["near"]
    return "\n".join(
        [
            f"read:    {counts['read']}",
            f"kept:    {counts['kept']}  -> {out_path}",
            f"removed: {removed}  -> {duplicates_path}",
            f"  exact          {counts['exact']}",
            f"  near           {counts['near']}",
            f"of those, {counts['title_mismatch']} pairs have titles naming different subjects"
            " (title_mismatch: review before extraction)",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Remove exact and near-duplicate interview posts.",
    )
    parser.add_argument("--in", dest="in_path", type=Path, required=True, help="clean JSONL input")
    parser.add_argument("--out", dest="out_path", type=Path, required=True, help="deduplicated JSONL output")
    parser.add_argument(
        "--duplicates",
        dest="duplicates_path",
        type=Path,
        default=None,
        help="where to log removed pairs (default: duplicates.jsonl beside --out)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"cosine similarity above which posts are duplicates (default: {DEFAULT_THRESHOLD})",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"rows of the similarity matrix per batch (default: {DEFAULT_CHUNK_SIZE})",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="log every removed pair")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(message)s",
    )

    duplicates_path = args.duplicates_path or args.out_path.parent / "duplicates.jsonl"
    counts = run(args.in_path, args.out_path, duplicates_path, args.threshold, args.chunk_size)
    print(format_summary(counts, args.out_path, duplicates_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
