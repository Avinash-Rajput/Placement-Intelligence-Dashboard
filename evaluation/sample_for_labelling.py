"""Draw the 50 posts that become the hand-labelled answer key, and check it.

Every accuracy number this project reports about extraction is measured
against one small file of labels written by hand, `real_gold_50.jsonl`. That
makes *which* 50 posts go into it a methodological choice rather than a
convenience, so the choice is made here, in code, from a fixed seed - never by
scrolling the corpus and picking interesting posts. Three properties matter.

**Reproducible.** Same corpus, same seed, same 50 `post_id`s, in the same
order. A reader who doubts the evaluation can re-run this and get the exact
file that was labelled, which is also what `--check` verifies: that the
committed answer key covers precisely the sample this script draws, so nobody
can quietly drop the three posts that the extractor happened to fail.

**Spread across companies.** A uniform draw would hand ~5 of the 50 slots to
TCS and Accenture alone, because the corpus is shaped that way, and the score
would then mostly describe how well the extractor reads TCS posts. Slots are
therefore allocated in proportion to the *square root* of each company's post
count (`allocate`), the standard compromise between one-slot-per-company
(which would ignore that TCS posts really are common) and strict
proportionality (which would ignore the long tail). The largest company gets a
few slots, the long tail keeps several, and ~30 companies appear once.

**Blind to the extractor.** Nothing here reads `data/extracted/`. The answer
key has to be written from the posts alone; a key written while looking at the
model's JSON measures agreement with the model, not accuracy.

The stratum for a post is read off its title with `core.aliases`, because the
company field does not exist until extraction has run - that is the very thing
being evaluated. Titles name the company in the overwhelming majority of GFG
posts ("Amazon Interview Experience for SDE"), and a title whose company is
absent from `config/companies.yaml` falls into one `other` stratum rather than
being guessed at. `other` is a bucket of long-tail employers, not a failure.

The template this writes carries no post body: the committed file holds
`post_id`, `url` and `title` only, and the labeller reads the text from
`data/clean/posts_anon.jsonl`, so the repository never grows a second copy of
scraped posts (CLAUDE.md rule 7). `--texts` writes the bodies to a path of
your choosing for labelling; keep that path out of git.

Usage:
    # 1. draw the sample and write the empty template
    python -m evaluation.sample_for_labelling \
        --in data/clean/posts_anon.jsonl \
        --out evaluation/labelled/label_template.jsonl

    # 2. optional: dump the 50 post bodies to read while labelling
    #    (gitignored folder - the bodies must not be committed)
    python -m evaluation.sample_for_labelling \
        --in data/clean/posts_anon.jsonl \
        --out evaluation/labelled/label_template.jsonl \
        --texts data/clean/label_worksheet.jsonl

    # 3. after labelling by hand, verify the answer key
    python -m evaluation.sample_for_labelling \
        --in data/clean/posts_anon.jsonl \
        --check evaluation/labelled/real_gold_50.jsonl

See docs/labelling-guide.md for what each field means and how to fill it in.
"""

from __future__ import annotations

import argparse
import logging
import math
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from core.aliases import known_companies, normalise_company
from core.schema import ExtractionResult, Post, Round
from pipeline.io import read_jsonl, write_jsonl

log = logging.getLogger(__name__)

#: How many posts the answer key holds. Fixed by issue #14, and by the fact
#: that a person has to read every one of them.
DEFAULT_SIZE: Final[int] = 50

#: The seed is the issue number. Any constant would do; what matters is that it
#: is written down here rather than passed on a command line someone has to
#: remember, so the default invocation is the reproducible one.
DEFAULT_SEED: Final[int] = 14

#: Stratum for a post whose title names no company that `config/companies.yaml`
#: knows. One shared bucket, because the alternative - a stratum per long-tail
#: employer - would give ~1,500 strata of one post each and turn the allocation
#: below into an almost uniform draw over companies nobody has heard of.
OTHER_STRATUM: Final[str] = "other"

#: Keys the template carries beside the label itself. Provenance, so a labeller
#: can find the post, plus `notes` for recording why a hard call went the way
#: it did. Deliberately no `text`: see the module docstring.
PROVENANCE_KEYS: Final[tuple[str, ...]] = (
    "post_id",
    "url",
    "title",
    "published_at",
    "company_stratum",
)


# --------------------------------------------------------------------------
# Strata
# --------------------------------------------------------------------------


def company_stratum(title: str) -> str:
    """Which company stratum a post belongs to, read from its title.

    `normalise_company` answers with a canonical name when the config knows
    exactly one company in the text, and with the text unchanged when it knows
    none or more than one (see `core/aliases.py`). Both of those non-answers
    mean the same thing here - we cannot say which company this is without
    guessing - so both land in `other`.
    """
    canonical = normalise_company(title)
    return canonical if canonical in known_companies() else OTHER_STRATUM


def group_posts(records: Iterable[Mapping[str, Any]]) -> dict[str, list[Post]]:
    """Validate each corpus record and bucket it by company stratum.

    Validation happens here rather than at selection time so that a corrupt
    line is a loud failure of the whole draw. A sample is not reproducible if
    it silently depends on which lines happened to parse.
    """
    by_stratum: dict[str, list[Post]] = {}
    for record in records:
        post = Post.model_validate(record)
        by_stratum.setdefault(company_stratum(post.title), []).append(post)
    return by_stratum


def _stratum_order(sizes: Mapping[str, int]) -> list[str]:
    """Strata in a fixed order: most posts first, name as tie-break.

    Every loop that consumes random numbers or resolves a tie walks this
    order, which is what keeps the draw independent of dict insertion order
    and therefore of the order of lines in the input file.
    """
    return sorted(sizes, key=lambda name: (-sizes[name], name))


# --------------------------------------------------------------------------
# Allocation
# --------------------------------------------------------------------------


def allocate(sizes: Mapping[str, int], total: int) -> dict[str, int]:
    """Split `total` slots between strata in proportion to sqrt of their size.

    Square-root allocation is a deliberate middle: with weights proportional
    to size, the two largest companies would take a tenth of a 50-post key and
    the tail would vanish; with equal weights, a company with three posts would
    carry as much of the score as one with 250. The square root compresses the
    difference without erasing it.

    Rounding is largest-remainder with a capacity limit: each stratum first
    gets the whole part of its ideal share (never more posts than it has), and
    the leftover slots go one at a time to whichever stratum is furthest below
    its ideal share and still has posts to give. Ties break on `_stratum_order`,
    so the result depends on nothing but `sizes` and `total`.

    Raises ValueError if `total` exceeds the posts available, because a short
    answer key should be a visible failure rather than a quiet one.
    """
    if total < 0:
        raise ValueError(f"total must not be negative, got {total}")
    capacity = sum(sizes.values())
    if total > capacity:
        raise ValueError(f"cannot draw {total} posts from {capacity}")

    order = _stratum_order(sizes)
    allocation = dict.fromkeys(order, 0)
    if total == 0:
        return allocation

    weights = {name: math.sqrt(size) for name, size in sizes.items() if size > 0}
    weight_sum = sum(weights.values())
    ideal = {name: total * weight / weight_sum for name, weight in weights.items()}

    for name, share in ideal.items():
        allocation[name] = min(int(share), sizes[name])

    # Hand out what rounding left over. One slot per pass, to the stratum with
    # the largest shortfall, so a single leftover slot cannot be given twice.
    for _ in range(total - sum(allocation.values())):
        candidates = [name for name in order if allocation[name] < sizes[name]]
        # `candidates` is non-empty: capacity >= total was checked above.
        best = max(candidates, key=lambda name: ideal[name] - allocation[name])
        allocation[best] += 1

    return allocation


# --------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------


def choose(
    by_stratum: Mapping[str, Sequence[Post]],
    total: int = DEFAULT_SIZE,
    seed: int = DEFAULT_SEED,
) -> list[tuple[str, Post]]:
    """Pick `total` posts across strata, reproducibly.

    Posts within a stratum are sorted by `post_id` before sampling, not left
    in file order: `post_id` is stable, whereas the order of lines in
    `posts_anon.jsonl` is a product of the scrape and of two pipeline steps,
    and a re-run that reorders the corpus must not silently change the answer
    key.

    The result is grouped by stratum rather than shuffled, because a person
    labels 50 posts more consistently when all the posts of one company are
    next to each other.
    """
    sizes = {name: len(posts) for name, posts in by_stratum.items()}
    allocation = allocate(sizes, total)
    rng = random.Random(seed)

    chosen: list[tuple[str, Post]] = []
    for name in _stratum_order(sizes):
        wanted = allocation[name]
        if not wanted:
            continue
        candidates = sorted(by_stratum[name], key=lambda post: post.post_id)
        picked = rng.sample(candidates, wanted)
        for post in sorted(picked, key=lambda post: post.post_id):
            chosen.append((name, post))
    return chosen


# --------------------------------------------------------------------------
# Template rows
# --------------------------------------------------------------------------


def empty_label() -> dict[str, Any]:
    """An unfilled `ExtractionResult`: every field present, nothing decided.

    Built from `ExtractionResult.model_fields` rather than typed out, so a
    field added to the schema appears in the next template instead of being
    forgotten by a labeller who is working from last month's file.

    Every scalar is `null` on purpose, including the two fields the schema
    requires (`is_interview_experience`, `confidence`). A template therefore
    does *not* validate, which is what lets `--check` tell "nobody has labelled
    this post yet" apart from "this label is wrong" - a distinction that would
    be lost if the template shipped plausible defaults such as `false` and
    `0.0`.
    """
    label: dict[str, Any] = {}
    for name, info in ExtractionResult.model_fields.items():
        label[name] = [] if info.default_factory is list else None
    return label


def empty_round() -> dict[str, Any]:
    """An unfilled `Round`, for the guide and for anyone adding a round by hand."""
    return {
        name: [] if info.default_factory is list else None
        for name, info in Round.model_fields.items()
    }


def template_row(post: Post, stratum: str) -> dict[str, Any]:
    """One line of the template: where the post is, plus an empty label.

    `model_dump(mode="json")` so `published_at` round-trips as "2023-10-09"
    rather than as a `date` object JSON cannot hold.
    """
    dumped = post.model_dump(mode="json")
    row: dict[str, Any] = {
        "post_id": dumped["post_id"],
        "url": dumped["url"],
        "title": dumped["title"],
        "published_at": dumped["published_at"],
        "company_stratum": stratum,
        "notes": None,
        "label": empty_label(),
    }
    return row


def build_template(
    in_path: str | Path,
    total: int = DEFAULT_SIZE,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Draw the sample from a corpus file and return the template rows."""
    by_stratum = group_posts(read_jsonl(in_path))
    return [template_row(post, stratum) for stratum, post in choose(by_stratum, total, seed)]


def worksheet_rows(
    in_path: str | Path,
    total: int = DEFAULT_SIZE,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """The same sample, with the post body, for reading while labelling.

    Separate from `build_template` and written only where `--texts` points,
    because these rows contain scraped post text and so must never end up in
    the repository.
    """
    by_stratum = group_posts(read_jsonl(in_path))
    rows: list[dict[str, Any]] = []
    for stratum, post in choose(by_stratum, total, seed):
        dumped = post.model_dump(mode="json")
        rows.append(
            {
                "post_id": dumped["post_id"],
                "company_stratum": stratum,
                "title": dumped["title"],
                "published_at": dumped["published_at"],
                "url": dumped["url"],
                "text": dumped["text"],
            }
        )
    return rows


# --------------------------------------------------------------------------
# Checking a finished answer key
# --------------------------------------------------------------------------


def is_unlabelled(label: Any) -> bool:
    """True if this label is still exactly as the template wrote it.

    Compared against a freshly built template rather than tested field by
    field, so the definition of "untouched" cannot drift from what the
    template actually contains.
    """
    return label == empty_label()


@dataclass
class CheckReport:
    """What `--check` found. Empty `problems` means the key is usable."""

    problems: list[str] = field(default_factory=list)
    labelled: int = 0
    unlabelled: list[str] = field(default_factory=list)
    expected: int = 0
    #: Counts taken straight from the file, for the summary line. Nothing here
    #: is an accuracy figure - this script never sees a prediction.
    interview_experiences: int = 0
    rounds: int = 0
    questions: int = 0

    @property
    def ok(self) -> bool:
        return not self.problems and self.labelled == self.expected


def check_gold(
    gold_path: str | Path,
    in_path: str | Path,
    total: int = DEFAULT_SIZE,
    seed: int = DEFAULT_SEED,
) -> CheckReport:
    """Verify a hand-labelled key against the sample it was supposed to label.

    The checks exist because every one of them has a failure mode that would
    otherwise be invisible in a reported score:

    * post_ids match the drawn sample exactly - a key that has lost its hard
      posts, or gained easy ones, flatters the extractor;
    * provenance still matches the corpus - a labeller who edited the wrong
      line produces labels attached to the wrong post;
    * every label validates as `ExtractionResult` - the scorer compares
      fields, and a typo'd enum would read as a disagreement forever;
    * nothing is still at template state - 41 labelled posts reported as 50.
    """
    expected = {post.post_id: post for _, post in choose(group_posts(read_jsonl(in_path)), total, seed)}
    report = CheckReport(expected=len(expected))

    seen: set[str] = set()
    for line_number, row in enumerate(read_jsonl(gold_path), start=1):
        post_id = row.get("post_id")
        if not isinstance(post_id, str) or not post_id:
            report.problems.append(f"line {line_number}: no post_id")
            continue
        if post_id in seen:
            report.problems.append(f"line {line_number}: duplicate post_id {post_id}")
            continue
        seen.add(post_id)

        post = expected.get(post_id)
        if post is None:
            report.problems.append(
                f"line {line_number}: {post_id} is not in the sample for seed {seed}"
            )
            continue
        if row.get("url") != post.url or row.get("title") != post.title:
            report.problems.append(
                f"line {line_number}: url/title of {post_id} does not match the corpus"
            )

        label = row.get("label")
        if is_unlabelled(label):
            report.unlabelled.append(post_id)
            continue
        try:
            result = ExtractionResult.model_validate(label)
        except Exception as error:  # pydantic ValidationError, or a non-dict label
            report.problems.append(f"line {line_number}: {post_id} does not validate: {error}")
            continue

        report.labelled += 1
        if result.is_interview_experience:
            report.interview_experiences += 1
        report.rounds += len(result.rounds)
        report.questions += sum(len(round_.questions) for round_ in result.rounds)

    for post_id in expected.keys() - seen:
        report.problems.append(f"missing from the key: {post_id}")
    return report


def format_check(report: CheckReport, gold_path: Path) -> str:
    """Human-readable `--check` result, for CLI output."""
    lines = [
        f"{gold_path}: {report.labelled}/{report.expected} posts labelled",
        f"  marked as interview experiences: {report.interview_experiences}",
        f"  rounds labelled: {report.rounds}; questions labelled: {report.questions}",
    ]
    if report.unlabelled:
        lines.append(f"  still at template state: {len(report.unlabelled)}")
        lines += [f"    {post_id}" for post_id in report.unlabelled[:10]]
        if len(report.unlabelled) > 10:
            lines.append(f"    ... and {len(report.unlabelled) - 10} more")
    if report.problems:
        lines.append(f"  problems: {len(report.problems)}")
        lines += [f"    {problem}" for problem in report.problems[:20]]
        if len(report.problems) > 20:
            lines.append(f"    ... and {len(report.problems) - 20} more")
    lines.append("OK" if report.ok else "NOT READY: fix the above before scoring against this key")
    return "\n".join(lines)


def format_summary(rows: Sequence[Mapping[str, Any]], out_path: Path) -> str:
    """Human-readable result of writing a template, for CLI output."""
    by_stratum: dict[str, int] = {}
    for row in rows:
        stratum = str(row["company_stratum"])
        by_stratum[stratum] = by_stratum.get(stratum, 0) + 1
    spread = ", ".join(
        f"{name} {count}" for name, count in sorted(by_stratum.items(), key=lambda kv: (-kv[1], kv[0]))
    )
    return "\n".join(
        [
            f"wrote {len(rows)} posts to label to {out_path}",
            f"  across {len(by_stratum)} company strata: {spread}",
            "  next: label by hand following docs/labelling-guide.md,",
            "        save as evaluation/labelled/real_gold_50.jsonl, then re-run with --check",
        ]
    )


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _refuse_to_clobber(out_path: Path) -> None:
    """Stop before overwriting a file that already holds labels.

    `--out` sits in the same folder as the answer key and the obvious typo -
    pointing it at `real_gold_50.jsonl` - would replace hours of hand
    labelling with empty templates, with no way back. A file of untouched
    templates is fair game, since rewriting it changes nothing.
    """
    if not out_path.exists():
        return
    for row in read_jsonl(out_path):
        if not is_unlabelled(row.get("label")):
            raise SystemExit(
                f"refusing to overwrite {out_path}: it already contains labels. "
                "Write the template somewhere else, or move that file aside first."
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Draw the 50 posts for the hand-labelled answer key, or check a finished key.",
    )
    parser.add_argument(
        "--in",
        dest="in_path",
        type=Path,
        required=True,
        help="anonymised corpus JSONL (data/clean/posts_anon.jsonl)",
    )
    parser.add_argument(
        "--out",
        dest="out_path",
        type=Path,
        default=None,
        help="where to write the empty label template",
    )
    parser.add_argument(
        "--check",
        dest="check_path",
        type=Path,
        default=None,
        help="verify a labelled key against the sample instead of writing a template",
    )
    parser.add_argument(
        "--texts",
        dest="texts_path",
        type=Path,
        default=None,
        help="also write the sampled posts WITH their text here, to read while labelling "
        "(contains post bodies: keep it out of git)",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=DEFAULT_SIZE,
        help=f"how many posts to sample (default: {DEFAULT_SIZE})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"random seed; changing it changes which posts are drawn (default: {DEFAULT_SEED})",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="log the allocation per stratum")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(message)s",
    )

    if args.check_path is None and args.out_path is None:
        parser.error("give --out to write a template, or --check to verify a labelled key")

    if args.check_path is not None:
        report = check_gold(args.check_path, args.in_path, args.size, args.seed)
        print(format_check(report, args.check_path))
        return 0 if report.ok else 1

    out_path: Path = args.out_path
    _refuse_to_clobber(out_path)
    rows = build_template(args.in_path, args.size, args.seed)
    write_jsonl(out_path, rows)
    if args.texts_path is not None:
        written = write_jsonl(args.texts_path, worksheet_rows(args.in_path, args.size, args.seed))
        log.info("wrote %d post bodies to %s (do not commit)", written, args.texts_path)
    print(format_summary(rows, out_path))
    if args.texts_path is not None:
        print(f"  post bodies for reading: {args.texts_path} (gitignored - do not commit)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
