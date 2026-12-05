"""Turn one cleaned post into one validated `ExperienceRecord`.

This is the step where the project stops handling text and starts handling
facts, and it is the only step that spends money and can fail for reasons
outside the repo. Both of those shape the design.

**One post, one function.** `extract_one` takes a post and a client and
returns a record or `None`. It never reads a file, never writes one, and
never decides whether to carry on - so the batch runner that comes next
(caching, resuming, the failure log) can be built on top without this
function growing a second job, and so a single awkward post can be replayed
in a REPL.

**`None` means the extraction failed, and nothing else.** A post that turns
out not to be an interview experience is a success: the record comes back
with `is_interview_experience` false, and the caller filters it. Collapsing
the two would make a 40%-junk corpus indistinguishable from a broken API key
in the run summary.

**A failure is data, not an exception.** Thousands of posts go through here
unattended, and a provider that answers with the wrong shape for one of them
must cost that post, not the batch. So the two failures that are about *this
post* - a response that will not validate, and a provider that never
answered - are recorded in `failures` and return `None`. `LLMConfigError`
deliberately is not caught: a missing API key is not a property of a post,
and the run should stop on the first one instead of logging the same failure
five thousand times.

**The retry re-reads the post.** A rejected answer is retried exactly once,
with the validator's complaint added to the prompt (`build_repair_prompt`).
Once, because the two kinds of invalid answer have opposite odds: a model
that misread the schema often gets it right when told how, while a model that
cannot do this post will fail the same way however many times it is asked,
and the attempts are quota a later post needs. Note that the provider clients
already retry *transport* failures with backoff; this retry is for a
different thing, an answer that arrived and was wrong.

What happens after the call is as important as the call. The model's answer
is normalised through `core/aliases.py` so "TCS" and "Tata Consultancy
Services" become one company page, and `year` is filled from the post's
publication date when the post itself gave none - recorded as
`year_source="post_date"` so the frontend can caption an inferred year
differently from a stated one (see `pipeline/prompts.py` for why the model is
not shown that date).

Usage:
    python -m pipeline.extract --in data/clean/posts_anon.jsonl --out data/extracted/records.jsonl
"""

from __future__ import annotations

import argparse
import logging
from collections import Counter
from collections.abc import Iterator, Mapping, MutableSequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from pydantic import ValidationError

from core.aliases import normalise_company, normalise_skill, normalise_topic
from core.llm import LLMClient, LLMResponseError, LLMTransportError
from core.schema import ExperienceRecord, ExtractionResult, Post, YearSource
from pipeline.io import read_jsonl, write_jsonl
from pipeline.prompts import SYSTEM_PROMPT, build_repair_prompt, build_user_prompt

log = logging.getLogger(__name__)

#: One answer plus one repair attempt. See the module docstring on why the
#: second rejection is the last.
MAX_ATTEMPTS: Final[int] = 2

#: Why a post produced no record. Short, stable strings: the batch step writes
#: them to a failure log that is grouped and counted, so they are identifiers
#: rather than sentences. The sentence is `ExtractionFailure.detail`.
REASON_INVALID_POST: Final[str] = "invalid_post"
REASON_INVALID_RESPONSE: Final[str] = "invalid_response"
REASON_PROVIDER_UNAVAILABLE: Final[str] = "provider_unavailable"
REASON_INVALID_RECORD: Final[str] = "invalid_record"


@dataclass(frozen=True)
class ExtractionFailure:
    """One post that produced no record, and why.

    A value rather than an exception because the caller's reaction is to write
    a line and move on, and because the batch step has to be able to count
    failures by reason at the end of a run.

    `detail` is always a message built by `core/llm/base.py` or by pydantic's
    error *paths* - never the model's output or the post's text, so a failure
    log is safe to read, paste into an issue and commit.
    """

    post_id: str
    reason: str
    detail: str
    #: LLM calls spent on this post. 0 when the post never reached the model.
    attempts: int = 0

    def as_row(self) -> dict[str, Any]:
        """Return the failure as a JSONL row for the batch step's failure log."""
        return {
            "post_id": self.post_id,
            "reason": self.reason,
            "detail": self.detail,
            "attempts": self.attempts,
        }


def _record_failure(
    failures: MutableSequence[ExtractionFailure] | None,
    failure: ExtractionFailure,
) -> None:
    """Log a failure and append it to the caller's list, if it keeps one.

    Logged either way, at warning level: a caller that passes no list (a
    REPL session, a test) should still see that the post was dropped rather
    than silently get `None`.
    """
    log.warning(
        "extraction failed for %s (%s): %s",
        failure.post_id,
        failure.reason,
        failure.detail,
    )
    if failures is not None:
        failures.append(failure)


def normalise_names(data: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of an extraction with company, topic and skill names canonicalised.

    Done after the call and not instead of asking: the prompt already lists
    the canonical names, and this catches the mentions the model still spelled
    its own way. `core.aliases` returns unknown text unchanged, so a company
    missing from `config/companies.yaml` keeps the post's wording rather than
    being dropped or bent onto the nearest entry (CLAUDE.md rule 5).

    Round *names* are left alone. They are the post's own labels ("Round 2:
    DSA", "Online Assessment"), not vocabulary, and normalising them would
    turn a label into a topic.

    Nothing is deduplicated here even though normalising can easily produce
    "Dynamic Programming" twice from "DP" and "dp": re-validating the result
    as `ExperienceRecord` runs the schema's own list validator over the
    canonical spellings, which is the one place that rule lives.
    """
    result = dict(data)

    company = result.get("company")
    if isinstance(company, str):
        result["company"] = normalise_company(company)

    skills = result.get("skills_mentioned")
    if isinstance(skills, list):
        result["skills_mentioned"] = [
            normalise_skill(skill) if isinstance(skill, str) else skill for skill in skills
        ]

    rounds = result.get("rounds")
    if isinstance(rounds, list):
        result["rounds"] = [_normalise_round(entry) for entry in rounds]

    return result


def _normalise_round(entry: Any) -> Any:
    """Canonicalise one round's topics, leaving anything unexpected untouched."""
    if not isinstance(entry, dict):
        return entry
    topics = entry.get("topics")
    if not isinstance(topics, list):
        return entry
    round_copy = dict(entry)
    round_copy["topics"] = [
        normalise_topic(topic) if isinstance(topic, str) else topic for topic in topics
    ]
    return round_copy


def resolve_year(data: dict[str, Any], post: Post) -> dict[str, Any]:
    """Return a copy of an extraction with `year` and `year_source` settled.

    Three cases, and the point of the function is that they stay
    distinguishable downstream:

    * the model answered with a year, which by the prompt's rules can only
      have come from the post's own text -> `year_source="stated"`;
    * it answered null and the post has a publication date -> the date's year,
      marked `year_source="post_date"` so the site can caption it as an
      inference. It is a weak one: someone writing up an interview in January
      about a December round dates it a year late, which is exactly why the
      provenance is recorded instead of the two being mixed;
    * it answered null and the post has no date -> both stay null, and the
      record simply has no year.

    An out-of-range year needs no handling here. `core/schema.py` nulls an
    implausible one and clears the provenance with it, so a post dated 1998
    yields a record with no year rather than a validation error.
    """
    result = dict(data)
    if result.get("year") is not None:
        result["year_source"] = YearSource.STATED
    elif post.published_at is not None:
        result["year"] = post.published_at.year
        result["year_source"] = YearSource.POST_DATE
    else:
        result["year_source"] = None
    return result


def _ask(client: LLMClient, post: Post) -> tuple[dict[str, Any], int]:
    """Ask the model about `post`, retrying once if the answer fails validation.

    Returns the validated extraction and how many calls it took. Raises
    `LLMResponseError` if the repair attempt is rejected too, and
    `LLMTransportError` if the provider never answered - the clients have
    already retried the latter with backoff, so there is nothing to add here.
    """
    error: LLMResponseError | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        user = (
            build_user_prompt(post)
            if error is None
            else build_repair_prompt(post, str(error))
        )
        try:
            return client.complete_json(SYSTEM_PROMPT, user, ExtractionResult), attempt
        except LLMResponseError as exc:
            error = exc
            if attempt == MAX_ATTEMPTS:
                raise
            # The message holds field paths and error types only; the post is
            # identified by id so a log line never carries its text.
            log.info("retrying %s after an invalid answer: %s", post.post_id, exc)
    raise AssertionError("unreachable: the loop returns or raises")  # pragma: no cover


def extract_one(
    post: Mapping[str, Any] | Post,
    client: LLMClient,
    *,
    failures: MutableSequence[ExtractionFailure] | None = None,
) -> ExperienceRecord | None:
    """Extract one post into a record, or return `None` if it could not be.

    `post` is a row from `data/clean/*.jsonl` or an already-validated `Post`.
    Pass `failures` to collect the reason a post produced nothing; every
    failure is logged regardless.

    Returns `None` for a post that could not be extracted - never for a post
    that simply is not an interview experience, which comes back as a record
    with `is_interview_experience` false.

    Propagates `LLMConfigError`, because a misconfigured provider is a broken
    run rather than a bad post.
    """
    try:
        valid_post = post if isinstance(post, Post) else Post.model_validate(post)
    except ValidationError as exc:
        # A row the scraper or an earlier step wrote wrong: no id to trust, so
        # report whatever it called itself and name the fields at fault.
        raw_id = post.get("post_id") if isinstance(post, Mapping) else None
        _record_failure(
            failures,
            ExtractionFailure(
                post_id=str(raw_id) if isinstance(raw_id, str) and raw_id else "<unknown>",
                reason=REASON_INVALID_POST,
                detail=_field_problems(exc),
            ),
        )
        return None

    try:
        extraction, attempts = _ask(client, valid_post)
    except LLMResponseError as exc:
        _record_failure(
            failures,
            ExtractionFailure(
                post_id=valid_post.post_id,
                reason=REASON_INVALID_RESPONSE,
                detail=str(exc),
                attempts=MAX_ATTEMPTS,
            ),
        )
        return None
    except LLMTransportError as exc:
        _record_failure(
            failures,
            ExtractionFailure(
                post_id=valid_post.post_id,
                reason=REASON_PROVIDER_UNAVAILABLE,
                detail=str(exc),
                attempts=exc.attempts,
            ),
        )
        return None

    data = resolve_year(normalise_names(extraction), valid_post)
    data["post_id"] = valid_post.post_id
    data["source"] = valid_post.source

    try:
        return ExperienceRecord.model_validate(data)
    except ValidationError as exc:
        # The extraction already validated as `ExtractionResult` inside the
        # client, so reaching here means the provenance this step added is at
        # fault, not the model - a bug in the two functions above rather than
        # a bad post. Still recorded rather than raised, so one such bug
        # cannot end a five-thousand-post run; the failure log is where it
        # will be noticed.
        _record_failure(
            failures,
            ExtractionFailure(
                post_id=valid_post.post_id,
                reason=REASON_INVALID_RECORD,
                detail=_field_problems(exc),
                attempts=attempts,
            ),
        )
        return None


def _field_problems(error: ValidationError) -> str:
    """Summarise a `ValidationError` as field paths and error types.

    Never `str(error)`: pydantic's own message quotes `input_value` for each
    bad field, which here is a piece of a post and, in the resume features
    that reuse this shape, a piece of someone's CV (CLAUDE.md rule 6). The
    failure log has to be safe to commit.
    """
    return "; ".join(
        f"{'.'.join(str(part) for part in item['loc']) or '<root>'}: {item['type']}"
        for item in error.errors()
    )


# --------------------------------------------------------------------------
# CLI
#
# The minimum needed to produce `data/samples/extracted_sample.jsonl` and to
# re-run it. Caching already-extracted post_ids, writing the failure log and
# reporting progress with an ETA belong to the batch-extraction step, which
# builds on `extract_one` rather than on anything here.
# --------------------------------------------------------------------------


def extract_posts(
    rows: Iterator[dict[str, Any]],
    client: LLMClient,
    counts: Counter[str],
    failures: MutableSequence[ExtractionFailure],
) -> Iterator[dict[str, Any]]:
    """Yield a JSON-safe record per extractable post, accumulating counts.

    A generator so `write_jsonl` writes each record as it arrives: a run over
    thousands of posts takes hours at free-tier rates, and a crash in hour
    three should not lose hours one and two.
    """
    for row in rows:
        counts["read"] += 1
        record = extract_one(row, client, failures=failures)
        if record is None:
            counts["failed"] += 1
            continue
        if not record.is_interview_experience:
            counts["not_experience"] += 1
        else:
            counts["extracted"] += 1
        if record.year_source == YearSource.POST_DATE:
            counts["year_from_post_date"] += 1
        yield record.model_dump(mode="json")


def run(
    in_path: Path,
    out_path: Path,
    client: LLMClient,
    *,
    limit: int | None = None,
) -> tuple[Counter[str], list[ExtractionFailure]]:
    """Extract every post in `in_path` into `out_path`, newest run replacing the last."""
    counts: Counter[str] = Counter()
    failures: list[ExtractionFailure] = []
    rows = read_jsonl(in_path)
    if limit is not None:
        rows = (row for _, row in zip(range(limit), rows, strict=False))
    counts["written"] = write_jsonl(out_path, extract_posts(rows, client, counts, failures))
    return counts, failures


def format_summary(
    counts: Counter[str], failures: list[ExtractionFailure], out_path: Path
) -> str:
    """Build the CLI summary: what was read, written, and why anything was dropped."""
    lines = [
        f"read:            {counts['read']}",
        f"interview posts: {counts['extracted']}",
        f"not experiences: {counts['not_experience']}",
        f"year from date:  {counts['year_from_post_date']}",
        f"failed:          {counts['failed']}",
        f"written:         {counts['written']}  -> {out_path}",
    ]
    if failures:
        by_reason = Counter(failure.reason for failure in failures)
        lines.append("failures by reason:")
        lines += [f"  {reason:<22} {count}" for reason, count in sorted(by_reason.items())]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract structured interview records from cleaned posts with an LLM.",
    )
    parser.add_argument("--in", dest="in_path", type=Path, required=True, help="anonymised JSONL input")
    parser.add_argument("--out", dest="out_path", type=Path, required=True, help="JSONL output of records")
    parser.add_argument("--provider", default="gemini", help="LLM provider: gemini or groq")
    parser.add_argument("--model", default=None, help="override the provider's default model id")
    parser.add_argument("--limit", type=int, default=None, help="stop after this many posts")
    parser.add_argument("-v", "--verbose", action="store_true", help="log every retry")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(message)s",
    )

    # Imported here, not at module scope: reading `.env` is the entry point's
    # decision, so importing this module never depends on the working
    # directory (see `core/llm/__init__.py`). Keys come from the environment
    # only and are never arguments or log material.
    from dotenv import load_dotenv

    from core.llm import get_client

    load_dotenv()
    client = get_client(args.provider, model=args.model)

    counts, failures = run(args.in_path, args.out_path, client, limit=args.limit)
    print(format_summary(counts, failures, args.out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
