"""Turn one cleaned post into one validated `ExperienceRecord`.

This is the step where the project stops handling text and starts handling
facts, and it is the only step that spends money and can fail for reasons
outside the repo. Both of those shape the design.

**One post, one function.** `extract_one` takes a post and a client and
returns a record or `None`. It never reads a file, never writes one, and
never decides whether to carry on - so the batch runner at the bottom of
this module (caching, resuming, the failure log, progress) is built on top
of it without this function growing a second job, and so a single awkward
post can be replayed in a REPL.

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

Stop it whenever you like. Re-running the same command resumes: every post
already in the output file is skipped, so the free tier is never spent twice
on the same post. `--limit 200` extracts the next 200 unextracted posts,
which is how a run is kept inside a daily quota. Posts that failed are in
`failures.jsonl` beside the records, with a reason, and are retried by the
next run.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import Counter
from collections.abc import Callable, Collection, Iterator, Mapping, MutableSequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, TextIO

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
# Batch extraction
#
# Three things make a 4,800-post run over a free tier survivable, and all of
# them are about stopping and starting again rather than about the extraction
# itself:
#
# * the **cache is the output file**. Every record already in
#   `records.jsonl` is a post that has been paid for, so the runner reads the
#   ids back and skips them. There is no separate cache file to go stale, and
#   nothing to keep in step: deleting the output is how you ask for a fresh
#   run.
# * **a record is on disk before the next call is made.** Output is appended
#   and flushed per row, so an interrupted run loses the post in flight and
#   nothing else. The price is that this step is no longer idempotent by
#   truncation - it is idempotent because a second run finds every id in the
#   cache and writes nothing.
# * **failures are data and are kept.** They are not cached: a post that
#   failed because the provider was unavailable is retried by the next run,
#   which is the whole point of distinguishing that reason.
#
# Rate limiting deliberately does not live here. Each provider client paces
# itself through `core.llm.base.RateLimiter` at the per-minute limit its
# free tier publishes, and it does so per HTTP attempt, which is the only
# place that can see retries. The loop below is serial for the same reason:
# concurrency would spend the quota faster than the limiter can hand it out
# and turn a slow run into a run of 429s.
# --------------------------------------------------------------------------

#: Posts between progress lines, as the issue asks. At a free tier's ten
#: requests a minute that is a line roughly every five minutes.
PROGRESS_EVERY: Final[int] = 50

#: Consecutive `provider_unavailable` failures that end a run. A daily quota
#: that is used up fails every remaining post in exactly the same way, and
#: logging that 4,800 times buries the real failures and wastes an evening.
#: Stopping is cheap because the next run resumes from the cache. Ten rather
#: than three: a provider having a bad minute should not end a run that the
#: client's own backoff would have ridden out.
MAX_CONSECUTIVE_PROVIDER_FAILURES: Final[int] = 10

#: The failure log's name when the CLI is not told otherwise. It sits next to
#: the records so one `--out` settles where a run's whole output goes.
FAILURES_FILENAME: Final[str] = "failures.jsonl"


def load_done_ids(out_path: Path) -> set[str]:
    """Return the post_ids already extracted into `out_path`.

    This is the cache. It is the output file rather than a sidecar index
    because the only thing worth skipping is a post whose record actually
    survived to disk - an index could claim a post was done after the write
    that would have proved it was lost.

    A missing file means a first run, not an error. Rows without a usable
    `post_id` are ignored rather than trusted: a row that cannot identify
    itself cannot stop its post from being extracted again, and re-extracting
    is the safe direction.
    """
    if not out_path.exists():
        return set()
    done: set[str] = set()
    for row in read_jsonl(out_path):
        post_id = row.get("post_id")
        if isinstance(post_id, str) and post_id:
            done.add(post_id)
    return done


def _drop_partial_last_line(path: Path) -> bool:
    """Remove a trailing half-written line, returning whether anything changed.

    Appending to a file whose last line was cut off mid-write - a `kill -9`,
    a full disk, a laptop lid - would leave that broken line in the middle of
    the output forever, where `read_jsonl` skips it on every later pass and
    the post it belonged to is neither cached nor recoverable. A JSONL file
    that does not end in a newline has exactly that problem, so the partial
    line goes before anything is added after it.

    Only ever discards bytes after the last newline, so a complete file is
    untouched and the records before the cut are kept.
    """
    if not path.exists() or path.stat().st_size == 0:
        return False
    with path.open("rb") as handle:
        handle.seek(-1, 2)
        if handle.read(1) == b"\n":
            return False
    content = path.read_text(encoding="utf-8")
    keep, _, partial = content.rpartition("\n")
    log.warning(
        "%s ended mid-line (%d bytes); dropping the partial record and resuming",
        path,
        len(partial),
    )
    # The newline `rpartition` consumed has to come back, or the next append
    # would join onto the line before the one just dropped.
    path.write_text(keep + "\n" if keep else "", encoding="utf-8")
    return True


def count_pending(in_path: Path, done: Collection[str]) -> int:
    """Count the input rows that are not already in the cache.

    A second pass over the input, which costs a few seconds on 15 MB and buys
    the only honest ETA available: without a denominator a progress line can
    say how long a run has taken but not how long it has left. Rows with no
    `post_id` count as pending - they will be attempted, and fail as
    `invalid_post`.
    """
    return sum(1 for row in read_jsonl(in_path) if row.get("post_id") not in done)


def format_duration(seconds: float) -> str:
    """Render a duration the way someone watching a long run reads it.

    Two units at most, largest first: "2h 41m" answers "can I go to bed?",
    and "2h 41m 09s" does not answer it any better.
    """
    if seconds < 0 or seconds != seconds:  # negative, or NaN from a 0-length run
        return "unknown"
    total = int(seconds)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


class Progress:
    """Report how a long run is going, every `every` posts.

    The ETA is a flat extrapolation of the average time per post so far, and
    that is the right model here rather than a lazy one: the pace of this
    step is set almost entirely by the provider's per-minute limiter, so
    posts cost very nearly the same each. It is quoted from the first
    progress line on, when the average rests on 50 posts, which is enough to
    be worth printing and far too few to be precise - hence a duration
    rounded to minutes rather than a finishing time.

    `emit` and `monotonic` are injected: the CLI prints, a library caller
    logs, and a test can drive a fake clock instead of waiting out a run.
    """

    def __init__(
        self,
        total: int,
        *,
        every: int = PROGRESS_EVERY,
        emit: Callable[[str], None] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._total = max(total, 0)
        self._every = max(every, 1)
        self._emit = emit if emit is not None else log.info
        self._monotonic = monotonic
        self._started = monotonic()
        self._done = 0

    @property
    def done(self) -> int:
        """Posts attempted so far."""
        return self._done

    def tick(self) -> None:
        """Count one attempted post, reporting on every `every`-th one.

        Called for attempted posts only. A cached post that is skipped costs
        no time and must not move an ETA built from how long a call takes.
        """
        self._done += 1
        if self._done % self._every == 0:
            self._emit(self.line())

    def line(self) -> str:
        """The progress line for right now."""
        elapsed = self._monotonic() - self._started
        return (
            f"{self._done}/{self._total} posts"
            f"  elapsed {format_duration(elapsed)}"
            f"  eta {self._eta(elapsed)}"
        )

    def _eta(self, elapsed: float) -> str:
        """Time left at the average pace so far, or "unknown" if it cannot be known."""
        remaining = self._total - self._done
        if self._done <= 0 or remaining <= 0:
            # Either nothing has been timed yet, or the count the run started
            # from was wrong (an input that grew mid-run). Both are "no
            # estimate" rather than a number to be read out loud.
            return "unknown"
        return format_duration(elapsed / self._done * remaining)


class _FailureLog(list[ExtractionFailure]):
    """A failure list that also writes each failure to disk as it is added.

    `extract_one` takes a `MutableSequence` and appends to it, so the runner
    can hand it a list that happens to have a file behind it and keep the
    streaming write in one place. Flushed per failure for the same reason
    records are: a run that dies has to leave its failures behind, since the
    reason a post failed is exactly what the next run needs.
    """

    def __init__(self, handle: TextIO) -> None:
        super().__init__()
        self._handle = handle

    def append(self, failure: ExtractionFailure) -> None:
        super().append(failure)
        self._handle.write(json.dumps(failure.as_row(), ensure_ascii=False) + "\n")
        self._handle.flush()


def compact_failures(path: Path, *, succeeded: Collection[str]) -> int:
    """Rewrite the failure log as one current row per post, returning how many.

    Run at the end of a run, because across resumes the log would otherwise
    only grow: a post that failed on a 429 last night and failed again this
    morning has two rows, and a post that failed last night and succeeded
    this morning still has one. Neither is true. Keeping the last row per
    post and dropping the posts in `succeeded` leaves a file that answers
    "what is still missing, and why" - which is what it is read for.

    Order is preserved so the file stays diff-friendly between runs.
    """
    if not path.exists():
        return 0
    latest: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        post_id = row.get("post_id")
        if isinstance(post_id, str) and post_id not in succeeded:
            # Last write wins: a later run's reason supersedes an earlier one.
            latest[post_id] = row
    return write_jsonl(path, latest.values())


def extract_posts(
    rows: Iterator[dict[str, Any]],
    client: LLMClient,
    counts: Counter[str],
    failures: MutableSequence[ExtractionFailure],
    *,
    done: Collection[str] = (),
    limit: int | None = None,
    progress: Progress | None = None,
    max_consecutive_provider_failures: int = MAX_CONSECUTIVE_PROVIDER_FAILURES,
) -> Iterator[dict[str, Any]]:
    """Yield a JSON-safe record per extractable post, accumulating counts.

    A generator so the caller writes each record as it arrives: a run over
    thousands of posts takes hours at free-tier rates, and a crash in hour
    three must not lose hours one and two.

    Posts whose id is in `done` are skipped without a call - that is the
    cache. `limit` counts posts *attempted*, not rows read, because what a
    run is rationing is requests; skipping a thousand cached posts should not
    use up a `--limit 100`.

    Stops early, with `counts["stopped_early"]`, after
    `max_consecutive_provider_failures` posts in a row have failed because
    the provider did not answer. Anything else - invalid answers, unusable
    rows - is a property of single posts and never ends the run.
    """
    consecutive_provider_failures = 0
    for row in rows:
        post_id = row.get("post_id")
        if isinstance(post_id, str) and post_id in done:
            counts["read"] += 1
            counts["skipped_cached"] += 1
            continue
        if limit is not None and counts["attempted"] >= limit:
            # Left for the next run, and not counted as read: the summary's
            # "read" is posts this run took responsibility for.
            break

        counts["read"] += 1
        counts["attempted"] += 1
        record = extract_one(row, client, failures=failures)
        if progress is not None:
            progress.tick()

        if record is None:
            counts["failed"] += 1
            # The reason is on the failure just appended; reading it back
            # beats returning it from `extract_one`, whose contract (a record
            # or `None`) is relied on by the single-post callers.
            reason = failures[-1].reason if failures else ""
            if reason == REASON_PROVIDER_UNAVAILABLE:
                consecutive_provider_failures += 1
                if consecutive_provider_failures >= max_consecutive_provider_failures:
                    counts["stopped_early"] = 1
                    log.error(
                        "stopping: %d posts in a row failed because the provider did not "
                        "answer, which is what an exhausted quota looks like. Re-run later; "
                        "the posts already extracted will be skipped.",
                        consecutive_provider_failures,
                    )
                    return
            else:
                consecutive_provider_failures = 0
            continue

        consecutive_provider_failures = 0
        if record.is_interview_experience:
            counts["extracted"] += 1
        else:
            counts["not_experience"] += 1
        if record.year_source == YearSource.POST_DATE:
            counts["year_from_post_date"] += 1
        yield record.model_dump(mode="json")


def _append_jsonl(path: Path, rows: Iterator[Mapping[str, Any]]) -> int:
    """Append rows to a JSONL file, flushing each, and return how many.

    Deliberately not `pipeline.io.write_jsonl`, which truncates: that is the
    right default for a step that can redo its work in seconds, and the wrong
    one for the step whose output *is* its cache. Flushing per row is what
    makes "resume after a stop" mean the post in flight rather than the hour.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            written += 1
    return written


def run(
    in_path: Path,
    out_path: Path,
    client: LLMClient,
    *,
    limit: int | None = None,
    failures_path: Path | None = None,
    progress_emit: Callable[[str], None] | None = None,
) -> tuple[Counter[str], list[ExtractionFailure]]:
    """Extract every post in `in_path` that is not already in `out_path`.

    Re-running is safe and cheap: records are appended, and a post that
    already has one is skipped rather than paid for twice. Failures go to
    `failures_path` (by default `failures.jsonl` beside the records) and are
    retried by the next run.
    """
    counts: Counter[str] = Counter()
    failures_file = failures_path or out_path.with_name(FAILURES_FILENAME)

    _drop_partial_last_line(out_path)
    done = load_done_ids(out_path)
    pending = count_pending(in_path, done)
    total = min(limit, pending) if limit is not None else pending
    progress = Progress(total, emit=progress_emit)

    failures_file.parent.mkdir(parents=True, exist_ok=True)
    with failures_file.open("a", encoding="utf-8") as handle:
        failures = _FailureLog(handle)
        counts["written"] = _append_jsonl(
            out_path,
            extract_posts(
                read_jsonl(in_path),
                client,
                counts,
                failures,
                done=done,
                limit=limit,
                progress=progress,
            ),
        )

    # Read the ids back rather than collecting them in the loop: the file is
    # the record of what was actually paid for, and compaction must not drop
    # a failure row on the strength of a write that did not land.
    counts["failures_logged"] = compact_failures(
        failures_file, succeeded=load_done_ids(out_path)
    )
    return counts, list(failures)


def _percent(part: int, whole: int) -> str:
    """Format a share, or "n/a" when there is nothing to take a share of.

    A run that attempted no posts has no success rate; printing "0.0%" or
    "100%" for it would be a made-up statistic (CLAUDE.md rule 5).
    """
    if whole <= 0:
        return "n/a"
    return f"{part / whole * 100:.1f}%"


def format_summary(
    counts: Counter[str],
    failures: list[ExtractionFailure],
    out_path: Path,
    failures_path: Path | None = None,
) -> str:
    """Build the CLI summary: what was read, written, and why anything was dropped.

    The two rates the issue asks for are both per *attempt*, not per input
    row: cached posts are not successes of this run, and counting them as
    such would make a resumed run of ten posts report a 99% success rate.
    """
    attempted = counts["attempted"]
    succeeded = counts["extracted"] + counts["not_experience"]
    lines = [
        f"read:            {counts['read']}",
        f"cached:          {counts['skipped_cached']} skipped (already extracted)",
        f"attempted:       {attempted}",
        f"interview posts: {counts['extracted']}",
        f"not experiences: {counts['not_experience']}",
        f"year from date:  {counts['year_from_post_date']}",
        f"failed:          {counts['failed']}",
        f"written:         {counts['written']}  -> {out_path}",
        f"success rate:    {_percent(succeeded, attempted)} of attempted posts",
        f"not experience:  {_percent(counts['not_experience'], succeeded)} of extractions",
    ]
    if failures:
        by_reason = Counter(failure.reason for failure in failures)
        lines.append("failures by reason:")
        lines += [f"  {reason:<22} {count}" for reason, count in sorted(by_reason.items())]
    if failures_path is not None:
        lines.append(f"open failures:   {counts['failures_logged']}  -> {failures_path}")
    if counts["stopped_early"]:
        lines.append(
            "STOPPED EARLY: the provider stopped answering (quota?). Re-run to continue; "
            "extracted posts will be skipped."
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract structured interview records from cleaned posts with an LLM.",
    )
    parser.add_argument("--in", dest="in_path", type=Path, required=True, help="anonymised JSONL input")
    parser.add_argument("--out", dest="out_path", type=Path, required=True, help="JSONL output of records; already-extracted posts in it are skipped")
    parser.add_argument("--failures", dest="failures_path", type=Path, default=None, help="JSONL failure log (default: failures.jsonl beside --out)")
    parser.add_argument("--provider", default="gemini", help="LLM provider: gemini or groq")
    parser.add_argument("--model", default=None, help="override the provider's default model id")
    parser.add_argument("--limit", type=int, default=None, help="stop after this many posts that are not already extracted")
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

    failures_path = args.failures_path or args.out_path.with_name(FAILURES_FILENAME)
    counts, failures = run(
        args.in_path,
        args.out_path,
        client,
        limit=args.limit,
        failures_path=failures_path,
        # Progress is CLI output, not a log line: an hours-long run has to
        # show it without the operator having to ask for -v.
        progress_emit=print,
    )
    print(format_summary(counts, failures, args.out_path, failures_path))
    # A run cut short by the provider has not done what it was asked, and a
    # wrapper script or cron job should be able to tell without parsing text.
    return 1 if counts["stopped_early"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
