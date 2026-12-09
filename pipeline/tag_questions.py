"""Tag each extracted question with what it is about and how it is solved.

`Round.topics` belongs to the round, so a record can say that a round covered
Arrays and Two Pointers without saying *which* question was the two-pointer
array problem. The company page wants to let a student drill down - Amazon ->
Arrays (42) -> Two Pointers (11) -> the questions - and that needs one label
per question. This step produces it.

**It is a separate pass, not a change to extraction.** `pipeline/extract.py`,
`ExtractionResult` and `Round` are untouched, so `data/extracted/records.jsonl`
and the 50-post answer key stay valid and nothing already paid for is
re-extracted. This step reads the records, sends the question *strings* to a
model, and writes one `QuestionTag` row per question to its own file. The
joins are indices (`post_id`, `round_index`, `question_index`), which is why
nothing has to be rewritten: the tags sit beside the records and the loader
(issue #16) brings them together.

**Questions are batched, and an answer carries its index.** Forty questions
per call turns the corpus's ~3,700 questions into under a hundred requests,
which is the difference between a run that fits a free tier's daily quota and
one that does not. The price is that a model which drops, merges or reorders a
line would shift every label after it onto the wrong question - silently, and
in a direction no validator could see. So the model answers with an explicit
index per question and the answers are matched on it; an index never answered
is a failure for that question, not a null label (see `REASON_MISSING_ANSWER`).

**A label the frontend cannot count is worth less than no label.** The whole
point of this pass is counting, so both label vocabularies are closed:
`topic` must be a canonical topic from `config/topics.yaml` and `pattern` must
be one of the pattern-kind topics (`core.aliases.patterns()`). The model is
given both lists, its answer is normalised through `core/aliases.py`, and
anything still outside the list is dropped to `null` rather than bent onto the
nearest entry. Null is the expected answer for most questions - every HR,
aptitude and core-CS question has no pattern, and a question whose text does
not say what it is about has no topic either (CLAUDE.md rule 5).

**The cache is keyed by question text, not by position.** The corpus repeats
itself: "Reverse a linked list" is asked by a dozen companies, and ~390 of
its questions are a repeat of another. Hashing the text means each distinct
question is paid for once, and a resumed run skips both the rows it already
wrote and any question whose text it has already seen. There is no sidecar
cache file to go stale: the output file is the cache, and the question text
behind each row is looked back up in the input (see `load_cache`).

Usage:
    python -m pipeline.tag_questions \\
        --in data/extracted/records.jsonl \\
        --out data/extracted/question_tags.jsonl

Stop it whenever you like; re-running resumes and writes nothing new for
questions already tagged. Questions whose batch failed are in
`question_tag_failures.jsonl` beside the tags, with a reason, and are retried
by the next run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, MutableSequence, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, TextIO

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from core.aliases import known_topics, normalise_topic, topic_kind
from core.llm import LLMClient, LLMResponseError, LLMTransportError
from core.schema import QuestionTag
from pipeline.extract import Progress, _append_jsonl, _drop_partial_last_line
from pipeline.io import read_jsonl, write_jsonl
from pipeline.prompts import (
    TAG_BATCH_SIZE,
    TAG_SYSTEM_PROMPT,
    build_tag_prompt,
    build_tag_repair_prompt,
)

log = logging.getLogger(__name__)

#: One answer plus one repair attempt, as in `pipeline/extract.py` - and for a
#: sharper reason here: a rejected answer costs a whole batch of forty
#: questions, and re-sending the identical request on every later run would
#: reject it identically forever. See `build_tag_repair_prompt`.
MAX_ATTEMPTS: Final[int] = 2

#: Why a question has no tag row. Short, stable identifiers: they are written
#: to a failure log that gets grouped and counted.
REASON_INVALID_RESPONSE: Final[str] = "invalid_response"
REASON_PROVIDER_UNAVAILABLE: Final[str] = "provider_unavailable"
REASON_MISSING_ANSWER: Final[str] = "missing_answer"

#: The failure log's name when the CLI is not told otherwise. Beside the tags,
#: so one `--out` settles where a run's whole output goes.
FAILURES_FILENAME: Final[str] = "question_tag_failures.jsonl"

#: Questions between progress lines. Higher than extraction's 50 posts because
#: a question is a fortieth of a call rather than a whole one.
PROGRESS_EVERY: Final[int] = 400


class QuestionProgress(Progress):
    """`Progress`, counted in questions.

    Everything about a long run - the ETA from the average pace so far, the
    injected clock, the emit hook - is the same as extraction's, so the class
    is reused rather than copied. Only the noun differs, and a run that tells
    the operator it is on "400/427 posts" when it is on questions is a line
    worth correcting.
    """

    def line(self) -> str:
        return super().line().replace(" posts", " questions", 1)


# --------------------------------------------------------------------------
# Reading questions out of the records
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class QuestionRef:
    """One question in one round of one record, with where it was found.

    The indices are the row's identity and the text is what gets sent and
    hashed. Kept together because every stage of this step needs both: the
    batch sends the text, the answer comes back against a position in the
    batch, and the row written names the indices.
    """

    post_id: str
    round_index: int
    question_index: int
    text: str

    @property
    def key(self) -> tuple[str, int, int]:
        """The identity of the tag row for this question."""
        return (self.post_id, self.round_index, self.question_index)


def question_hash(text: str) -> str:
    """Stable short hash of a question's text, for the cache.

    Whitespace is collapsed and case folded first, so "Reverse a linked list"
    and "reverse  a linked  list" are one question and are paid for once -
    which is the point, since the corpus repeats common questions across
    companies. Sixteen hex characters of SHA-256: this is a cache key, not a
    security boundary, and a collision would at worst give two questions the
    same label.
    """
    normalised = " ".join(text.split()).casefold()
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()[:16]


def iter_questions(rows: Iterable[Mapping[str, Any]]) -> Iterator[QuestionRef]:
    """Yield every question of every round of every record, in file order.

    Rows are read defensively rather than validated as `ExperienceRecord`:
    this step's job is to label the questions a record holds, and a record
    with one odd field elsewhere still has perfectly good questions. Anything
    that is not a string question in a list of rounds is skipped, because
    there is nothing to send.
    """
    for row in rows:
        post_id = row.get("post_id")
        if not isinstance(post_id, str) or not post_id:
            log.warning("skipping a record with no usable post_id")
            continue
        rounds = row.get("rounds")
        if not isinstance(rounds, list):
            continue
        for round_index, entry in enumerate(rounds):
            if not isinstance(entry, Mapping):
                continue
            questions = entry.get("questions")
            if not isinstance(questions, list):
                continue
            for question_index, text in enumerate(questions):
                if not isinstance(text, str) or not text.strip():
                    continue
                yield QuestionRef(post_id, round_index, question_index, text)


# --------------------------------------------------------------------------
# What the model answers with
#
# This envelope is not part of the project's data shape, so it is here and not
# in `core/schema.py`: it is the wire format of one call, carrying a position
# in a batch that exists only for the length of that call. `QuestionTag` -
# the row this step writes, and what the loader and the API read - is in
# `core/schema.py` where every other model lives (CLAUDE.md rule 4).
# --------------------------------------------------------------------------


class TagAnswer(BaseModel):
    """The model's labels for one question of a batch."""

    model_config = ConfigDict(extra="forbid")

    index: int = Field(
        ge=0,
        description=(
            "The number the question was given in the list you were sent. "
            "Never null: it is how your answer is matched to its question."
        ),
    )
    topic: str | None = Field(
        default=None,
        description=(
            "One name from the Topics list - what the question is about. "
            "Null when the question's text does not make it clear."
        ),
    )
    pattern: str | None = Field(
        default=None,
        description=(
            "One name from the Patterns list - the technique the question is "
            "meant to be solved with. Null for every question that is not a "
            "coding problem, and whenever the text does not make the "
            "technique clear."
        ),
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "How well the question's text supports these labels, 0.0 to 1.0. "
            "Never null."
        ),
    )


class TagBatch(BaseModel):
    """What the model must return for one batch of questions."""

    model_config = ConfigDict(extra="forbid")

    tags: list[TagAnswer] = Field(
        description=(
            "One entry per question you were sent, each carrying its index. "
            "Include the questions whose labels are both null."
        )
    )


# --------------------------------------------------------------------------
# Closing the label vocabularies
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Labels:
    """A question's two labels and how well its text supported them.

    Separate from `QuestionTag` because this is what the cache holds: the
    labels travel with a question's *text*, while a `QuestionTag` is bound to
    one position in one record. Two posts asking the same question share one
    `Labels` and get a row each.
    """

    topic: str | None
    pattern: str | None
    confidence: float


def clean_labels(answer: TagAnswer) -> Labels:
    """Normalise one answer's labels and drop anything outside the closed lists.

    Two steps, in this order:

    * `normalise_topic` maps the model's spelling onto the canonical one, so
      "dp" and "two pointer" become "Dynamic Programming" and "Two Pointers".
      It returns unknown text unchanged, which is what makes the next step
      able to tell a canonical name from something invented.
    * anything that is not a canonical topic becomes `None`, and a `pattern`
      that is not a *pattern-kind* topic becomes `None` too.

    The second step is the one that matters. `core/aliases.py` deliberately
    passes an unknown name through so no data is lost (a company the config
    does not know keeps the post's wording), but here the opposite is right:
    these labels exist to be counted and charted, and a label outside the
    vocabulary the frontend groups by cannot be counted. Keeping "Algorithms"
    or "Coding" would add a bucket that means nothing; bending it onto the
    nearest real topic would invent a fact. So it is dropped, and the
    question's label is honestly null.

    Nothing here ever *adds* a label: a question with no pattern does not get
    one inferred from its topic.
    """
    topic = _canonical_topic(answer.topic)
    pattern = _canonical_topic(answer.pattern)
    if pattern is not None and topic_kind(pattern) != "pattern":
        # A real topic, but not a technique: "Arrays" or "DBMS" answered in
        # the pattern field. The topic field keeps whatever it answered there.
        log.debug("dropping %r as a pattern: it is not a pattern-kind topic", pattern)
        pattern = None
    return Labels(topic=topic, pattern=pattern, confidence=answer.confidence)


def _canonical_topic(text: str | None) -> str | None:
    """The canonical topic `text` names, or `None` if the config has no such topic."""
    if text is None or not text.strip():
        return None
    canonical = normalise_topic(text)
    # `normalise_topic` returns unknown text unchanged, so membership of the
    # canonical vocabulary is exactly the test for "can this be counted?".
    # `known_topics()` reads a map cached for the life of the process.
    return canonical if canonical in known_topics() else None


# --------------------------------------------------------------------------
# Failures
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class TagFailure:
    """One question that got no tag, and why.

    Per question rather than per batch, although the failures happen per
    batch: the log is read to answer "what is still missing, and why", and
    the thing that is missing is a question. It also means the log can be
    compacted against the tags that did land, the same way the extraction
    log is.

    `detail` is a message from `core/llm/base.py` or a path-and-type summary
    of a `ValidationError` - never the model's output and never a question's
    text, so a failure log is safe to read and commit.
    """

    post_id: str
    round_index: int
    question_index: int
    reason: str
    detail: str
    attempts: int = 0

    @property
    def key(self) -> tuple[str, int, int]:
        """The tag row this failure stands in for."""
        return (self.post_id, self.round_index, self.question_index)

    def as_row(self) -> dict[str, Any]:
        """Return the failure as a JSONL row for the failure log."""
        return {
            "post_id": self.post_id,
            "round_index": self.round_index,
            "question_index": self.question_index,
            "reason": self.reason,
            "detail": self.detail,
            "attempts": self.attempts,
        }


class _FailureLog(list[TagFailure]):
    """A failure list that also writes each failure to disk as it is added.

    Flushed per failure, for the same reason the tags are: a run that dies is
    exactly when the log is read, and the reason a batch failed is what the
    next run needs.
    """

    def __init__(self, handle: TextIO) -> None:
        super().__init__()
        self._handle = handle

    def append(self, failure: TagFailure) -> None:
        super().append(failure)
        self._handle.write(json.dumps(failure.as_row(), ensure_ascii=False) + "\n")
        self._handle.flush()


def _record_failures(
    failures: MutableSequence[TagFailure] | None,
    refs: Sequence[QuestionRef],
    *,
    reason: str,
    detail: str,
    attempts: int,
) -> None:
    """Log one line for a failed batch and append a failure per question.

    One log line rather than forty: a batch fails as a unit, and forty
    identical warnings would bury the next real failure.
    """
    log.warning(
        "tagging failed for %d question(s) (%s): %s", len(refs), reason, detail
    )
    if failures is None:
        return
    for ref in refs:
        failures.append(
            TagFailure(
                post_id=ref.post_id,
                round_index=ref.round_index,
                question_index=ref.question_index,
                reason=reason,
                detail=detail,
                attempts=attempts,
            )
        )


def _field_problems(error: ValidationError) -> str:
    """Summarise a `ValidationError` as field paths and error types.

    Never `str(error)`: pydantic quotes `input_value` per bad field, which
    here is a piece of a question. The failure log has to be safe to commit
    (CLAUDE.md rule 6 is about resumes; the same discipline applies to every
    log in this repo).
    """
    return "; ".join(
        f"{'.'.join(str(part) for part in item['loc']) or '<root>'}: {item['type']}"
        for item in error.errors()
    )


# --------------------------------------------------------------------------
# One batch
# --------------------------------------------------------------------------


def tag_batch(
    refs: Sequence[QuestionRef],
    client: LLMClient,
    *,
    failures: MutableSequence[TagFailure] | None = None,
) -> dict[tuple[str, int, int], Labels]:
    """Label one batch of questions, returning the labels that came back.

    The answer is matched to its question by the index the model was given,
    not by position in its reply - a model that reorders its answers would
    otherwise relabel the whole batch. An index the model never answered, or
    answered twice, or that was never asked about, is left out of the result
    and recorded as `REASON_MISSING_ANSWER`, so the question is retried by the
    next run rather than written as a null label that the cache would then
    treat as settled.

    Returns an empty dict and records a failure per question when the provider
    never answered or answered in the wrong shape. Propagates `LLMConfigError`:
    a missing key is a broken run, not a bad batch.
    """
    if not refs:
        return {}

    questions = [ref.text for ref in refs]
    error: LLMResponseError | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        user = (
            build_tag_prompt(questions)
            if error is None
            else build_tag_repair_prompt(questions, str(error))
        )
        try:
            answer = client.complete_json(TAG_SYSTEM_PROMPT, user, TagBatch)
            break
        except LLMResponseError as exc:
            error = exc
            if attempt == MAX_ATTEMPTS:
                _record_failures(
                    failures,
                    refs,
                    reason=REASON_INVALID_RESPONSE,
                    detail=str(exc),
                    attempts=MAX_ATTEMPTS,
                )
                return {}
            log.info("retrying a batch of %d after an invalid answer: %s", len(refs), exc)
        except LLMTransportError as exc:
            _record_failures(
                failures,
                refs,
                reason=REASON_PROVIDER_UNAVAILABLE,
                detail=str(exc),
                attempts=exc.attempts,
            )
            return {}

    try:
        batch = TagBatch.model_validate(answer)
    except ValidationError as exc:  # pragma: no cover - the client validated it
        # Reaching here means the client handed back something its own
        # validation passed and this one does not, which is a bug in this repo
        # rather than a bad answer. Still a failure rather than a raise, so one
        # such bug cannot end a run of a hundred batches.
        _record_failures(
            failures,
            refs,
            reason=REASON_INVALID_RESPONSE,
            detail=_field_problems(exc),
            attempts=MAX_ATTEMPTS,
        )
        return {}

    labels: dict[tuple[str, int, int], Labels] = {}
    answered: set[int] = set()
    for tag in batch.tags:
        if tag.index >= len(refs):
            log.warning("ignoring an answer for index %d, which was not sent", tag.index)
            continue
        if tag.index in answered:
            # Two answers for one question: there is no way to choose between
            # them, so the question is left for the next run (below).
            log.warning("ignoring a second answer for index %d", tag.index)
            continue
        answered.add(tag.index)
        labels[refs[tag.index].key] = clean_labels(tag)

    unanswered = [ref for index, ref in enumerate(refs) if index not in answered]
    if unanswered:
        _record_failures(
            failures,
            unanswered,
            reason=REASON_MISSING_ANSWER,
            detail=(
                f"the model answered {len(answered)} of {len(refs)} questions "
                f"in the batch"
            ),
            attempts=MAX_ATTEMPTS if error is not None else 1,
        )
    return labels


# --------------------------------------------------------------------------
# The run: cache, batching, resuming
# --------------------------------------------------------------------------


def load_done(out_path: Path) -> dict[tuple[str, int, int], Labels]:
    """Return the tags already written to `out_path`, by question key.

    This is half the cache, and it is the output file rather than a sidecar
    index for the reason extraction's is: the only thing worth skipping is a
    row that actually survived to disk.

    A missing file means a first run. A row that cannot identify itself is
    ignored rather than trusted - it cannot stop its question from being
    tagged again, and re-tagging is the safe direction.
    """
    if not out_path.exists():
        return {}
    done: dict[tuple[str, int, int], Labels] = {}
    for row in read_jsonl(out_path):
        try:
            tag = QuestionTag.model_validate(row)
        except ValidationError:
            log.warning("ignoring an unreadable row in %s", out_path)
            continue
        done[(tag.post_id, tag.round_index, tag.question_index)] = Labels(
            topic=tag.topic, pattern=tag.pattern, confidence=tag.confidence
        )
    return done


def load_cache(
    refs: Iterable[QuestionRef], done: Mapping[tuple[str, int, int], Labels]
) -> dict[str, Labels]:
    """Build the text cache: question hash -> labels, from the rows already written.

    The other half of the cache, and the reason `QuestionTag` needs no hash
    column: a written row names a position, and the question text at that
    position is in the input, so the hash can be recomputed by reading the two
    together. The alternative - storing the hash in every row - would put a
    cache key in the shape the database and the API carry, to save a pass over
    a file this step is already reading.

    The corpus repeats itself (about a tenth of its questions are a duplicate
    of another), so this is what keeps a resumed run from paying again for a
    question it has already seen under a different post.
    """
    cache: dict[str, Labels] = {}
    for ref in refs:
        labels = done.get(ref.key)
        if labels is not None:
            cache[question_hash(ref.text)] = labels
    return cache


def _batched(refs: Iterable[QuestionRef], size: int) -> Iterator[list[QuestionRef]]:
    """Group refs into lists of at most `size`, yielding the last partial one."""
    batch: list[QuestionRef] = []
    for ref in refs:
        batch.append(ref)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def tag_all(
    refs: Sequence[QuestionRef],
    client: LLMClient,
    counts: Counter[str],
    failures: MutableSequence[TagFailure],
    *,
    done: Mapping[tuple[str, int, int], Labels] | None = None,
    cache: dict[str, Labels] | None = None,
    limit: int | None = None,
    batch_size: int = TAG_BATCH_SIZE,
    progress: Progress | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield a JSON-safe `QuestionTag` row per question that could be tagged.

    A generator, so the caller writes each row as it arrives and a run cut
    short keeps what it paid for.

    Three things happen before a question is sent, in order:

    * a question whose row is already in `done` is skipped entirely - no row,
      no call. That is what makes a re-run write nothing;
    * a question whose *text* has been tagged before (in an earlier run, or in
      a batch this run has already had back) gets that answer from `cache` - a
      row, but no call. Two copies of one question inside the *same* batch are
      both sent, because the cache cannot be filled until the batch returns;
      that costs a line in one request, and de-duplicating a batch in flight
      would cost the one-index-per-question guarantee the matching rests on;
    * everything left is grouped into batches of `batch_size` and sent.

    `limit` counts questions *sent to the model*, not rows read, because what
    a run rations is requests; skipping a thousand cached questions should not
    use up a `--limit 100`. It is rounded up to a whole batch, since a batch
    is the unit a request pays for.
    """
    done = done if done is not None else {}
    cache = cache if cache is not None else {}
    pending: list[QuestionRef] = []

    for ref in refs:
        counts["read"] += 1
        if ref.key in done:
            counts["skipped_cached"] += 1
            continue
        labels = cache.get(question_hash(ref.text))
        if labels is not None:
            counts["reused_text"] += 1
            yield _row(ref, labels)
            continue
        if limit is not None and counts["sent"] >= limit:
            counts["left_for_next_run"] += 1
            continue
        pending.append(ref)
        counts["sent"] += 1
        if len(pending) >= batch_size:
            yield from _run_batch(pending, client, counts, failures, cache, progress)
            pending = []

    if pending:
        yield from _run_batch(pending, client, counts, failures, cache, progress)


def _run_batch(
    batch: Sequence[QuestionRef],
    client: LLMClient,
    counts: Counter[str],
    failures: MutableSequence[TagFailure],
    cache: dict[str, Labels],
    progress: Progress | None,
) -> Iterator[dict[str, Any]]:
    """Send one batch, count what came back, and yield its rows.

    The answers go into `cache` as well as into rows, so a question repeated
    later in the same run costs nothing - the corpus's duplicates are not
    conveniently adjacent.
    """
    counts["calls"] += 1
    labels_by_key = tag_batch(batch, client, failures=failures)
    for ref in batch:
        if progress is not None:
            progress.tick()
        labels = labels_by_key.get(ref.key)
        if labels is None:
            counts["failed"] += 1
            continue
        cache[question_hash(ref.text)] = labels
        counts["tagged"] += 1
        if labels.topic is not None:
            counts["with_topic"] += 1
        if labels.pattern is not None:
            counts["with_pattern"] += 1
        yield _row(ref, labels)


def _row(ref: QuestionRef, labels: Labels) -> dict[str, Any]:
    """Validate one question's labels as a `QuestionTag` and return it as a row."""
    return QuestionTag(
        post_id=ref.post_id,
        round_index=ref.round_index,
        question_index=ref.question_index,
        topic=labels.topic,
        pattern=labels.pattern,
        confidence=labels.confidence,
    ).model_dump(mode="json")


def compact_failures(
    path: Path, *, tagged: Iterable[tuple[str, int, int]]
) -> int:
    """Rewrite the failure log as one current row per question, returning how many.

    Across resumes the log would otherwise only grow: a question whose batch
    hit a 429 last night and failed again this morning has two rows, and one
    that failed last night and was tagged this morning still has one. Neither
    is true. Keeping the last row per question and dropping the ones now
    tagged leaves a file that answers "what is still missing, and why".

    Order is preserved so the file stays diff-friendly between runs.
    """
    if not path.exists():
        return 0
    settled = set(tagged)
    latest: dict[tuple[str, int, int], dict[str, Any]] = {}
    for row in read_jsonl(path):
        post_id = row.get("post_id")
        round_index = row.get("round_index")
        question_index = row.get("question_index")
        if not isinstance(post_id, str) or not isinstance(round_index, int):
            continue
        if not isinstance(question_index, int):
            continue
        key = (post_id, round_index, question_index)
        if key in settled:
            continue
        latest[key] = row  # last write wins: a later run's reason supersedes
    return write_jsonl(path, latest.values())


def run(
    in_path: Path,
    out_path: Path,
    client: LLMClient,
    *,
    limit: int | None = None,
    batch_size: int = TAG_BATCH_SIZE,
    failures_path: Path | None = None,
    progress_emit: Callable[[str], None] | None = None,
) -> tuple[Counter[str], list[TagFailure]]:
    """Tag every question in `in_path` that is not already tagged in `out_path`.

    Re-running is safe and cheap: rows are appended, a question that already
    has one is skipped, and a question whose text has been tagged before is
    answered from the cache rather than paid for again. Failures go to
    `failures_path` (by default `question_tag_failures.jsonl` beside the tags)
    and are retried by the next run.
    """
    counts: Counter[str] = Counter()
    failures_file = failures_path or out_path.with_name(FAILURES_FILENAME)

    _drop_partial_last_line(out_path)
    done = load_done(out_path)
    # Two passes over the input: one to build the cache, one to tag. The file
    # is a few MB and the alternative is holding every question in memory
    # twice over - and this pass is what lets the rows stay free of a hash
    # column (see `load_cache`).
    cache = load_cache(iter_questions(read_jsonl(in_path)), done)
    refs = list(iter_questions(read_jsonl(in_path)))
    pending = sum(1 for ref in refs if ref.key not in done)
    total = min(limit, pending) if limit is not None else pending
    progress = QuestionProgress(total, every=PROGRESS_EVERY, emit=progress_emit)

    failures_file.parent.mkdir(parents=True, exist_ok=True)
    with failures_file.open("a", encoding="utf-8") as handle:
        failures = _FailureLog(handle)
        counts["written"] = _append_jsonl(
            out_path,
            tag_all(
                refs,
                client,
                counts,
                failures,
                done=done,
                cache=cache,
                limit=limit,
                batch_size=batch_size,
                progress=progress,
            ),
        )

    # Read the keys back from the file rather than collecting them in the
    # loop: the file is the record of what actually landed, and compaction
    # must not drop a failure row on the strength of a write that did not.
    counts["failures_logged"] = compact_failures(failures_file, tagged=load_done(out_path))
    return counts, list(failures)


def _percent(part: int, whole: int) -> str:
    """Format a share, or "n/a" when there is nothing to take a share of.

    A run that sent no questions has no tag rate; printing "0.0%" for it would
    be a made-up statistic (CLAUDE.md rule 5).
    """
    if whole <= 0:
        return "n/a"
    return f"{part / whole * 100:.1f}%"


def format_summary(
    counts: Counter[str],
    failures: list[TagFailure],
    out_path: Path,
    failures_path: Path | None = None,
) -> str:
    """Build the CLI summary: what was read, written, and how much was labelled.

    The two label rates are per *tagged question*, not per question read: they
    answer "how often does a question's text say what it is about?", which is
    the number worth watching between prompt changes. A high null rate is not
    a fault here - most questions have no pattern - so the summary reports it
    rather than scoring it.
    """
    tagged = counts["tagged"]
    lines = [
        f"questions read:  {counts['read']}",
        f"already tagged:  {counts['skipped_cached']} skipped",
        f"from text cache: {counts['reused_text']} (a repeat of another question)",
        f"sent to model:   {counts['sent']} in {counts['calls']} call(s)",
        f"tagged:          {tagged}",
        f"failed:          {counts['failed']}",
        f"written:         {counts['written']}  -> {out_path}",
        f"with a topic:    {counts['with_topic']}  ({_percent(counts['with_topic'], tagged)} of tagged)",
        f"with a pattern:  {counts['with_pattern']}  ({_percent(counts['with_pattern'], tagged)} of tagged)",
    ]
    if counts["left_for_next_run"]:
        lines.append(f"left by --limit: {counts['left_for_next_run']}")
    if failures:
        by_reason = Counter(failure.reason for failure in failures)
        lines.append("failures by reason:")
        lines += [f"  {reason:<22} {count}" for reason, count in sorted(by_reason.items())]
    if failures_path is not None:
        lines.append(f"open failures:   {counts['failures_logged']}  -> {failures_path}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Tag each extracted interview question with a topic and a solution "
            "pattern, using the closed lists in config/topics.yaml."
        ),
    )
    parser.add_argument("--in", dest="in_path", type=Path, required=True, help="JSONL of extracted records")
    parser.add_argument("--out", dest="out_path", type=Path, required=True, help="JSONL output of question tags; questions already in it are skipped")
    parser.add_argument("--failures", dest="failures_path", type=Path, default=None, help=f"JSONL failure log (default: {FAILURES_FILENAME} beside --out)")
    parser.add_argument("--provider", default="gemini", help="LLM provider: gemini or groq")
    parser.add_argument("--model", default=None, help="override the provider's default model id")
    parser.add_argument("--limit", type=int, default=None, help="stop after about this many questions that are not already tagged (rounded up to a whole batch)")
    parser.add_argument("--batch-size", type=int, default=TAG_BATCH_SIZE, help=f"questions per call (default {TAG_BATCH_SIZE})")
    parser.add_argument("-v", "--verbose", action="store_true", help="log every retry")
    args = parser.parse_args(argv)

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(message)s",
    )

    # Imported here, not at module scope: reading `.env` is the entry point's
    # decision, so importing this module never depends on the working
    # directory. Keys come from the environment only (CLAUDE.md rule 2).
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
        batch_size=args.batch_size,
        failures_path=failures_path,
        # Progress is CLI output, not a log line: a run of a hundred calls has
        # to show it without the operator having to ask for -v.
        progress_emit=print,
    )
    print(format_summary(counts, failures, args.out_path, failures_path))
    # A run that failed every batch should be distinguishable by a wrapper
    # script without parsing text.
    return 1 if counts["sent"] and not counts["tagged"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
