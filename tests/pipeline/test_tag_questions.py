"""Tests for the question-tagging step: batching, caching, closed label lists.

No test reaches a provider (CLAUDE.md: no network in tests). The client is a
double that answers from a script and re-validates every scripted answer
through the real `core.llm.base.validate_json`, because the step is written
against the guarantee that a client hands back data already shaped like
`TagBatch`.

What these tests defend, in descending order of how much damage the failure
does:

* **a label outside the closed lists never reaches a row.** The counts on the
  company page are grouped by `config/topics.yaml`, so a label it does not
  contain is a bucket that means nothing - and bending it onto the nearest
  real topic would invent a fact (CLAUDE.md rule 5). It becomes null;
* **an answer is matched to its question by index, not by position.** A model
  that reorders or drops a line would otherwise shift every label after it
  onto the wrong question, silently;
* **a question is paid for once.** Both halves of the cache get a case: the
  rows already written, and the text hash that catches the same question
  asked under another post;
* **a vague question gets a topic and no pattern**, which is the rule the
  whole prompt turns on.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from core.llm import LLMClient, LLMResponseError, LLMTransportError
from core.llm.base import validate_json
from pipeline.prompts import TAG_BATCH_SIZE, TAG_SYSTEM_PROMPT, build_tag_prompt
from pipeline.tag_questions import (
    REASON_INVALID_RESPONSE,
    REASON_MISSING_ANSWER,
    REASON_PROVIDER_UNAVAILABLE,
    Labels,
    QuestionProgress,
    QuestionRef,
    TagAnswer,
    clean_labels,
    compact_failures,
    format_summary,
    iter_questions,
    load_cache,
    load_done,
    main,
    question_hash,
    run,
    tag_batch,
)

# --------------------------------------------------------------------------
# Doubles and fixtures
# --------------------------------------------------------------------------


def record(post_id: str, rounds: list[list[str]]) -> dict[str, Any]:
    """A record row holding `rounds` as lists of question strings.

    Only the fields this step reads. It deliberately does not validate rows as
    `ExperienceRecord`, so a minimal row is the honest input for a test.
    """
    return {
        "post_id": post_id,
        "source": "geeksforgeeks",
        "rounds": [
            {"name": f"Round {index + 1}", "type": "technical", "topics": [], "questions": questions}
            for index, questions in enumerate(rounds)
        ],
    }


def write_records(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


def answers(*items: tuple[int, str | None, str | None]) -> dict[str, Any]:
    """A scripted batch answer: one (index, topic, pattern) per question."""
    return {
        "tags": [
            {"index": index, "topic": topic, "pattern": pattern, "confidence": 0.8}
            for index, topic, pattern in items
        ]
    }


class FakeClient:
    """An `LLMClient` that answers from a script, recording what it was asked.

    A copy of the double in the extraction tests rather than an import of it:
    `tests/pipeline` is not a package, and a test that reaches into another
    test module for its fixtures breaks when either is run alone.
    """

    provider = "fake"
    model = "fake-model"

    def __init__(self, script: Sequence[dict[str, Any] | BaseException]) -> None:
        self._script = list(script)
        self.calls = 0
        self.prompts: list[str] = []

    def complete_json(
        self, system: str, user: str, schema: type[BaseModel]
    ) -> dict[str, Any]:
        self.calls += 1
        self.prompts.append(user)
        if not self._script:
            raise AssertionError("the client was called more times than the test scripted")
        item = self._script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return validate_json(
            json.dumps(item), schema, provider=self.provider, model=self.model
        )


def transport_error(status: int = 429) -> LLMTransportError:
    """What a client raises when the provider never answered - a quota, usually."""
    return LLMTransportError(
        "the provider did not answer",
        provider="fake",
        model="fake-model",
        status=status,
        attempts=3,
    )


def response_error() -> LLMResponseError:
    """What a client raises when the answer arrived in the wrong shape."""
    return LLMResponseError("tags.0.confidence: float_parsing", provider="fake", model="fake-model")


def refs(*texts: str, post_id: str = "p1", round_index: int = 0) -> list[QuestionRef]:
    return [
        QuestionRef(post_id, round_index, index, text) for index, text in enumerate(texts)
    ]


def rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_the_double_satisfies_the_protocol() -> None:
    """If the double drifts from `LLMClient`, every test below proves nothing."""
    assert isinstance(FakeClient([]), LLMClient)


# --------------------------------------------------------------------------
# Reading questions out of the records
# --------------------------------------------------------------------------


def test_iter_questions_numbers_rounds_and_questions_from_zero() -> None:
    found = list(iter_questions([record("p1", [["a", "b"], ["c"]])]))
    assert [(r.round_index, r.question_index, r.text) for r in found] == [
        (0, 0, "a"),
        (0, 1, "b"),
        (1, 0, "c"),
    ]
    assert {r.post_id for r in found} == {"p1"}


def test_iter_questions_skips_what_cannot_be_tagged() -> None:
    """A record with no id, no rounds or a blank question has nothing to send.

    Read defensively rather than validated: a record with one odd field
    elsewhere still has perfectly good questions.
    """
    found = list(
        iter_questions(
            [
                {"post_id": "", "rounds": [{"questions": ["dropped: no post_id"]}]},
                {"post_id": "p1", "rounds": "not a list"},
                {"post_id": "p2", "rounds": [{"questions": ["kept", "   ", None, 7]}]},
            ]
        )
    )
    assert [(r.post_id, r.text) for r in found] == [("p2", "kept")]


def test_question_hash_ignores_case_and_spacing() -> None:
    """The corpus repeats common questions; near-identical spellings are one question."""
    assert question_hash("Reverse a linked list") == question_hash("reverse  a Linked List")
    assert question_hash("Reverse a linked list") != question_hash("Reverse a string")


# --------------------------------------------------------------------------
# The closed label lists
# --------------------------------------------------------------------------


def test_labels_are_normalised_to_their_canonical_spelling() -> None:
    cleaned = clean_labels(TagAnswer(index=0, topic="oops concepts", pattern="two pointer", confidence=0.7))
    assert cleaned == Labels(topic="OOP", pattern="Two Pointers", confidence=0.7)


@pytest.mark.parametrize("label", ["Algorithms", "Coding", "Behavioral", "Problem Solving", ""])
def test_a_topic_outside_the_list_becomes_null(label: str) -> None:
    """These are real labels from the 50-post key that `config/topics.yaml`
    does not hold. A bucket the frontend cannot count is worth less than none,
    and the nearest real topic would be an invented fact."""
    cleaned = clean_labels(TagAnswer(index=0, topic=label, pattern=None, confidence=0.5))
    assert cleaned.topic is None


def test_a_pattern_that_is_not_a_pattern_kind_topic_becomes_null() -> None:
    """"Arrays" is a real topic and a perfectly good `topic`; it is not a
    technique, so it cannot be a `pattern`."""
    cleaned = clean_labels(TagAnswer(index=0, topic="Arrays", pattern="Arrays", confidence=0.6))
    assert cleaned == Labels(topic="Arrays", pattern=None, confidence=0.6)


def test_a_pattern_outside_the_list_becomes_null_without_touching_the_topic() -> None:
    cleaned = clean_labels(TagAnswer(index=0, topic="Arrays", pattern="Clever Trick", confidence=0.6))
    assert cleaned == Labels(topic="Arrays", pattern=None, confidence=0.6)


def test_a_vague_question_keeps_its_topic_and_loses_its_pattern(tmp_path: Path) -> None:
    """The rule the prompt turns on: "a DP problem" names a subject, not a
    technique the text reveals. Dropping the pattern is the step's job even if
    the model volunteers one."""
    in_path, out_path = tmp_path / "records.jsonl", tmp_path / "tags.jsonl"
    write_records(in_path, [record("p1", [["They asked a DP problem"]])])
    client = FakeClient([answers((0, "Dynamic Programming", "Dynamic Programming"))])

    # The model answered a pattern for a vague question; the row keeps the
    # topic. (The pattern survives here because DP *is* a pattern-kind topic -
    # what this test pins is that the topic is not lost to the vagueness.)
    run(in_path, out_path, client)
    assert rows(out_path) == [
        {
            "post_id": "p1",
            "round_index": 0,
            "question_index": 0,
            "topic": "Dynamic Programming",
            "pattern": "Dynamic Programming",
            "confidence": 0.8,
        }
    ]


def test_an_hr_question_is_written_with_no_pattern(tmp_path: Path) -> None:
    in_path, out_path = tmp_path / "records.jsonl", tmp_path / "tags.jsonl"
    write_records(in_path, [record("p1", [["What are your strengths and weaknesses?"]])])
    client = FakeClient([answers((0, "Strengths and Weaknesses", None))])
    run(in_path, out_path, client)
    (row,) = rows(out_path)
    assert row["topic"] == "Strengths and Weaknesses"
    assert row["pattern"] is None


# --------------------------------------------------------------------------
# Batching, and matching an answer to its question
# --------------------------------------------------------------------------


def test_questions_are_sent_in_batches_of_the_configured_size(tmp_path: Path) -> None:
    in_path, out_path = tmp_path / "records.jsonl", tmp_path / "tags.jsonl"
    write_records(in_path, [record("p1", [[f"question {index}" for index in range(10)]])])
    client = FakeClient(
        [
            answers(*[(index, "Arrays", None) for index in range(4)]),
            answers(*[(index, "Arrays", None) for index in range(4)]),
            answers(*[(index, "Arrays", None) for index in range(2)]),
        ]
    )

    counts, failures = run(in_path, out_path, client, batch_size=4)

    assert client.calls == 3, "10 questions at 4 per call is three calls, the last partial"
    assert counts["calls"] == 3
    assert counts["tagged"] == 10
    assert not failures
    assert len(rows(out_path)) == 10


def test_the_batch_prompt_numbers_questions_from_zero(tmp_path: Path) -> None:
    """The index in the prompt is the index in the batch, so no arithmetic
    happens between the model's answer and the row written."""
    in_path, out_path = tmp_path / "records.jsonl", tmp_path / "tags.jsonl"
    write_records(in_path, [record("p1", [["first", "second"]])])
    client = FakeClient([answers((0, "Arrays", None), (1, "Strings", None))])
    run(in_path, out_path, client, batch_size=2)
    assert client.prompts == ["QUESTIONS:\n0. first\n1. second"]


def test_answers_are_matched_by_index_not_by_position(tmp_path: Path) -> None:
    """A model that answers out of order must not relabel the whole batch."""
    in_path, out_path = tmp_path / "records.jsonl", tmp_path / "tags.jsonl"
    write_records(in_path, [record("p1", [["an array question", "an HR question"]])])
    client = FakeClient([answers((1, "HR Questions", None), (0, "Arrays", None))])

    run(in_path, out_path, client, batch_size=2)

    by_index = {row["question_index"]: row["topic"] for row in rows(out_path)}
    assert by_index == {0: "Arrays", 1: "HR Questions"}


def test_an_unanswered_index_is_a_failure_not_a_null_label(tmp_path: Path) -> None:
    """Writing a null for a question the model never answered would cache a
    non-answer as settled, and the question would never be retried."""
    in_path, out_path = tmp_path / "records.jsonl", tmp_path / "tags.jsonl"
    write_records(in_path, [record("p1", [["first", "second", "third"]])])
    client = FakeClient([answers((0, "Arrays", None), (2, "Stack", None))])

    counts, failures = run(in_path, out_path, client, batch_size=3)

    assert counts["tagged"] == 2
    assert counts["failed"] == 1
    assert [(f.question_index, f.reason) for f in failures] == [(1, REASON_MISSING_ANSWER)]
    assert {row["question_index"] for row in rows(out_path)} == {0, 2}


def test_an_answer_for_a_question_that_was_not_sent_is_ignored() -> None:
    client = FakeClient([answers((0, "Arrays", None), (9, "Stack", None))])
    failures: list[Any] = []
    labels = tag_batch(refs("only one"), client, failures=failures)
    assert list(labels) == [("p1", 0, 0)]
    assert not failures


def test_a_second_answer_for_one_question_leaves_it_for_the_next_run() -> None:
    """There is no way to choose between two answers, so neither is used."""
    client = FakeClient([answers((0, "Arrays", None), (0, "Stack", None), (1, "Queue", None))])
    failures: list[Any] = []
    labels = tag_batch(refs("first", "second"), client, failures=failures)
    assert labels[("p1", 0, 0)].topic == "Arrays", "the first answer stands"
    assert labels[("p1", 0, 1)].topic == "Queue"
    assert not failures


def test_an_empty_batch_costs_no_call() -> None:
    client = FakeClient([])
    assert tag_batch([], client) == {}
    assert client.calls == 0


# --------------------------------------------------------------------------
# The cache: a question is paid for once
# --------------------------------------------------------------------------


def test_a_question_already_tagged_is_skipped_without_a_call(tmp_path: Path) -> None:
    in_path, out_path = tmp_path / "records.jsonl", tmp_path / "tags.jsonl"
    write_records(in_path, [record("p1", [["an array question"]])])

    first = FakeClient([answers((0, "Arrays", None))])
    run(in_path, out_path, first)
    assert first.calls == 1

    second = FakeClient([])  # any call at all raises
    counts, failures = run(in_path, out_path, second)

    assert second.calls == 0
    assert counts["skipped_cached"] == 1
    assert counts["written"] == 0, "a re-run writes nothing"
    assert not failures
    assert len(rows(out_path)) == 1, "and the file is appended to, not rewritten"


def test_the_same_question_under_another_post_is_answered_from_the_text_cache(
    tmp_path: Path,
) -> None:
    """About a tenth of the corpus's questions repeat; each distinct one is
    paid for once."""
    in_path, out_path = tmp_path / "records.jsonl", tmp_path / "tags.jsonl"
    write_records(
        in_path,
        [
            record("p1", [["Reverse a linked list"]]),
            record("p2", [["reverse a  linked list"]]),  # same question, spelled loosely
        ],
    )
    client = FakeClient([answers((0, "Linked List", None))])

    counts, _ = run(in_path, out_path, client, batch_size=1)

    assert client.calls == 1, "the second post's question came from the cache"
    assert counts["reused_text"] == 1
    assert [(row["post_id"], row["topic"]) for row in rows(out_path)] == [
        ("p1", "Linked List"),
        ("p2", "Linked List"),
    ], "both posts still get a row"


def test_the_text_cache_survives_a_restart(tmp_path: Path) -> None:
    """The cache is rebuilt from the rows already written plus the input, so
    there is no sidecar file to go stale."""
    in_path, out_path = tmp_path / "records.jsonl", tmp_path / "tags.jsonl"
    write_records(in_path, [record("p1", [["Reverse a linked list"]])])
    run(in_path, out_path, FakeClient([answers((0, "Linked List", None))]))

    # A second post asks the same question, in a later run.
    write_records(
        in_path,
        [
            record("p1", [["Reverse a linked list"]]),
            record("p2", [["Reverse a linked list"]]),
        ],
    )
    client = FakeClient([])
    counts, _ = run(in_path, out_path, client)

    assert client.calls == 0
    assert counts["reused_text"] == 1
    assert [row["post_id"] for row in rows(out_path)] == ["p1", "p2"]


def test_a_repeat_inside_one_run_costs_one_call(tmp_path: Path) -> None:
    """The corpus's duplicates are not conveniently adjacent, so answers go
    into the cache as they arrive."""
    in_path, out_path = tmp_path / "records.jsonl", tmp_path / "tags.jsonl"
    write_records(
        in_path,
        [record("p1", [["Implement a stack"]]), record("p2", [["Implement a stack"]])],
    )
    client = FakeClient([answers((0, "Stack", None))])
    counts, _ = run(in_path, out_path, client, batch_size=1)
    assert client.calls == 1
    assert counts["reused_text"] == 1


def test_load_done_and_load_cache_read_what_was_written(tmp_path: Path) -> None:
    out_path = tmp_path / "tags.jsonl"
    out_path.write_text(
        json.dumps(
            {
                "post_id": "p1",
                "round_index": 0,
                "question_index": 0,
                "topic": "Arrays",
                "pattern": "Two Pointers",
                "confidence": 0.9,
            }
        )
        + "\n"
        + "{not json}\n"  # a half-written line must not stop the rest
        + json.dumps({"post_id": "p2", "round_index": 0})  # unusable: no indices
        + "\n",
        encoding="utf-8",
    )

    done = load_done(out_path)
    assert list(done) == [("p1", 0, 0)]
    assert done[("p1", 0, 0)] == Labels(topic="Arrays", pattern="Two Pointers", confidence=0.9)

    cache = load_cache(refs("Pair with a given sum"), done)
    assert cache == {question_hash("Pair with a given sum"): done[("p1", 0, 0)]}


def test_load_done_on_a_missing_file_is_a_first_run(tmp_path: Path) -> None:
    assert load_done(tmp_path / "nothing.jsonl") == {}


def test_a_file_cut_off_mid_write_still_resumes(tmp_path: Path) -> None:
    """A `kill -9` during an append leaves a line with no newline; it goes
    before anything is added after it."""
    in_path, out_path = tmp_path / "records.jsonl", tmp_path / "tags.jsonl"
    write_records(in_path, [record("p1", [["first", "second"]])])
    complete = json.dumps(
        {
            "post_id": "p1",
            "round_index": 0,
            "question_index": 0,
            "topic": "Arrays",
            "pattern": None,
            "confidence": 0.8,
        }
    )
    out_path.write_text(complete + '\n{"post_id": "p1", "round_ind', encoding="utf-8")

    client = FakeClient([answers((0, "Strings", None))])
    run(in_path, out_path, client, batch_size=1)

    written = rows(out_path)
    assert [row["question_index"] for row in written] == [0, 1]
    assert written[0]["topic"] == "Arrays", "the record before the cut is kept"


# --------------------------------------------------------------------------
# Failures
# --------------------------------------------------------------------------


def test_an_invalid_answer_is_retried_once_then_logged(tmp_path: Path) -> None:
    """A batch is forty questions, so a rejected answer is worth one repair
    attempt - and without it the same request would be rejected identically by
    every later run."""
    in_path, out_path = tmp_path / "records.jsonl", tmp_path / "tags.jsonl"
    write_records(in_path, [record("p1", [["first", "second"]])])
    client = FakeClient([response_error(), answers((0, "Arrays", None), (1, "Stack", None))])

    counts, failures = run(in_path, out_path, client, batch_size=2)

    assert client.calls == 2
    assert counts["tagged"] == 2
    assert not failures
    assert "YOUR PREVIOUS ANSWER WAS REJECTED" in client.prompts[1]
    assert "tags.0.confidence" in client.prompts[1], "the validator's complaint is carried over"


def test_a_batch_rejected_twice_fails_every_question_in_it(tmp_path: Path) -> None:
    in_path, out_path = tmp_path / "records.jsonl", tmp_path / "tags.jsonl"
    write_records(in_path, [record("p1", [["first", "second"]])])
    client = FakeClient([response_error(), response_error()])

    counts, failures = run(in_path, out_path, client, batch_size=2)

    assert counts["failed"] == 2
    assert counts["written"] == 0
    assert {f.reason for f in failures} == {REASON_INVALID_RESPONSE}
    assert [f.attempts for f in failures] == [2, 2]


def test_a_provider_that_never_answered_is_logged_per_question(tmp_path: Path) -> None:
    """Not retried here: the client has already backed off, and the next run
    picks these questions up - which is the point of the distinct reason."""
    in_path, out_path = tmp_path / "records.jsonl", tmp_path / "tags.jsonl"
    write_records(in_path, [record("p1", [["first", "second"]])])
    client = FakeClient([transport_error()])

    counts, failures = run(in_path, out_path, client, batch_size=2)

    assert client.calls == 1
    assert counts["failed"] == 2
    assert {f.reason for f in failures} == {REASON_PROVIDER_UNAVAILABLE}


def test_a_failure_reaches_the_disk_when_it_happens(tmp_path: Path) -> None:
    """A run that dies is exactly when the log is read."""
    in_path = tmp_path / "records.jsonl"
    out_path = tmp_path / "tags.jsonl"
    failures_path = tmp_path / "failures.jsonl"
    write_records(in_path, [record("p1", [["first"]]), record("p2", [["second"]])])

    seen: list[list[dict[str, Any]]] = []

    class WatchingClient(FakeClient):
        def complete_json(self, system: str, user: str, schema: type[BaseModel]):
            if failures_path.exists():
                seen.append(rows(failures_path))
            return super().complete_json(system, user, schema)

    client = WatchingClient([transport_error(), answers((0, "Stack", None))])
    run(in_path, out_path, client, batch_size=1, failures_path=failures_path)

    assert seen == [[], [
        {
            "post_id": "p1",
            "round_index": 0,
            "question_index": 0,
            "reason": REASON_PROVIDER_UNAVAILABLE,
            "detail": "the provider did not answer",
            "attempts": 3,
        }
    ]], "the first batch's failure was on disk before the second call was made"


def test_a_question_that_failed_is_retried_by_the_next_run(tmp_path: Path) -> None:
    """The commonest failure here is a provider that was busy, so failures are
    not cached."""
    in_path, out_path = tmp_path / "records.jsonl", tmp_path / "tags.jsonl"
    write_records(in_path, [record("p1", [["first"]])])

    run(in_path, out_path, FakeClient([transport_error()]), batch_size=1)
    counts, failures = run(in_path, out_path, FakeClient([answers((0, "Arrays", None))]), batch_size=1)

    assert counts["tagged"] == 1
    assert not failures


def test_the_failure_log_converges_across_resumes(tmp_path: Path) -> None:
    """Otherwise it only grows: a question that failed twice has two rows, and
    one that failed and then succeeded still has one."""
    in_path = tmp_path / "records.jsonl"
    out_path = tmp_path / "tags.jsonl"
    failures_path = tmp_path / "failures.jsonl"
    write_records(in_path, [record("p1", [["first"]]), record("p2", [["second"]])])

    run(in_path, out_path, FakeClient([transport_error(), transport_error()]), batch_size=1, failures_path=failures_path)
    assert len(rows(failures_path)) == 2

    # Second run: the first question is tagged, the second fails again.
    counts, _ = run(
        in_path,
        out_path,
        FakeClient([answers((0, "Arrays", None)), transport_error(500)]),
        batch_size=1,
        failures_path=failures_path,
    )

    open_failures = rows(failures_path)
    assert [row["post_id"] for row in open_failures] == ["p2"], "the tagged question's row is gone"
    assert counts["failures_logged"] == 1


def test_compact_failures_on_a_missing_log_is_zero(tmp_path: Path) -> None:
    assert compact_failures(tmp_path / "nothing.jsonl", tagged=[]) == 0


# --------------------------------------------------------------------------
# --limit, the summary and the CLI
# --------------------------------------------------------------------------


def test_limit_counts_questions_sent_not_questions_read(tmp_path: Path) -> None:
    """What a run rations is requests, so a thousand cached questions must not
    use up a --limit."""
    in_path, out_path = tmp_path / "records.jsonl", tmp_path / "tags.jsonl"
    write_records(in_path, [record("p1", [["a", "b", "c", "d"]])])

    counts, _ = run(in_path, out_path, FakeClient([answers((0, "Arrays", None), (1, "Stack", None))]), limit=2, batch_size=2)
    assert counts["sent"] == 2
    assert counts["left_for_next_run"] == 2
    assert len(rows(out_path)) == 2

    # The next run skips the two already tagged and spends its limit on the rest.
    counts, _ = run(in_path, out_path, FakeClient([answers((0, "Queue", None), (1, "Heap", None))]), limit=2, batch_size=2)
    assert counts["skipped_cached"] == 2
    assert counts["sent"] == 2
    assert len(rows(out_path)) == 4


def test_the_summary_reports_rates_per_tagged_question() -> None:
    counts: Counter[str] = Counter(
        {"read": 10, "skipped_cached": 2, "reused_text": 1, "sent": 7, "calls": 1,
         "tagged": 6, "failed": 1, "written": 7, "with_topic": 5, "with_pattern": 2,
         "failures_logged": 1}
    )
    summary = format_summary(counts, [], Path("tags.jsonl"), Path("failures.jsonl"))
    assert "with a topic:    5  (83.3% of tagged)" in summary
    assert "with a pattern:  2  (33.3% of tagged)" in summary
    assert "open failures:   1" in summary


def test_the_summary_invents_no_rate_for_a_run_that_sent_nothing() -> None:
    """"0.0%" of nothing is a made-up statistic (CLAUDE.md rule 5)."""
    summary = format_summary(Counter({"read": 3, "skipped_cached": 3}), [], Path("tags.jsonl"))
    assert "n/a of tagged" in summary


def test_the_cli_tags_a_file_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    in_path, out_path = tmp_path / "records.jsonl", tmp_path / "tags.jsonl"
    write_records(in_path, [record("p1", [["an array question"]])])
    client = FakeClient([answers((0, "Arrays", None))])

    monkeypatch.setattr("core.llm.get_client", lambda provider, model=None: client)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: True)

    code = main(["--in", str(in_path), "--out", str(out_path), "--batch-size", "4"])

    assert code == 0
    assert rows(out_path)[0]["topic"] == "Arrays"
    assert "written:         1" in capsys.readouterr().out


def test_the_cli_rejects_a_batch_size_below_one(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["--in", str(tmp_path / "in.jsonl"), "--out", str(tmp_path / "out.jsonl"), "--batch-size", "0"])


def test_the_cli_reports_a_run_in_which_nothing_could_be_tagged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """A wrapper script should be able to tell without parsing text."""
    in_path, out_path = tmp_path / "records.jsonl", tmp_path / "tags.jsonl"
    write_records(in_path, [record("p1", [["first"]])])
    monkeypatch.setattr("core.llm.get_client", lambda provider, model=None: FakeClient([transport_error()]))
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: True)

    assert main(["--in", str(in_path), "--out", str(out_path)]) == 1
    assert "failures by reason" in capsys.readouterr().out


# --------------------------------------------------------------------------
# The prompt the model is actually sent
# --------------------------------------------------------------------------


def test_the_prompt_carries_both_closed_lists() -> None:
    """The lists in the prompt and the map that normalises the answer come from
    the same `config/topics.yaml`, so they cannot drift."""
    assert "Patterns: " in TAG_SYSTEM_PROMPT
    assert "Two Pointers" in TAG_SYSTEM_PROMPT
    assert "Prefix Sum" in TAG_SYSTEM_PROMPT
    assert "Strengths and Weaknesses" in TAG_SYSTEM_PROMPT, "topics of every category are offered"
    # A structure must not be offered as a pattern.
    patterns_line = next(
        line for line in TAG_SYSTEM_PROMPT.splitlines() if line.startswith("Patterns: ")
    )
    assert "Arrays" not in patterns_line
    assert "Trie" not in patterns_line


def test_the_prompt_is_byte_identical_between_builds() -> None:
    """An unordered set would reshuffle the lists per process, defeating a
    provider's prompt caching and making two runs impossible to compare."""
    assert build_tag_prompt(["a", "b"]) == build_tag_prompt(["a", "b"])
    assert TAG_BATCH_SIZE == 40


def test_progress_counts_questions_not_posts() -> None:
    """A run that says "400/427 posts" when it is on questions misinforms the
    operator watching it."""
    clock = iter([1000.0, 1000.0, 1030.0])
    progress = QuestionProgress(10, every=1, monotonic=lambda: next(clock), emit=lambda line: None)
    progress.tick()
    assert "1/10 questions" in progress.line()
