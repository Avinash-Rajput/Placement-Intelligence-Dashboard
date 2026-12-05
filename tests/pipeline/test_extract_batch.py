"""Tests for the batch half of the extraction step: cache, failure log, progress.

No test reaches a provider and no test sleeps (CLAUDE.md: no network in
tests; a run paced at ten requests a minute cannot be waited out). The clock
`Progress` reads is injected, and the client is a double.

What these tests defend is one promise: **a run can be stopped at any moment
and started again without paying twice.** That promise is made of parts that
each fail quietly if broken, so each gets its own case:

* a post with a record is skipped, and the record was appended rather than
  the file rewritten - the usual way a "resume" feature turns out to have
  silently re-extracted everything is a writer left in truncating mode;
* a post that *failed* is not skipped, because the commonest failure here is
  a provider that was busy;
* a file cut off mid-write still resumes, losing the half-written record and
  nothing before it;
* a failure reaches the disk when it happens, not when the run ends, since a
  run that dies is exactly when the log is read;
* the failure log converges across resumes instead of growing - one current
  row per post that is still missing.

The double in here deliberately re-validates every scripted answer through
the real `core.llm.base.validate_json`, for the same reason the single-post
tests do: `extract_one` is written against the guarantee that a client hands
back data that has already been through `ExtractionResult`.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from core.llm import LLMClient, LLMResponseError, LLMTransportError
from core.llm.base import validate_json
from pipeline.extract import (
    MAX_CONSECUTIVE_PROVIDER_FAILURES,
    PROGRESS_EVERY,
    REASON_INVALID_POST,
    REASON_INVALID_RESPONSE,
    REASON_PROVIDER_UNAVAILABLE,
    ExtractionFailure,
    Progress,
    _drop_partial_last_line,
    compact_failures,
    count_pending,
    format_duration,
    format_summary,
    load_done_ids,
    main,
    run,
)

# --------------------------------------------------------------------------
# Doubles and fixtures
# --------------------------------------------------------------------------

POST: dict[str, Any] = {
    "post_id": "abc123",
    "source": "geeksforgeeks",
    "url": "https://www.geeksforgeeks.org/interview-experiences/tcs-interview-experience-1/",
    "title": "TCS Interview Experience for System Engineer",
    "text": "I applied to Tata Consultancy Services. Round 1 was an aptitude test.",
    "published_at": "2023-10-09",
    "updated_at": "2023-10-09",
    "scraped_at": "2026-12-01T00:36:29",
    "word_count": 12,
}


def answer(**overrides: Any) -> dict[str, Any]:
    """A plausible model answer about `POST`, with fields overridden per test."""
    data: dict[str, Any] = {
        "is_interview_experience": True,
        "company": "Tata Consultancy Services",
        "role": "System Engineer",
        "year": 2023,
        "experience_level": "fresher",
        "rounds": [
            {
                "name": "Round 1",
                "type": "aptitude",
                "topics": ["Aptitude"],
                "questions": ["Reverse a linked list in groups of k"],
                "difficulty": "medium",
            }
        ],
        "overall_difficulty": None,
        "outcome": "selected",
        "skills_mentioned": ["React"],
        "ctc_lpa": 3.36,
        "ctc_text": "3.36 LPA",
        "location": "Pune",
        "confidence": 0.8,
    }
    data.update(overrides)
    return data


class FakeClient:
    """An `LLMClient` that answers from a script, recording how often it was asked.

    A copy of the double in `test_extract.py` rather than an import of it:
    `tests/pipeline` is not a package, and a test that reaches into another
    test module for its fixtures breaks when either is run alone.
    """

    provider = "fake"
    model = "fake-model"

    def __init__(self, script: Sequence[dict[str, Any] | BaseException]) -> None:
        self._script = list(script)
        self.calls = 0

    def complete_json(
        self, system: str, user: str, schema: type[BaseModel]
    ) -> dict[str, Any]:
        self.calls += 1
        if not self._script:
            raise AssertionError("the client was called more times than the test scripted")
        item = self._script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return validate_json(
            json.dumps(item), schema, provider=self.provider, model=self.model
        )


class FakeClock:
    """A monotonic clock a test drives by hand, so no test waits for a run."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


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
    return LLMResponseError(
        "rounds.0.type: enum", provider="fake", model="fake-model"
    )


def write_posts(path: Path, post_ids: Sequence[str]) -> None:
    """Write an input file of `post_ids`, all otherwise identical."""
    path.write_text(
        "\n".join(json.dumps({**POST, "post_id": post_id}) for post_id in post_ids) + "\n",
        encoding="utf-8",
    )


def rows(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file written by the step under test."""
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_the_double_satisfies_the_protocol() -> None:
    """If the double drifts from `LLMClient`, every test below proves nothing."""
    assert isinstance(FakeClient([]), LLMClient)


# --------------------------------------------------------------------------
# The cache: a post with a record is never paid for twice
# --------------------------------------------------------------------------


def test_load_done_ids_reads_the_output_file(tmp_path: Path) -> None:
    out_path = tmp_path / "records.jsonl"
    out_path.write_text(
        '{"post_id": "a"}\n{"post_id": "b"}\n', encoding="utf-8"
    )

    assert load_done_ids(out_path) == {"a", "b"}


def test_load_done_ids_on_a_first_run_is_empty(tmp_path: Path) -> None:
    """A missing output file means nothing has been extracted, not an error."""
    assert load_done_ids(tmp_path / "nothing.jsonl") == set()


def test_load_done_ids_ignores_rows_that_cannot_identify_themselves(tmp_path: Path) -> None:
    """Re-extracting is the safe direction: an unidentifiable row caches nothing."""
    out_path = tmp_path / "records.jsonl"
    out_path.write_text(
        '{"post_id": "a"}\n{"post_id": null}\n{"company": "TCS"}\n{"post_id": ""}\n',
        encoding="utf-8",
    )

    assert load_done_ids(out_path) == {"a"}


def test_a_second_run_over_the_same_input_calls_the_provider_not_once(tmp_path: Path) -> None:
    in_path = tmp_path / "posts.jsonl"
    out_path = tmp_path / "records.jsonl"
    write_posts(in_path, ["p0", "p1", "p2"])
    run(in_path, out_path, FakeClient([answer(), answer(), answer()]))
    first = out_path.read_text(encoding="utf-8")

    second_client = FakeClient([])
    counts, failures = run(in_path, out_path, second_client)

    assert second_client.calls == 0
    assert counts["skipped_cached"] == 3
    assert counts["attempted"] == 0
    assert counts["written"] == 0
    assert failures == []
    # Idempotent by skipping, not by rewriting: the file is byte-identical.
    assert out_path.read_text(encoding="utf-8") == first


def test_a_stopped_run_resumes_where_it_left_off(tmp_path: Path) -> None:
    """The point of the whole exercise: an interrupted run costs only what is left."""
    in_path = tmp_path / "posts.jsonl"
    out_path = tmp_path / "records.jsonl"
    write_posts(in_path, ["p0", "p1", "p2", "p3", "p4"])
    # What a run that died after two posts leaves behind.
    out_path.write_text('{"post_id": "p0"}\n{"post_id": "p1"}\n', encoding="utf-8")
    client = FakeClient([answer(), answer(), answer()])

    counts, _ = run(in_path, out_path, client)

    assert client.calls == 3
    assert counts["read"] == 5
    assert counts["skipped_cached"] == 2
    assert counts["attempted"] == 3
    assert counts["written"] == 3
    # Appended, not rewritten: the two records from the first run are still there.
    assert [row["post_id"] for row in rows(out_path)] == ["p0", "p1", "p2", "p3", "p4"]


def test_the_limit_counts_posts_that_are_not_cached(tmp_path: Path) -> None:
    """`--limit` rations requests, so skipping a cached post must not use one up."""
    in_path = tmp_path / "posts.jsonl"
    out_path = tmp_path / "records.jsonl"
    write_posts(in_path, ["p0", "p1", "p2", "p3", "p4"])
    out_path.write_text('{"post_id": "p0"}\n{"post_id": "p1"}\n', encoding="utf-8")
    client = FakeClient([answer()])

    counts, _ = run(in_path, out_path, client, limit=1)

    assert client.calls == 1
    assert counts["attempted"] == 1
    assert counts["skipped_cached"] == 2
    assert [row["post_id"] for row in rows(out_path)] == ["p0", "p1", "p2"]


def test_a_post_that_is_not_an_interview_experience_is_still_cached(tmp_path: Path) -> None:
    """It has a record, so it has been paid for; a resume must not ask again."""
    in_path = tmp_path / "posts.jsonl"
    out_path = tmp_path / "records.jsonl"
    write_posts(in_path, ["p0"])
    run(in_path, out_path, FakeClient([answer(is_interview_experience=False, rounds=[])]))

    counts, _ = run(in_path, out_path, FakeClient([]))

    assert counts["skipped_cached"] == 1


def test_a_failed_post_is_retried_by_the_next_run(tmp_path: Path) -> None:
    """Failures are not cached: the usual cause is a provider that was busy."""
    in_path = tmp_path / "posts.jsonl"
    out_path = tmp_path / "records.jsonl"
    write_posts(in_path, ["p0"])
    first_counts, _ = run(in_path, out_path, FakeClient([transport_error()]))
    assert first_counts["failed"] == 1

    second_client = FakeClient([answer()])
    counts, failures = run(in_path, out_path, second_client)

    assert second_client.calls == 1
    assert counts["extracted"] == 1
    assert failures == []
    assert [row["post_id"] for row in rows(out_path)] == ["p0"]


def test_count_pending_excludes_the_cache(tmp_path: Path) -> None:
    in_path = tmp_path / "posts.jsonl"
    write_posts(in_path, ["p0", "p1", "p2"])

    assert count_pending(in_path, {"p0"}) == 2
    assert count_pending(in_path, set()) == 3


# --------------------------------------------------------------------------
# A run that was killed mid-write
# --------------------------------------------------------------------------


def test_a_record_cut_off_mid_write_is_dropped_and_re_extracted(tmp_path: Path) -> None:
    in_path = tmp_path / "posts.jsonl"
    out_path = tmp_path / "records.jsonl"
    write_posts(in_path, ["p0", "p1"])
    # A record whose write did not finish: no trailing newline.
    out_path.write_text('{"post_id": "p0"}\n{"post_id": "p1", "comp', encoding="utf-8")
    client = FakeClient([answer()])

    counts, _ = run(in_path, out_path, client)

    assert counts["skipped_cached"] == 1  # p0 survived the crash
    assert counts["attempted"] == 1  # p1 did not, so it is extracted again
    written = rows(out_path)  # every line parses, i.e. the broken one is gone
    assert [row["post_id"] for row in written] == ["p0", "p1"]


def test_a_file_that_is_one_partial_line_becomes_empty(tmp_path: Path) -> None:
    path = tmp_path / "records.jsonl"
    path.write_text('{"post_id": "p0", "com', encoding="utf-8")

    assert _drop_partial_last_line(path) is True
    assert path.read_text(encoding="utf-8") == ""


def test_a_complete_file_is_left_exactly_as_it_was(tmp_path: Path) -> None:
    path = tmp_path / "records.jsonl"
    path.write_text('{"post_id": "p0"}\n', encoding="utf-8")

    assert _drop_partial_last_line(path) is False
    assert path.read_text(encoding="utf-8") == '{"post_id": "p0"}\n'


def test_a_missing_or_empty_file_needs_no_repair(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")

    assert _drop_partial_last_line(tmp_path / "missing.jsonl") is False
    assert _drop_partial_last_line(empty) is False


# --------------------------------------------------------------------------
# The failure log
# --------------------------------------------------------------------------


def test_failures_are_logged_beside_the_records_with_a_reason(tmp_path: Path) -> None:
    in_path = tmp_path / "posts.jsonl"
    out_path = tmp_path / "records.jsonl"
    in_path.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {**POST, "post_id": "p0"},
                {**POST, "post_id": "p1"},
                {"post_id": "p2"},  # unusable row: never reaches the model
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    client = FakeClient([answer(), transport_error()])

    counts, failures = run(in_path, out_path, client)

    log_path = tmp_path / "failures.jsonl"
    logged = rows(log_path)
    assert {row["post_id"]: row["reason"] for row in logged} == {
        "p1": REASON_PROVIDER_UNAVAILABLE,
        "p2": REASON_INVALID_POST,
    }
    assert all(row["detail"] for row in logged)
    assert counts["failed"] == 2
    assert counts["failures_logged"] == 2
    assert [f.reason for f in failures] == [REASON_PROVIDER_UNAVAILABLE, REASON_INVALID_POST]


def test_the_failure_log_path_can_be_chosen(tmp_path: Path) -> None:
    in_path = tmp_path / "posts.jsonl"
    write_posts(in_path, ["p0"])
    chosen = tmp_path / "logs" / "problems.jsonl"

    run(in_path, tmp_path / "records.jsonl", FakeClient([transport_error()]), failures_path=chosen)

    assert [row["post_id"] for row in rows(chosen)] == ["p0"]
    assert not (tmp_path / "failures.jsonl").exists()


def test_a_failure_is_on_disk_before_the_next_post_is_asked_about(tmp_path: Path) -> None:
    """A run that dies has to leave its failures behind - that is when they are read."""
    in_path = tmp_path / "posts.jsonl"
    write_posts(in_path, ["p0", "p1"])
    # The second post raises something `extract_one` does not catch, so the
    # run dies with p0's failure written but no chance to compact anything.
    client = FakeClient([transport_error(), RuntimeError("the process was killed")])

    with pytest.raises(RuntimeError):
        run(in_path, tmp_path / "records.jsonl", client)

    assert [row["post_id"] for row in rows(tmp_path / "failures.jsonl")] == ["p0"]


def test_a_record_is_on_disk_before_the_next_post_is_asked_about(tmp_path: Path) -> None:
    in_path = tmp_path / "posts.jsonl"
    out_path = tmp_path / "records.jsonl"
    write_posts(in_path, ["p0", "p1"])
    client = FakeClient([answer(), RuntimeError("the process was killed")])

    with pytest.raises(RuntimeError):
        run(in_path, out_path, client)

    assert [row["post_id"] for row in rows(out_path)] == ["p0"]


def test_the_log_keeps_one_current_row_per_post_across_resumes(tmp_path: Path) -> None:
    """Across runs the log must converge on "what is still missing", not grow."""
    in_path = tmp_path / "posts.jsonl"
    out_path = tmp_path / "records.jsonl"
    write_posts(in_path, ["p0", "p1"])
    run(in_path, out_path, FakeClient([transport_error(), transport_error()]))

    # p0 succeeds this time; p1 fails again, differently.
    counts, _ = run(in_path, out_path, FakeClient([answer(), response_error(), response_error()]))

    logged = rows(tmp_path / "failures.jsonl")
    assert [row["post_id"] for row in logged] == ["p1"]
    assert logged[0]["reason"] == REASON_INVALID_RESPONSE
    assert counts["failures_logged"] == 1


def test_compact_failures_drops_posts_that_have_since_succeeded(tmp_path: Path) -> None:
    path = tmp_path / "failures.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {"post_id": "a", "reason": REASON_PROVIDER_UNAVAILABLE, "detail": "d", "attempts": 3},
                {"post_id": "b", "reason": REASON_PROVIDER_UNAVAILABLE, "detail": "d", "attempts": 3},
                {"post_id": "a", "reason": REASON_INVALID_RESPONSE, "detail": "d", "attempts": 2},
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    kept = compact_failures(path, succeeded={"b"})

    assert kept == 1
    assert rows(path) == [
        {"post_id": "a", "reason": REASON_INVALID_RESPONSE, "detail": "d", "attempts": 2}
    ]


def test_compact_failures_on_a_run_with_no_failures_writes_nothing(tmp_path: Path) -> None:
    assert compact_failures(tmp_path / "missing.jsonl", succeeded=set()) == 0


def test_the_log_carries_no_post_text(tmp_path: Path) -> None:
    """Rule 6: this log is committed into issues, and the same path later sees resumes."""
    in_path = tmp_path / "posts.jsonl"
    write_posts(in_path, ["p0"])

    run(in_path, tmp_path / "records.jsonl", FakeClient([response_error(), response_error()]))

    text = (tmp_path / "failures.jsonl").read_text(encoding="utf-8")
    assert POST["text"] not in text
    assert POST["title"] not in text


# --------------------------------------------------------------------------
# Progress and ETA
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0, "0s"), (9.6, "9s"), (59, "59s"), (60, "1m 00s"), (3599, "59m 59s"), (3600, "1h 00m"), (9683, "2h 41m")],
)
def test_durations_read_the_way_someone_watching_a_run_reads_them(
    seconds: float, expected: str
) -> None:
    assert format_duration(seconds) == expected


def test_progress_reports_every_fiftieth_post_with_an_eta() -> None:
    clock = FakeClock()
    lines: list[str] = []
    progress = Progress(100, every=50, emit=lines.append, monotonic=clock)

    for _ in range(50):
        clock.advance(2.0)
        progress.tick()

    # Half done in 100 seconds, so the second half should take 100 more.
    assert lines == ["50/100 posts  elapsed 1m 40s  eta 1m 40s"]


def test_progress_does_not_pretend_to_know_the_eta_of_a_finished_run() -> None:
    clock = FakeClock()
    lines: list[str] = []
    progress = Progress(50, every=50, emit=lines.append, monotonic=clock)

    for _ in range(50):
        clock.advance(1.0)
        progress.tick()

    assert lines == ["50/50 posts  elapsed 50s  eta unknown"]


def test_progress_counts_only_what_it_was_ticked_for() -> None:
    progress = Progress(10, every=50, monotonic=FakeClock())

    progress.tick()
    progress.tick()

    assert progress.done == 2


def test_a_run_reports_progress_to_the_caller_s_sink(tmp_path: Path) -> None:
    """The CLI prints these lines; `run` must not decide that for a library caller."""
    in_path = tmp_path / "posts.jsonl"
    write_posts(in_path, [f"p{i}" for i in range(PROGRESS_EVERY)])
    lines: list[str] = []

    run(
        in_path,
        tmp_path / "records.jsonl",
        FakeClient([answer()] * PROGRESS_EVERY),
        progress_emit=lines.append,
    )

    assert len(lines) == 1
    assert lines[0].startswith(f"{PROGRESS_EVERY}/{PROGRESS_EVERY} posts")


def test_cached_posts_do_not_move_the_progress_count(tmp_path: Path) -> None:
    """An ETA built from how long a call takes must not be diluted by free skips."""
    in_path = tmp_path / "posts.jsonl"
    out_path = tmp_path / "records.jsonl"
    total = PROGRESS_EVERY + 2
    write_posts(in_path, [f"p{i}" for i in range(total)])
    out_path.write_text(
        "".join(json.dumps({"post_id": f"p{i}"}) + "\n" for i in range(2)), encoding="utf-8"
    )
    lines: list[str] = []

    run(
        in_path,
        out_path,
        FakeClient([answer()] * PROGRESS_EVERY),
        progress_emit=lines.append,
    )

    # Fifty posts were attempted out of fifty pending, not out of fifty-two.
    assert lines == [lines[0]]
    assert lines[0].startswith(f"{PROGRESS_EVERY}/{PROGRESS_EVERY} posts")


# --------------------------------------------------------------------------
# Stopping when the quota is gone
# --------------------------------------------------------------------------


def test_a_provider_that_has_stopped_answering_ends_the_run(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """An exhausted daily quota fails every remaining post identically; stop instead."""
    in_path = tmp_path / "posts.jsonl"
    out_path = tmp_path / "records.jsonl"
    write_posts(in_path, [f"p{i}" for i in range(100)])
    client = FakeClient([transport_error()] * 100)

    with caplog.at_level(logging.ERROR):
        counts, failures = run(in_path, out_path, client)

    assert client.calls == MAX_CONSECUTIVE_PROVIDER_FAILURES
    assert counts["attempted"] == MAX_CONSECUTIVE_PROVIDER_FAILURES
    assert counts["stopped_early"] == 1
    assert len(failures) == MAX_CONSECUTIVE_PROVIDER_FAILURES
    assert "stopping" in caplog.text
    # And the run that follows picks up all 100 posts, having cached none.
    assert load_done_ids(out_path) == set()


def test_posts_that_simply_fail_do_not_end_the_run(tmp_path: Path) -> None:
    """Only the provider going silent is a run-ending condition."""
    in_path = tmp_path / "posts.jsonl"
    count = MAX_CONSECUTIVE_PROVIDER_FAILURES + 2
    write_posts(in_path, [f"p{i}" for i in range(count)])
    # Every post's answer is rejected twice: a bad prompt, not a dead quota.
    client = FakeClient([response_error()] * (2 * count))

    counts, _ = run(in_path, tmp_path / "records.jsonl", client)

    assert counts["attempted"] == count
    assert counts["failed"] == count
    assert not counts["stopped_early"]


def test_a_success_in_between_resets_the_patience(tmp_path: Path) -> None:
    """A provider having a bad minute is what the client's own backoff is for."""
    in_path = tmp_path / "posts.jsonl"
    half = MAX_CONSECUTIVE_PROVIDER_FAILURES - 1
    write_posts(in_path, [f"p{i}" for i in range(2 * half + 1)])
    client = FakeClient([*[transport_error()] * half, answer(), *[transport_error()] * half])

    counts, _ = run(in_path, tmp_path / "records.jsonl", client)

    assert counts["attempted"] == 2 * half + 1
    assert counts["extracted"] == 1
    assert not counts["stopped_early"]


# --------------------------------------------------------------------------
# The summary
# --------------------------------------------------------------------------


def test_the_summary_reports_the_two_rates_the_issue_asks_for(tmp_path: Path) -> None:
    counts = Counter(
        read=12, skipped_cached=2, attempted=10, extracted=6, not_experience=2, failed=2, written=8
    )

    summary = format_summary(counts, [], tmp_path / "records.jsonl")

    assert "success rate:    80.0% of attempted posts" in summary
    assert "not experience:  25.0% of extractions" in summary
    assert "cached:          2 skipped (already extracted)" in summary
    assert "attempted:       10" in summary


def test_the_summary_invents_no_rate_for_a_run_that_attempted_nothing(tmp_path: Path) -> None:
    """Rule 5: a fully cached run has no success rate, and 0% or 100% would be a lie."""
    summary = format_summary(Counter(read=3, skipped_cached=3), [], tmp_path / "records.jsonl")

    assert "success rate:    n/a of attempted posts" in summary
    assert "not experience:  n/a of extractions" in summary


def test_the_summary_points_at_the_failure_log(tmp_path: Path) -> None:
    failures = [ExtractionFailure(post_id="a", reason=REASON_PROVIDER_UNAVAILABLE, detail="d")]
    log_path = tmp_path / "failures.jsonl"

    summary = format_summary(Counter(failures_logged=1), failures, tmp_path / "records.jsonl", log_path)

    assert f"{REASON_PROVIDER_UNAVAILABLE:<22} 1" in summary
    assert f"open failures:   1  -> {log_path}" in summary


def test_the_summary_says_when_a_run_was_cut_short(tmp_path: Path) -> None:
    summary = format_summary(Counter(stopped_early=1), [], tmp_path / "records.jsonl")

    assert "STOPPED EARLY" in summary


# --------------------------------------------------------------------------
# The CLI
# --------------------------------------------------------------------------


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make `main` runnable without a key, a `.env` or a provider."""
    import core.llm
    import dotenv

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    monkeypatch.setattr(core.llm, "get_client", lambda provider, model=None: FakeClient([answer()] * 50))


def test_the_cli_extracts_and_prints_a_summary(
    tmp_path: Path, cli: None, capsys: pytest.CaptureFixture[str]
) -> None:
    in_path = tmp_path / "posts.jsonl"
    out_path = tmp_path / "records.jsonl"
    write_posts(in_path, ["p0", "p1"])

    code = main(["--in", str(in_path), "--out", str(out_path), "--limit", "1"])

    assert code == 0
    printed = capsys.readouterr().out
    assert "success rate:    100.0% of attempted posts" in printed
    assert str(tmp_path / "failures.jsonl") in printed
    assert [row["post_id"] for row in rows(out_path)] == ["p0"]


def test_the_cli_fails_when_the_run_was_cut_short(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A wrapper script has to be able to tell without parsing the summary."""
    import core.llm
    import dotenv

    in_path = tmp_path / "posts.jsonl"
    write_posts(in_path, [f"p{i}" for i in range(MAX_CONSECUTIVE_PROVIDER_FAILURES)])
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    monkeypatch.setattr(
        core.llm,
        "get_client",
        lambda provider, model=None: FakeClient(
            [transport_error()] * MAX_CONSECUTIVE_PROVIDER_FAILURES
        ),
    )

    code = main(["--in", str(in_path), "--out", str(tmp_path / "records.jsonl")])

    assert code == 1
    assert "STOPPED EARLY" in capsys.readouterr().out
