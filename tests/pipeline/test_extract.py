"""Tests for the single-post extraction step.

No test reaches a provider (CLAUDE.md: no network in tests). The double below
is a `FakeClient` that answers from a scripted list, and it validates each
scripted answer through the *real* `core.llm.base.validate_json` before
handing it over. That matters more than it looks: `extract_one` is written
against the guarantee that a client returns data which has already been
through `ExtractionResult`, and a fake that skipped that step would let these
tests pass while production received a shape the code never handles.

The cases are grouped by what they are defending:

* the three year provenances stay distinguishable, because a year taken from
  a publication date must not be shown to a student as one the post stated;
* names are canonicalised after the call, so one company is one company page;
* a post that fails is one post lost, with a reason, and never the run - and
  a post that is merely not an interview experience is not a failure at all;
* nothing a failure records carries the post's text or the model's values,
  because the failure log is committed and the same code path will later see
  resumes (CLAUDE.md rule 6).
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from core.llm import LLMClient, LLMConfigError, LLMResponseError, LLMTransportError
from core.llm.base import validate_json
from core.schema import ExperienceRecord, ExtractionResult, Post, Source, YearSource
from pipeline.extract import (
    MAX_ATTEMPTS,
    REASON_INVALID_POST,
    REASON_INVALID_RESPONSE,
    REASON_PROVIDER_UNAVAILABLE,
    ExtractionFailure,
    extract_one,
    format_summary,
    main,
    normalise_names,
    resolve_year,
    run,
)
from pipeline.prompts import (
    MAX_POST_CHARS,
    SYSTEM_PROMPT,
    TRUNCATION_NOTICE,
    build_repair_prompt,
    build_user_prompt,
)

# --------------------------------------------------------------------------
# Fixtures: one post, and one plausible answer about it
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
    # clean.py adds this; `Post` ignores extras rather than rejecting them.
    "word_count": 12,
}


def answer(**overrides: Any) -> dict[str, Any]:
    """A model answer about `POST`, with fields overridden per test.

    Written the sloppy way a model actually answers - a padded company name,
    an alias for a topic, a lower-case skill - so a test that checks
    normalisation is checking something that happens.
    """
    data: dict[str, Any] = {
        "is_interview_experience": True,
        "company": " tata consultancy services ",
        "role": "System Engineer",
        "year": 2023,
        "experience_level": "fresher",
        "rounds": [
            {
                "name": "Round 1",
                "type": "aptitude",
                "topics": ["DP", "dp", "oops"],
                "questions": ["Reverse a linked list in groups of k"],
                "difficulty": "medium",
            }
        ],
        "overall_difficulty": None,
        "outcome": "selected",
        "skills_mentioned": ["reactjs", "node"],
        "ctc_lpa": 3.36,
        "ctc_text": "3.36 LPA",
        "location": "Pune",
        "confidence": 0.8,
    }
    data.update(overrides)
    return data


class FakeClient:
    """An `LLMClient` that answers from a script, recording what it was asked.

    Each scripted item is either a dict (validated like a real provider's body
    and returned) or an exception instance (raised). `prompts` keeps every
    (system, user) pair so a test can assert the retry actually carried the
    validator's complaint, which is the whole point of retrying.
    """

    provider = "fake"
    model = "fake-model"

    def __init__(self, script: Sequence[dict[str, Any] | BaseException]) -> None:
        self._script = list(script)
        self.prompts: list[tuple[str, str]] = []

    @property
    def calls(self) -> int:
        return len(self.prompts)

    def complete_json(
        self, system: str, user: str, schema: type[BaseModel]
    ) -> dict[str, Any]:
        self.prompts.append((system, user))
        if not self._script:
            raise AssertionError("the client was called more times than the test scripted")
        item = self._script.pop(0)
        if isinstance(item, BaseException):
            raise item
        # The same validation a real client applies, so the dict `extract_one`
        # receives has been through core/schema.py exactly as in production.
        return validate_json(
            json.dumps(item), schema, provider=self.provider, model=self.model
        )


def test_fake_client_satisfies_the_protocol() -> None:
    """If the double drifts from `LLMClient`, every test below proves nothing."""
    assert isinstance(FakeClient([]), LLMClient)


# --------------------------------------------------------------------------
# The happy path
# --------------------------------------------------------------------------


def test_extract_one_returns_a_record_joined_to_its_post() -> None:
    client = FakeClient([answer()])

    record = extract_one(POST, client)

    assert isinstance(record, ExperienceRecord)
    assert record.post_id == "abc123"
    assert record.source is Source.GEEKSFORGEEKS
    assert record.role == "System Engineer"
    assert client.calls == 1


def test_extract_one_accepts_an_already_validated_post() -> None:
    """The batch step validates once; a REPL passes a raw row. Both work."""
    client = FakeClient([answer()])

    record = extract_one(Post.model_validate(POST), client)

    assert record is not None
    assert record.post_id == "abc123"


def test_extract_one_sends_the_system_prompt_and_the_post() -> None:
    client = FakeClient([answer()])

    extract_one(POST, client)

    system, user = client.prompts[0]
    assert system == SYSTEM_PROMPT
    assert POST["title"] in user
    assert POST["text"] in user


# --------------------------------------------------------------------------
# Names are canonicalised after the call
# --------------------------------------------------------------------------


def test_names_are_normalised_through_the_alias_maps() -> None:
    client = FakeClient([answer()])

    record = extract_one(POST, client)

    assert record is not None
    assert record.company == "TCS"
    assert record.skills_mentioned == ["React", "Node.js"]
    assert record.rounds[0].topics == ["Dynamic Programming", "OOP"]


def test_normalising_collapses_aliases_that_become_one_name() -> None:
    """"DP" and "dp" are one topic, and the record must list it once.

    The dedupe is the schema's, which is why normalisation happens before
    re-validation rather than after it.
    """
    normalised = normalise_names(answer())

    # Normalisation itself only renames; it is deliberately not deduplicating.
    assert normalised["rounds"][0]["topics"] == [
        "Dynamic Programming",
        "Dynamic Programming",
        "OOP",
    ]
    record = ExperienceRecord.model_validate(
        {**normalised, "post_id": "abc123", "source": "geeksforgeeks", "year_source": "stated"}
    )
    assert record.rounds[0].topics == ["Dynamic Programming", "OOP"]


def test_an_unknown_company_keeps_the_post_wording() -> None:
    """A company missing from config is not bent onto the nearest entry (rule 5)."""
    client = FakeClient([answer(company="Nimbus Logistics Pvt Ltd")])

    record = extract_one(POST, client)

    assert record is not None
    assert record.company == "Nimbus Logistics Pvt Ltd"


def test_round_names_are_left_alone() -> None:
    """A label is not vocabulary: "Round 2: DSA" must not become a topic name."""
    client = FakeClient(
        [answer(rounds=[{"name": "Round 2: DSA", "type": "coding", "topics": ["DP"]}])]
    )

    record = extract_one(POST, client)

    assert record is not None
    assert record.rounds[0].name == "Round 2: DSA"


def test_normalise_names_does_not_mutate_its_input() -> None:
    """The batch step reuses the dict it passed in; silent edits would corrupt it."""
    original = answer()
    snapshot = json.dumps(original, sort_keys=True)

    normalise_names(original)

    assert json.dumps(original, sort_keys=True) == snapshot


# --------------------------------------------------------------------------
# year and year_source
# --------------------------------------------------------------------------


def test_a_year_the_model_answered_is_marked_stated() -> None:
    client = FakeClient([answer(year=2023)])

    record = extract_one(POST, client)

    assert record is not None
    assert record.year == 2023
    assert record.year_source is YearSource.STATED


def test_a_missing_year_falls_back_to_the_publication_date() -> None:
    client = FakeClient([answer(year=None)])

    record = extract_one(POST, client)

    assert record is not None
    assert record.year == 2023
    assert record.year_source is YearSource.POST_DATE


def test_no_year_and_no_publication_date_leaves_both_null() -> None:
    """A record with no year is fine; a year with no provenance is not."""
    client = FakeClient([answer(year=None)])

    record = extract_one({**POST, "published_at": None}, client)

    assert record is not None
    assert record.year is None
    assert record.year_source is None


def test_an_implausible_year_is_dropped_with_its_provenance() -> None:
    """A two-digit year must cost the year, not the whole extraction.

    The client's own validation nulls it (`core/schema.py`), so by the time
    `resolve_year` runs there is no year to mark as stated - and the post's
    date takes over, which is the honest reading.
    """
    client = FakeClient([answer(year=23)])

    record = extract_one(POST, client)

    assert record is not None
    assert record.year == 2023
    assert record.year_source is YearSource.POST_DATE


def test_resolve_year_clears_provenance_when_it_fills_nothing() -> None:
    """Called directly, with a post that has no date, the pair stays empty."""
    post = Post.model_validate({**POST, "published_at": None})

    resolved = resolve_year({"year": None, "year_source": "stated"}, post)

    assert resolved["year"] is None
    assert resolved["year_source"] is None


def test_resolve_year_uses_the_year_of_the_publication_date() -> None:
    post = Post.model_validate({**POST, "published_at": date(2021, 1, 31)})

    resolved = resolve_year({"year": None}, post)

    assert resolved["year"] == 2021
    assert resolved["year_source"] is YearSource.POST_DATE


# --------------------------------------------------------------------------
# Not an interview experience: a success, not a failure
# --------------------------------------------------------------------------


def test_a_post_that_is_not_an_experience_still_returns_a_record() -> None:
    failures: list[ExtractionFailure] = []
    client = FakeClient(
        [
            answer(
                is_interview_experience=False,
                company=None,
                role=None,
                year=None,
                experience_level=None,
                rounds=[],
                outcome="unknown",
                skills_mentioned=[],
                ctc_lpa=None,
                ctc_text=None,
                location=None,
                confidence=0.9,
            )
        ]
    )

    record = extract_one(POST, client, failures=failures)

    assert record is not None
    assert record.is_interview_experience is False
    assert failures == []


# --------------------------------------------------------------------------
# The retry
# --------------------------------------------------------------------------


def _rejected() -> LLMResponseError:
    """An invalid-answer error shaped like the ones `validate_json` raises."""
    return LLMResponseError(
        "fake (fake-model) returned JSON that does not match ExtractionResult "
        "(confidence: missing)",
        provider="fake",
        model="fake-model",
    )


def test_an_invalid_answer_is_retried_once_with_the_error_message() -> None:
    # A dict with no `confidence`: the fake client's real validation rejects
    # it exactly as a provider's body would be rejected.
    broken = answer()
    del broken["confidence"]
    client = FakeClient([broken, answer()])

    record = extract_one(POST, client)

    assert record is not None
    assert client.calls == 2
    first_user, second_user = client.prompts[0][1], client.prompts[1][1]
    assert "REJECTED" not in first_user
    assert "confidence" in second_user
    # The retry re-reads the post rather than editing the rejected answer.
    assert POST["text"] in second_user


def test_two_invalid_answers_give_up_and_record_the_failure() -> None:
    broken = answer()
    del broken["confidence"]
    failures: list[ExtractionFailure] = []
    client = FakeClient([broken, dict(broken)])

    record = extract_one(POST, client, failures=failures)

    assert record is None
    assert client.calls == MAX_ATTEMPTS
    assert [f.reason for f in failures] == [REASON_INVALID_RESPONSE]
    assert failures[0].post_id == "abc123"
    assert failures[0].attempts == MAX_ATTEMPTS


def test_a_rejected_answer_is_not_retried_more_than_once() -> None:
    """Quota spent on a post the model cannot do is quota the next post needs."""
    client = FakeClient([_rejected(), _rejected()])

    assert extract_one(POST, client) is None
    assert client.calls == MAX_ATTEMPTS


# --------------------------------------------------------------------------
# Failures
# --------------------------------------------------------------------------


def test_a_provider_that_never_answered_fails_the_post_not_the_run() -> None:
    """The client has already retried with backoff; one more here adds nothing."""
    failures: list[ExtractionFailure] = []
    client = FakeClient(
        [
            LLMTransportError(
                "fake (fake-model) failed with status 503 after 4 attempt(s)",
                provider="fake",
                model="fake-model",
                status=503,
                attempts=4,
            )
        ]
    )

    record = extract_one(POST, client, failures=failures)

    assert record is None
    assert client.calls == 1
    assert failures[0].reason == REASON_PROVIDER_UNAVAILABLE
    assert failures[0].attempts == 4


def test_a_malformed_post_never_reaches_the_model() -> None:
    failures: list[ExtractionFailure] = []
    client = FakeClient([answer()])

    record = extract_one({"post_id": "bad1", "source": "geeksforgeeks"}, client, failures=failures)

    assert record is None
    assert client.calls == 0
    assert failures[0].reason == REASON_INVALID_POST
    assert failures[0].post_id == "bad1"
    assert failures[0].attempts == 0


def test_a_malformed_post_without_an_id_is_still_reported() -> None:
    failures: list[ExtractionFailure] = []

    assert extract_one({}, FakeClient([]), failures=failures) is None
    assert failures[0].post_id == "<unknown>"


def test_a_failure_names_fields_and_never_their_values() -> None:
    """The failure log is committed, so it must carry no post or resume text."""
    failures: list[ExtractionFailure] = []
    secret = "Contact me at the number in my CV"

    extract_one({**POST, "title": secret, "text": ""}, FakeClient([]), failures=failures)

    assert failures[0].reason == REASON_INVALID_POST
    assert secret not in failures[0].detail
    assert "text" in failures[0].detail


def test_a_configuration_error_stops_the_run() -> None:
    """A missing API key is not a property of a post, so it must propagate."""
    client = FakeClient([LLMConfigError("GEMINI_API_KEY is not set")])

    with pytest.raises(LLMConfigError):
        extract_one(POST, client)


def test_a_caller_that_collects_no_failures_still_gets_none() -> None:
    """`failures` is optional: a REPL session should not have to pass a list."""
    assert extract_one(POST, FakeClient([_rejected(), _rejected()])) is None


def test_a_dropped_post_is_logged_at_warning_level(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = FakeClient([_rejected(), _rejected()])

    with caplog.at_level(logging.WARNING, logger="pipeline.extract"):
        assert extract_one(POST, client) is None

    assert "abc123" in caplog.text
    assert POST["text"] not in caplog.text


def test_failure_rows_are_json_serialisable() -> None:
    """The batch step writes these with `write_jsonl`, which needs plain types."""
    failure = ExtractionFailure(post_id="abc123", reason="invalid_response", detail="x", attempts=2)

    assert json.loads(json.dumps(failure.as_row())) == {
        "post_id": "abc123",
        "reason": "invalid_response",
        "detail": "x",
        "attempts": 2,
    }


# --------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------


def test_the_system_prompt_lists_canonical_names() -> None:
    assert "TCS" in SYSTEM_PROMPT
    assert "Dynamic Programming" in SYSTEM_PROMPT
    assert "React" in SYSTEM_PROMPT


def test_the_system_prompt_states_the_project_rules() -> None:
    """The four rules this step cannot enforce in code, only ask for."""
    lowered = SYSTEM_PROMPT.lower()
    assert "null" in lowered
    assert "never guess" in lowered
    assert "monthly stipend is not annual pay" in lowered
    assert "[name]" in lowered  # the masking tags are not names to recover


def test_the_system_prompt_does_not_repeat_the_schema() -> None:
    """The schema is sent as JSON Schema by the client; two copies would drift."""
    assert "is_interview_experience" in SYSTEM_PROMPT  # named as a field to set...
    assert '"properties"' not in SYSTEM_PROMPT  # ...but the shape is not pasted in
    assert "$defs" not in SYSTEM_PROMPT


def test_the_user_prompt_withholds_the_publication_date_and_the_url() -> None:
    """Both would let the model answer a year or a company the post never states."""
    user = build_user_prompt(Post.model_validate(POST))

    assert "2023-10-09" not in user
    assert POST["url"] not in user


def test_a_very_long_post_is_truncated_and_says_so() -> None:
    long_post = Post.model_validate({**POST, "text": "x" * (MAX_POST_CHARS + 500)})

    user = build_user_prompt(long_post)

    assert TRUNCATION_NOTICE in user
    assert len(user) < MAX_POST_CHARS + len(TRUNCATION_NOTICE) + 200


def test_the_repair_prompt_quotes_the_complaint_and_the_post() -> None:
    post = Post.model_validate(POST)

    repair = build_repair_prompt(post, "confidence: missing")

    assert "confidence: missing" in repair
    assert POST["text"] in repair


def test_the_system_prompt_is_stable_between_runs() -> None:
    """Sorted vocabularies, so two runs are comparable and caching can work."""
    import importlib

    import pipeline.prompts

    first = pipeline.prompts.SYSTEM_PROMPT
    importlib.reload(pipeline.prompts)

    assert pipeline.prompts.SYSTEM_PROMPT == first


# --------------------------------------------------------------------------
# The file-level runner
# --------------------------------------------------------------------------


def test_run_writes_one_record_per_extractable_post(tmp_path: Path) -> None:
    in_path = tmp_path / "posts.jsonl"
    out_path = tmp_path / "records.jsonl"
    in_path.write_text(
        "\n".join(
            json.dumps(row)
            for row in [POST, {**POST, "post_id": "def456"}, {"post_id": "broken"}]
        ),
        encoding="utf-8",
    )
    client = FakeClient([answer(), answer()])

    counts, failures = run(in_path, out_path, client)

    assert counts["read"] == 3
    assert counts["extracted"] == 2
    assert counts["failed"] == 1
    assert counts["written"] == 2
    assert [f.reason for f in failures] == [REASON_INVALID_POST]
    written = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert [row["post_id"] for row in written] == ["abc123", "def456"]


def test_run_is_idempotent(tmp_path: Path) -> None:
    """Re-running a step overwrites its own output instead of appending."""
    in_path = tmp_path / "posts.jsonl"
    out_path = tmp_path / "records.jsonl"
    in_path.write_text(json.dumps(POST) + "\n", encoding="utf-8")

    run(in_path, out_path, FakeClient([answer()]))
    first = out_path.read_text(encoding="utf-8")
    run(in_path, out_path, FakeClient([answer()]))

    assert out_path.read_text(encoding="utf-8") == first


def test_run_honours_the_limit(tmp_path: Path) -> None:
    in_path = tmp_path / "posts.jsonl"
    in_path.write_text(
        "\n".join(json.dumps({**POST, "post_id": f"p{i}"}) for i in range(5)),
        encoding="utf-8",
    )
    client = FakeClient([answer(), answer()])

    counts, _ = run(in_path, tmp_path / "out.jsonl", client, limit=2)

    assert counts["read"] == 2
    assert client.calls == 2


def test_the_summary_reports_failures_by_reason(tmp_path: Path) -> None:
    failures = [
        ExtractionFailure(post_id="a", reason=REASON_INVALID_POST, detail="d"),
        ExtractionFailure(post_id="b", reason=REASON_INVALID_POST, detail="d"),
    ]

    summary = format_summary(Counter(read=2, failed=2), failures, tmp_path / "out.jsonl")

    assert "read:            2" in summary
    assert f"{REASON_INVALID_POST:<22} 2" in summary


def test_the_cli_needs_both_paths() -> None:
    with pytest.raises(SystemExit):
        main(["--in", "posts.jsonl"])


# --------------------------------------------------------------------------
# The committed sample
#
# `data/samples/extracted_sample.jsonl` is the issue's deliverable: 20 posts
# that came out of a real model run. Pinning it here means a later prompt or
# schema change cannot quietly invalidate the only extraction output in the
# repository.
# --------------------------------------------------------------------------

SAMPLE_POSTS = Path(__file__).resolve().parents[2] / "data" / "samples" / "gfg_posts_sample.jsonl"
SAMPLE_RECORDS = SAMPLE_POSTS.with_name("extracted_sample.jsonl")


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_the_sample_output_has_a_valid_record_for_every_sample_post() -> None:
    posts = _jsonl(SAMPLE_POSTS)
    records = _jsonl(SAMPLE_RECORDS)

    assert len(records) == len(posts) == 20
    assert [r["post_id"] for r in records] == [p["post_id"] for p in posts]
    for row in records:
        ExperienceRecord.model_validate(row)


def test_every_sample_record_has_a_year_with_a_provenance() -> None:
    """The sample posts all carry a publication date, so none may lack a year."""
    for row in _jsonl(SAMPLE_RECORDS):
        assert row["year"] is not None
        assert row["year_source"] in {"stated", "post_date"}


def test_the_sample_records_hold_no_post_text() -> None:
    """Rule 7: a record carries extracted facts, never the post it came from."""
    posts = {row["post_id"]: row for row in _jsonl(SAMPLE_POSTS)}
    for row in _jsonl(SAMPLE_RECORDS):
        assert "text" not in row
        serialised = json.dumps(row)
        # No question may be a wholesale copy of the post.
        assert posts[row["post_id"]]["text"][:200] not in serialised
