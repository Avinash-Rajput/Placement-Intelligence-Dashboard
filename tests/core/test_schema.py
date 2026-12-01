"""Tests for the one place the data shape is defined.

Three kinds of risk are worth pinning down here.

* **The contract with the LLM.** `ExtractionResult` is both a validator and
  the prompt's specification, so the tests check that unknown stays null,
  that a field name the model invented is rejected rather than dropped, and
  that the generated JSON Schema is something you would actually want to
  paste into a prompt.
* **The contract with the files on disk.** `Post` claims to match the
  records the pipeline already writes. The committed sample is the evidence,
  so a real line from it is validated and round-tripped.
* **The validators that discard input.** Stripping, deduplicating and
  nulling an implausible CTC all throw information away, which is right but
  only in the exact cases intended - so each is tested from both sides:
  what it removes and what it must leave alone.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from core.schema import (
    CTC_MAX_LPA,
    CTC_MIN_LPA,
    YEAR_MIN,
    Difficulty,
    ExperienceLevel,
    ExperienceRecord,
    ExtractionResult,
    Outcome,
    Post,
    Round,
    RoundType,
    Source,
    YearSource,
    extraction_json_schema,
    extraction_json_schema_text,
)
from core.schema import _max_plausible_year

# Resolved from this file, not the working directory, so the suite runs from
# anywhere (same convention as tests/pipeline/test_clean.py).
SAMPLE_POSTS = Path(__file__).resolve().parents[2] / "data" / "samples" / "gfg_posts_sample.jsonl"


def minimal_extraction(**overrides: Any) -> dict[str, Any]:
    """The smallest valid extraction payload, for tests that vary one field.

    Only the two fields with no sensible default are set, which is itself the
    claim being made: everything else may be absent because everything else
    can legitimately be unknown.
    """
    payload: dict[str, Any] = {"is_interview_experience": True, "confidence": 0.9}
    payload.update(overrides)
    return payload


# --------------------------------------------------------------------------
# Round
# --------------------------------------------------------------------------


def test_round_accepts_a_realistic_payload() -> None:
    round_ = Round.model_validate(
        {
            "name": "Round 2 (Technical Interview)",
            "type": "technical",
            "topics": ["OOPS", "DBMS"],
            "questions": ["What is a marker interface?"],
            "difficulty": "medium",
        }
    )
    assert round_.type is RoundType.TECHNICAL
    assert round_.difficulty is Difficulty.MEDIUM
    assert round_.topics == ["OOPS", "DBMS"]


def test_round_lists_default_to_empty_and_difficulty_to_none() -> None:
    """A round the post barely describes is valid; it just carries nothing."""
    round_ = Round.model_validate({"name": "Round 1", "type": "aptitude"})
    assert round_.topics == []
    assert round_.questions == []
    assert round_.difficulty is None


@pytest.mark.parametrize("missing", ["name", "type"])
def test_round_requires_a_name_and_a_type(missing: str) -> None:
    payload = {"name": "Round 1", "type": "coding"}
    del payload[missing]
    with pytest.raises(ValidationError):
        Round.model_validate(payload)


@pytest.mark.parametrize("name", ["", "   ", "\n\t"])
def test_round_name_cannot_be_blank(name: str) -> None:
    """A required string has no null to fall back to, so blank is an error."""
    with pytest.raises(ValidationError):
        Round.model_validate({"name": name, "type": "coding"})


def test_round_name_is_stripped() -> None:
    assert Round.model_validate({"name": "  Round 1  ", "type": "hr"}).name == "Round 1"


@pytest.mark.parametrize("bad_type", ["Technical", "tech", "interview", ""])
def test_round_type_is_a_closed_set(bad_type: str) -> None:
    """Case matters: the enum is lower-case so stored values stay comparable."""
    with pytest.raises(ValidationError):
        Round.model_validate({"name": "Round 1", "type": bad_type})


def test_round_type_other_exists_so_nothing_has_to_be_forced() -> None:
    round_ = Round.model_validate({"name": "Machine coding", "type": "other"})
    assert round_.type is RoundType.OTHER


def test_round_rejects_an_unknown_field() -> None:
    with pytest.raises(ValidationError):
        Round.model_validate({"name": "Round 1", "type": "coding", "duration": "45 min"})


# --------------------------------------------------------------------------
# List hygiene: dedupe, blanks, order
# --------------------------------------------------------------------------


def test_repeated_topics_are_deduplicated_case_insensitively() -> None:
    round_ = Round.model_validate(
        {"name": "Round 1", "type": "coding", "topics": ["DP", "Arrays", "dp", "arrays"]}
    )
    assert round_.topics == ["DP", "Arrays"]


def test_first_spelling_survives_deduplication() -> None:
    """Renaming is `core/aliases.py`'s job; this layer only drops repeats."""
    round_ = Round.model_validate({"name": "Round 1", "type": "coding", "topics": ["dp", "DP"]})
    assert round_.topics == ["dp"]


def test_blank_list_entries_are_dropped() -> None:
    round_ = Round.model_validate(
        {"name": "Round 1", "type": "coding", "questions": ["Two sum", "", "   ", "Three sum"]}
    )
    assert round_.questions == ["Two sum", "Three sum"]


def test_list_entries_are_stripped() -> None:
    round_ = Round.model_validate({"name": "Round 1", "type": "coding", "topics": ["  graphs "]})
    assert round_.topics == ["graphs"]


def test_list_order_is_preserved() -> None:
    """Posts list topics in the order they came up, and the site shows that."""
    topics = ["arrays", "linked list", "trees", "graphs", "dp"]
    round_ = Round.model_validate({"name": "R1", "type": "coding", "topics": topics})
    assert round_.topics == topics


def test_questions_differing_only_in_whitespace_collapse_to_one() -> None:
    round_ = Round.model_validate(
        {"name": "R1", "type": "coding", "questions": ["Reverse a linked list", "  Reverse a linked list  "]}
    )
    assert round_.questions == ["Reverse a linked list"]


def test_skills_mentioned_is_deduplicated_too() -> None:
    result = ExtractionResult.model_validate(
        minimal_extraction(skills_mentioned=["Java", "java", "React", ""])
    )
    assert result.skills_mentioned == ["Java", "React"]


# --------------------------------------------------------------------------
# ExtractionResult: unknown stays null
# --------------------------------------------------------------------------


def test_unknown_fields_default_to_null_not_a_guess() -> None:
    """The project's central rule, asserted field by field."""
    result = ExtractionResult.model_validate(minimal_extraction())
    assert result.company is None
    assert result.role is None
    assert result.year is None
    assert result.experience_level is None
    assert result.overall_difficulty is None
    assert result.ctc_lpa is None
    assert result.ctc_text is None
    assert result.location is None
    assert result.rounds == []
    assert result.skills_mentioned == []


def test_unstated_outcome_is_unknown_rather_than_null() -> None:
    """`unknown` is a named state, so consumers need not handle a missing key."""
    assert ExtractionResult.model_validate(minimal_extraction()).outcome is Outcome.UNKNOWN


@pytest.mark.parametrize("blank", ["", "   ", "\t\n"])
@pytest.mark.parametrize("field", ["company", "role", "location", "ctc_text"])
def test_blank_optional_strings_become_null(field: str, blank: str) -> None:
    """A model writing "" means nothing; consumers should only test for None."""
    result = ExtractionResult.model_validate(minimal_extraction(**{field: blank}))
    assert getattr(result, field) is None


@pytest.mark.parametrize("field", ["company", "role", "location"])
def test_optional_strings_are_stripped(field: str) -> None:
    result = ExtractionResult.model_validate(minimal_extraction(**{field: "  Infosys  "}))
    assert getattr(result, field) == "Infosys"


@pytest.mark.parametrize("missing", ["is_interview_experience", "confidence"])
def test_the_two_required_extraction_fields_are_required(missing: str) -> None:
    payload = minimal_extraction()
    del payload[missing]
    with pytest.raises(ValidationError):
        ExtractionResult.model_validate(payload)


def test_extraction_rejects_a_field_the_model_invented() -> None:
    """Forbidden rather than ignored: a silent drop would be found far too late."""
    with pytest.raises(ValidationError):
        ExtractionResult.model_validate(minimal_extraction(interview_rounds=[]))


@pytest.mark.parametrize("confidence", [-0.1, 1.1, 2.0, 100])
def test_confidence_outside_zero_to_one_is_rejected(confidence: float) -> None:
    """Clamping would turn a broken response into a plausible-looking one."""
    with pytest.raises(ValidationError):
        ExtractionResult.model_validate(minimal_extraction(confidence=confidence))


@pytest.mark.parametrize("confidence", [0.0, 0.5, 1.0])
def test_confidence_bounds_are_inclusive(confidence: float) -> None:
    assert ExtractionResult.model_validate(minimal_extraction(confidence=confidence)).confidence == confidence


def test_a_post_that_is_not_an_interview_experience_needs_nothing_else() -> None:
    """The cheap path: the model says no, and is not made to invent the rest."""
    result = ExtractionResult.model_validate(
        {"is_interview_experience": False, "confidence": 0.95}
    )
    assert result.is_interview_experience is False
    assert result.rounds == []


def test_a_full_extraction_validates_end_to_end() -> None:
    result = ExtractionResult.model_validate(
        {
            "is_interview_experience": True,
            "company": "Infosys",
            "role": "System Engineer",
            "year": 2023,
            "experience_level": "fresher",
            "rounds": [
                {"name": "Round 1", "type": "aptitude", "topics": ["reasoning", "math"]},
                {
                    "name": "Round 2",
                    "type": "technical",
                    "topics": ["OOPS"],
                    "questions": ["Explain polymorphism"],
                    "difficulty": "medium",
                },
                {"name": "Round 3", "type": "hr", "questions": ["Are you willing to relocate?"]},
            ],
            "overall_difficulty": "medium",
            "outcome": "selected",
            "skills_mentioned": ["C++"],
            "ctc_lpa": 3.5,
            "ctc_text": "CTC: 3.5 LPA",
            "location": "Bengaluru",
            "confidence": 0.8,
        }
    )
    assert len(result.rounds) == 3
    assert result.experience_level is ExperienceLevel.FRESHER
    assert result.outcome is Outcome.SELECTED
    assert result.ctc_lpa == 3.5


# --------------------------------------------------------------------------
# CTC
# --------------------------------------------------------------------------


@pytest.mark.parametrize("value", [3.5, 11.89, 1.8, CTC_MIN_LPA, CTC_MAX_LPA, 45])
def test_plausible_ctc_is_kept(value: float) -> None:
    result = ExtractionResult.model_validate(minimal_extraction(ctc_lpa=value))
    assert result.ctc_lpa == pytest.approx(float(value))


@pytest.mark.parametrize(
    ("value", "why"),
    [
        (600000, "a rupee figure copied verbatim instead of converted"),
        (0.1, "a monthly stipend read as an annual package"),
        (0.0, "a zero that means 'not stated'"),
        (-5, "a negative salary"),
        (10000, "a long way outside any Indian package"),
    ],
)
def test_implausible_ctc_becomes_null(value: float, why: str) -> None:
    """Dropped rather than rescaled: a correction here would be a guess."""
    result = ExtractionResult.model_validate(minimal_extraction(ctc_lpa=value))
    assert result.ctc_lpa is None, why


def test_an_implausible_ctc_does_not_invalidate_the_whole_extraction() -> None:
    """One odd salary must not discard a good reading of rounds and questions."""
    result = ExtractionResult.model_validate(
        minimal_extraction(
            ctc_lpa=600000,
            rounds=[{"name": "Round 1", "type": "coding", "questions": ["Two sum"]}],
        )
    )
    assert result.ctc_lpa is None
    assert result.rounds[0].questions == ["Two sum"]


@pytest.mark.parametrize("value", ["5 LPA", "6-8", "negotiable", "", "  "])
def test_unparseable_ctc_text_in_the_number_field_becomes_null(value: str) -> None:
    result = ExtractionResult.model_validate(minimal_extraction(ctc_lpa=value))
    assert result.ctc_lpa is None


def test_a_numeric_string_ctc_is_accepted() -> None:
    assert ExtractionResult.model_validate(minimal_extraction(ctc_lpa="4.5")).ctc_lpa == 4.5


def test_true_is_not_a_salary() -> None:
    """bool is an int subclass, so True would otherwise arrive as 1.0 LPA."""
    assert ExtractionResult.model_validate(minimal_extraction(ctc_lpa=True)).ctc_lpa is None


def test_a_ctc_range_keeps_the_lower_bound_and_the_raw_text() -> None:
    """The shape your note specifies: '6-8 LPA' is 6.0 plus what was written."""
    result = ExtractionResult.model_validate(minimal_extraction(ctc_lpa=6.0, ctc_text="6-8 LPA"))
    assert result.ctc_lpa == 6.0
    assert result.ctc_text == "6-8 LPA"


def test_ctc_text_survives_when_the_number_is_dropped() -> None:
    """What the post said is still worth showing, even with no usable number."""
    result = ExtractionResult.model_validate(
        minimal_extraction(ctc_lpa=600000, ctc_text="Package: 6,00,000 per annum")
    )
    assert result.ctc_lpa is None
    assert result.ctc_text == "Package: 6,00,000 per annum"


def test_ctc_text_alone_is_valid() -> None:
    """A stipend with no annual figure: text only, no invented LPA."""
    result = ExtractionResult.model_validate(
        minimal_extraction(ctc_text="Training stipend: 10,000/month")
    )
    assert result.ctc_lpa is None
    assert result.ctc_text == "Training stipend: 10,000/month"


@pytest.mark.parametrize(
    "stipend",
    [
        "10,000/month",
        "Training stipend: 10,000 per month",
        "Stipend 25,000/month for 6 months",
    ],
)
def test_a_monthly_stipend_stays_text_and_never_becomes_a_package(stipend: str) -> None:
    """A stipend is not annual compensation, and must not be multiplied out.

    12 x 10,000 is 1.2, which sits comfortably inside the plausible LPA
    range, so nothing in the schema could catch an annualised stipend after
    the fact - it would just look like a modest package and be shown as one.
    The rule therefore has to hold where the number is produced, which is
    the prompt; `ctc_lpa`'s description states it, a sibling test checks the
    description still says so, and this test pins the shape the pipeline
    must actually store.
    """
    result = ExtractionResult.model_validate(minimal_extraction(ctc_text=stipend))
    assert result.ctc_lpa is None
    assert result.ctc_text == stipend


def test_the_prompt_tells_the_model_not_to_annualise_a_stipend() -> None:
    """The only place the stipend rule can be enforced, so it must be stated."""
    description = extraction_json_schema()["properties"]["ctc_lpa"]["description"]
    assert "stipend" in description.lower()
    assert "month" in description.lower()


def test_the_prompt_sends_a_stipend_to_ctc_text() -> None:
    description = extraction_json_schema()["properties"]["ctc_text"]["description"]
    assert "stipend" in description.lower()


def test_a_stipend_and_an_annual_package_can_coexist() -> None:
    """A PPO post gives both; the annual one is the only one that is a number."""
    result = ExtractionResult.model_validate(
        minimal_extraction(ctc_lpa=6.0, ctc_text="Stipend 25,000/month, CTC 6 LPA on conversion")
    )
    assert result.ctc_lpa == 6.0
    assert "25,000/month" in result.ctc_text


# --------------------------------------------------------------------------
# Year
# --------------------------------------------------------------------------


def test_the_year_bound_tracks_the_calendar() -> None:
    """Computed, not pinned, so it does not start rejecting valid posts."""
    assert _max_plausible_year() == date.today().year + 1


@pytest.mark.parametrize("year", [2018, 2023, YEAR_MIN, None])
def test_a_plausible_year_is_kept(year: int | None) -> None:
    assert ExtractionResult.model_validate(minimal_extraction(year=year)).year == year


def test_next_year_is_allowed() -> None:
    """A December post about next year's intake is ordinary, not an error."""
    next_year = date.today().year + 1
    assert ExtractionResult.model_validate(minimal_extraction(year=next_year)).year == next_year


@pytest.mark.parametrize(
    ("year", "why"),
    [
        (23, "a two-digit year"),
        (1999, "a year before this corpus existed"),
        (1850, "nowhere near a software interview"),
        (0, "a zero standing in for 'not stated'"),
        (-2023, "a negative year"),
        (3, "a count of rounds read as a year"),
        (1700000000, "a unix timestamp"),
    ],
)
def test_an_implausible_year_becomes_null(year: int, why: str) -> None:
    """Dropped rather than repaired: guessing which digits were meant is a guess."""
    assert ExtractionResult.model_validate(minimal_extraction(year=year)).year is None, why


def test_the_year_after_next_is_too_far_ahead() -> None:
    too_far = date.today().year + 2
    assert ExtractionResult.model_validate(minimal_extraction(year=too_far)).year is None


@pytest.mark.parametrize("year", ["2023", " 2023 "])
def test_a_numeric_string_year_is_accepted(year: str) -> None:
    assert ExtractionResult.model_validate(minimal_extraction(year=year)).year == 2023


@pytest.mark.parametrize("year", ["2023-10-09", "last year", "", "   ", "twenty23"])
def test_an_unparseable_year_becomes_null(year: str) -> None:
    assert ExtractionResult.model_validate(minimal_extraction(year=year)).year is None


def test_a_year_written_as_a_whole_float_is_accepted() -> None:
    assert ExtractionResult.model_validate(minimal_extraction(year=2023.0)).year == 2023


def test_a_fractional_year_is_not_a_year() -> None:
    assert ExtractionResult.model_validate(minimal_extraction(year=2023.5)).year is None


def test_true_is_not_a_year() -> None:
    """bool is an int subclass, so True must not slip through as 1."""
    assert ExtractionResult.model_validate(minimal_extraction(year=True)).year is None


def test_an_implausible_year_does_not_invalidate_the_whole_extraction() -> None:
    """Same bargain as the CTC: one bad field must not cost the rounds."""
    result = ExtractionResult.model_validate(
        minimal_extraction(
            year=23,
            rounds=[{"name": "Round 1", "type": "coding", "questions": ["Two sum"]}],
        )
    )
    assert result.year is None
    assert result.rounds[0].questions == ["Two sum"]


# --------------------------------------------------------------------------
# Post: matches what is already on disk
# --------------------------------------------------------------------------


def read_sample_posts() -> list[dict[str, Any]]:
    """The committed anonymised sample; no network, no generated fixtures."""
    with SAMPLE_POSTS.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def test_every_committed_sample_post_validates() -> None:
    """`Post` claims to describe the pipeline's records; this is the evidence."""
    raw_posts = read_sample_posts()
    assert raw_posts, f"{SAMPLE_POSTS} is empty"
    for raw in raw_posts:
        Post.model_validate(raw)


def test_a_sample_post_round_trips_to_the_same_json() -> None:
    """Pins the `mode="json"` requirement: dates must serialise back as written."""
    raw = read_sample_posts()[0]
    dumped = Post.model_validate(raw).model_dump(mode="json")
    assert dumped == {key: value for key, value in raw.items() if key in dumped}


def test_post_dates_are_parsed_not_left_as_strings() -> None:
    post = Post.model_validate(
        {
            "post_id": "fda118d63da3b306",
            "source": "geeksforgeeks",
            "url": "https://www.geeksforgeeks.org/interview-experiences/x/",
            "title": "Infosys Interview Experience For System Engineer",
            "text": "I applied for the System Engineer role at Infosys.",
            "published_at": "2023-10-09",
            "updated_at": "2023-10-09",
            "scraped_at": "2026-12-01T00:36:29",
        }
    )
    assert post.published_at == date(2023, 10, 9)
    assert post.scraped_at == datetime(2026, 12, 1, 0, 36, 29)


@pytest.mark.parametrize("bad_date", ["09-10-2023", "2023-13-01", "not a date"])
def test_a_malformed_published_date_is_rejected(bad_date: str) -> None:
    """Caught at the boundary rather than sorted wrongly on a company page."""
    with pytest.raises(ValidationError):
        Post.model_validate(
            {
                "post_id": "abc",
                "source": "form",
                "url": "https://example.org/x",
                "title": "T",
                "text": "Body",
                "published_at": bad_date,
            }
        )


def test_post_dates_may_be_null() -> None:
    """A consented form submission has no update or scrape date."""
    post = Post.model_validate(
        {
            "post_id": "form-001",
            "source": "form",
            "url": "https://docs.google.com/forms/x",
            "title": "Interview experience",
            "text": "Body of the submission.",
        }
    )
    assert post.published_at is None
    assert post.updated_at is None
    assert post.scraped_at is None


@pytest.mark.parametrize("missing", ["post_id", "source", "url", "title", "text"])
def test_post_requires_its_identifying_fields(missing: str) -> None:
    payload = {
        "post_id": "abc",
        "source": "geeksforgeeks",
        "url": "https://example.org/x",
        "title": "T",
        "text": "Body",
    }
    del payload[missing]
    with pytest.raises(ValidationError):
        Post.model_validate(payload)


@pytest.mark.parametrize("bad_source", ["GeeksForGeeks", "gfg", "linkedin", ""])
def test_post_source_is_a_closed_set(bad_source: str) -> None:
    with pytest.raises(ValidationError):
        Post.model_validate(
            {
                "post_id": "abc",
                "source": bad_source,
                "url": "https://example.org/x",
                "title": "T",
                "text": "Body",
            }
        )


def test_post_ignores_a_pipeline_bookkeeping_field() -> None:
    """`clean.py` adds `word_count`; that is working data, not the contract."""
    post = Post.model_validate(
        {
            "post_id": "abc",
            "source": "geeksforgeeks",
            "url": "https://example.org/x",
            "title": "T",
            "text": "Body",
            "word_count": 412,
        }
    )
    assert "word_count" not in post.model_dump()


# --------------------------------------------------------------------------
# ExperienceRecord: extraction plus provenance
# --------------------------------------------------------------------------


def test_experience_record_carries_every_extraction_field() -> None:
    """It extends `ExtractionResult`, so nothing may be lost in the join."""
    assert set(ExtractionResult.model_fields) <= set(ExperienceRecord.model_fields)
    assert set(ExperienceRecord.model_fields) - set(ExtractionResult.model_fields) == {
        "post_id",
        "source",
        "year_source",
    }


def test_experience_record_validates_with_a_stated_year() -> None:
    record = ExperienceRecord.model_validate(
        minimal_extraction(
            post_id="fda118d63da3b306",
            source="geeksforgeeks",
            year=2023,
            year_source="stated",
        )
    )
    assert record.year_source is YearSource.STATED
    assert record.source is Source.GEEKSFORGEEKS


def test_year_taken_from_the_post_date_is_labelled_as_such() -> None:
    record = ExperienceRecord.model_validate(
        minimal_extraction(post_id="x", source="form", year=2024, year_source="post_date")
    )
    assert record.year_source is YearSource.POST_DATE


def test_no_year_means_no_year_source() -> None:
    record = ExperienceRecord.model_validate(minimal_extraction(post_id="x", source="form"))
    assert record.year is None
    assert record.year_source is None


def test_a_year_source_without_a_year_is_rejected() -> None:
    """Provenance for a year we do not have describes nothing."""
    with pytest.raises(ValidationError, match="year_source must be null"):
        ExperienceRecord.model_validate(
            minimal_extraction(post_id="x", source="form", year_source="stated")
        )


def test_a_year_without_a_source_is_rejected() -> None:
    """The frontend captions a year by its source, so it cannot be missing."""
    with pytest.raises(ValidationError, match="year_source is required"):
        ExperienceRecord.model_validate(
            minimal_extraction(post_id="x", source="form", year=2023)
        )


def test_a_discarded_year_takes_its_provenance_with_it() -> None:
    """A dropped year must not then fail the year/year_source consistency rule.

    Without this the leniency of `_plausible_year` would be pointless: the
    year nulls, `year_source` still says "stated", and the record is
    rejected anyway - the hard failure the null existed to avoid.
    """
    record = ExperienceRecord.model_validate(
        minimal_extraction(post_id="x", source="form", year=23, year_source="stated")
    )
    assert record.year is None
    assert record.year_source is None


def test_discarding_a_year_does_not_mutate_the_callers_payload() -> None:
    payload = minimal_extraction(post_id="x", source="form", year=23, year_source="stated")
    ExperienceRecord.model_validate(payload)
    assert payload["year_source"] == "stated"


def test_a_surviving_year_keeps_its_provenance() -> None:
    """The cleanup is narrow: a good year is untouched."""
    record = ExperienceRecord.model_validate(
        minimal_extraction(post_id="x", source="form", year=2023, year_source="stated")
    )
    assert record.year == 2023
    assert record.year_source is YearSource.STATED


def test_an_explicit_null_year_with_a_provenance_is_still_rejected() -> None:
    """Nothing was discarded here, so this is the caller contradicting itself."""
    with pytest.raises(ValidationError, match="year_source must be null"):
        ExperienceRecord.model_validate(
            minimal_extraction(post_id="x", source="form", year=None, year_source="stated")
        )


@pytest.mark.parametrize("missing", ["post_id", "source"])
def test_experience_record_requires_its_provenance(missing: str) -> None:
    payload = minimal_extraction(post_id="x", source="form")
    del payload[missing]
    with pytest.raises(ValidationError):
        ExperienceRecord.model_validate(payload)


# --------------------------------------------------------------------------
# The JSON Schema handed to the LLM
# --------------------------------------------------------------------------


def test_json_schema_describes_every_extraction_field() -> None:
    properties = extraction_json_schema()["properties"]
    assert set(properties) == set(ExtractionResult.model_fields)
    for name, spec in properties.items():
        assert spec.get("description"), f"{name} has no description for the prompt"


def test_json_schema_says_when_each_optional_field_is_null() -> None:
    """The null rule only holds if the prompt states it at each field."""
    properties = extraction_json_schema()["properties"]
    for name in ("company", "role", "year", "experience_level", "ctc_lpa", "location"):
        assert "null" in properties[name]["description"].lower(), name


def test_json_schema_forbids_extra_properties() -> None:
    """So a schema-constrained model cannot add a field the code then rejects."""
    assert extraction_json_schema()["additionalProperties"] is False


def test_json_schema_lists_the_enum_values_the_model_may_use() -> None:
    definitions = extraction_json_schema()["$defs"]
    assert definitions["RoundType"]["enum"] == ["aptitude", "coding", "technical", "hr", "other"]
    assert definitions["Outcome"]["enum"] == ["selected", "rejected", "unknown"]
    assert definitions["Difficulty"]["enum"] == ["easy", "medium", "hard"]
    assert definitions["ExperienceLevel"]["enum"] == ["intern", "fresher", "1-3", "3-7", "7+"]


def test_json_schema_keeps_developer_rationale_out_of_the_prompt() -> None:
    """Internal reasoning in the prompt is noise competing for the model's attention."""
    schema = extraction_json_schema()
    assert "CLAUDE.md" not in json.dumps(schema)
    assert "\n" not in schema["description"]
    for name, definition in schema["$defs"].items():
        assert "\n" not in definition.get("description", ""), name


def test_json_schema_text_is_valid_indented_json() -> None:
    text = extraction_json_schema_text()
    assert json.loads(text) == extraction_json_schema()
    assert "\n  " in text, "not indented, so unreadable in a prompt"
