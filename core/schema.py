"""The data shape, defined once.

Everything in this project is a transformation between two points: a scraped
post goes in, a structured record comes out, and a web page reads that
record. Three different layers therefore need to agree on exactly what a
"round" or a "CTC" is - the extraction prompt that asks an LLM for JSON, the
loader that writes SQLite rows, and the API that serves the frontend. When
each layer carries its own idea of the shape, the disagreements surface as
`KeyError` in production or, worse, as a field that quietly reads `None`
forever. So the shape lives here and nowhere else (CLAUDE.md rule 4), and the
models below are the only place a field name is spelled out.

Two of those three consumers deserve a note.

**The LLM.** `ExtractionResult` is not only a validator, it is also the
specification handed to the model: `extraction_json_schema()` renders it as
JSON Schema for the prompt. That is why every field carries a `description` -
the text is written for the model, and says what the field means and,
crucially, when to return `null`. The project's hardest rule is that unknown
values are `null` and never a guess (CLAUDE.md rule 5), and a model only
obeys that if the schema says so at each field.

**Posts on disk.** `Post` mirrors the records the pipeline already writes to
`data/clean/*.jsonl`, field for field. Dates are parsed into `date` /
`datetime` rather than kept as strings, because a malformed date is worth
catching at the boundary. The cost is that round-tripping needs
`model_dump(mode="json")`, not a bare `model_dump()`, to reproduce the exact
`"2023-10-09"` the file holds; a test pins that.

The validators here only ever *remove* information - they strip, drop blanks,
deduplicate, and replace an implausible number with `null`. None of them
fills a value in, because a schema that repairs its input teaches the layer
above that bad input is fine.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from enum import StrEnum
from typing import Annotated, Any, Final

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    model_validator,
)

# --------------------------------------------------------------------------
# Enums
#
# Every value is lower-case and stays short, because these strings are
# written by an LLM, stored in SQLite and compared in frontend code. A closed
# set means a typo ("Technical", "tech") is a validation error at the
# boundary instead of a filter that silently matches nothing.
# --------------------------------------------------------------------------


class Source(StrEnum):
    """Where a post came from.

    Closed on purpose: the display rules differ per source (scraped posts are
    shown as title, date, snippet and a link, never in full - CLAUDE.md rule
    7), so adding a source is a deliberate change here, not a free-text value
    that slips past review.
    """

    GEEKSFORGEEKS = "geeksforgeeks"
    FORM = "form"


class RoundType(StrEnum):
    """What kind of round this was.

    `other` exists so the model never has to force a bad fit; group
    discussions, machine coding and take-home assignments all land there.
    """

    APTITUDE = "aptitude"
    CODING = "coding"
    TECHNICAL = "technical"
    HR = "hr"
    OTHER = "other"


class Difficulty(StrEnum):
    """How hard something was, on the three-way scale the posts themselves use.

    One enum serves both a single round and the interview overall. The corpus
    writes "easy", "medium" and "hard" far more often than anything finer, so
    a wider scale would only invite the model to interpolate.
    """

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class ExperienceLevel(StrEnum):
    """Which experience band the role was aimed at.

    Bands rather than a year count, because posts say "fresher" or "2 YOE"
    and the site filters by band.
    """

    INTERN = "intern"
    FRESHER = "fresher"
    ONE_TO_THREE = "1-3"
    THREE_TO_SEVEN = "3-7"
    SEVEN_PLUS = "7+"


class Outcome(StrEnum):
    """Whether the candidate was selected.

    `unknown` is a real value here rather than `null`: most posts end without
    saying, so "we do not know" is the common case and giving it a name keeps
    every consumer from having to handle a missing field as well as a third
    state.
    """

    SELECTED = "selected"
    REJECTED = "rejected"
    UNKNOWN = "unknown"


class YearSource(StrEnum):
    """How `year` was arrived at.

    Worth recording because the two are not equally trustworthy: a year the
    post states is evidence, while the publication date is an inference that
    is wrong whenever someone writes up an interview months later. The
    frontend can show the first without a caveat and the second with one.
    """

    STATED = "stated"
    POST_DATE = "post_date"


# --------------------------------------------------------------------------
# Reusable field types
#
# An LLM returns "  " and "" where it means "nothing", and repeats itself
# across a list. Normalising that once, here, keeps the same three lines out
# of every model below.
# --------------------------------------------------------------------------

CTC_MIN_LPA: Final[float] = 0.5
CTC_MAX_LPA: Final[float] = 200.0

YEAR_MIN: Final[int] = 2000


def _strip_text(value: Any) -> Any:
    """Trim a string, leaving anything else for pydantic to reject."""
    return value.strip() if isinstance(value, str) else value


def _blank_to_none(value: Any) -> Any:
    """Turn an empty or whitespace-only string into `None`.

    "" and "unknown-as-empty-string" are the two ways a model signals a
    missing optional value; collapsing the first into `None` means consumers
    only ever test for `None`.
    """
    if isinstance(value, str):
        return value.strip() or None
    return value


def _dedupe_text_list(values: list[str]) -> list[str]:
    """Drop blanks and repeats from a list of short labels, keeping order.

    Matching is case-insensitive because "DP" and "dp" are one topic, but the
    *first* spelling is what survives: canonicalising names is
    `core/aliases.py`'s job (issue #10), and guessing at it here would mean
    two modules quietly competing to rename the same string.

    Order is kept because posts list rounds and topics in the order they
    happened, which is information the site displays.
    """
    seen: set[str] = set()
    kept: list[str] = []
    for value in values:
        text = value.strip()
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        kept.append(text)
    return kept


def _plausible_ctc(value: Any) -> float | None:
    """Keep a CTC only if it could be a salary in lakhs per annum, else `None`.

    Posts write compensation every imaginable way, and the model's job is to
    land on a number in LPA. The failures are systematic rather than random:
    a rupee figure copied verbatim (600000), a monthly stipend (0.1), a bare
    "45" that was really 4.5, a leftover unit ("5 LPA"). None of those can be
    corrected without guessing, so an out-of-range number is dropped to
    `None` instead of being rescaled - and `ctc_text` still holds whatever the
    post actually said, which is the honest thing to show.

    This is deliberately *not* a `ValidationError`: one odd salary should not
    throw away an otherwise good extraction of rounds and questions.
    """
    if value is None:
        return None
    # bool is an int subclass; True would otherwise sail through as 1.0.
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            value = float(text)
        except ValueError:
            # "5 LPA", "6-8", "negotiable": unparseable means unknown.
            return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not CTC_MIN_LPA <= number <= CTC_MAX_LPA:
        return None
    return number


def _max_plausible_year() -> int:
    """The latest year an interview could be described in, computed per call.

    One past the current year, because a post written in December about an
    offer for next year's intake is ordinary, not an error. Computed rather
    than pinned to a constant so the bound does not silently go stale and
    start rejecting this year's posts a few Januaries from now.
    """
    return date.today().year + 1


def _plausible_year(value: Any) -> int | None:
    """Keep a year only if an interview could have happened in it, else `None`.

    The same bargain as `_plausible_ctc`, for the same reason: the model's
    mistakes here are not random noise but recognisable junk - a two-digit
    year (23), a page number, a count of rounds, a timestamp in
    milliseconds, a year before this corpus existed. None of those can be
    repaired without guessing which digits were meant, and a wrong year is
    worse than no year because the site sorts and filters by it, so an
    out-of-range value is dropped to `None`.

    Not a `ValidationError`, again so that one bad field cannot discard an
    otherwise sound reading of the rounds and questions.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            value = int(text)
        except ValueError:
            return None
    elif isinstance(value, float):
        # 2023.0 is a year written sloppily; 2023.5 is not a year.
        if not value.is_integer():
            return None
        value = int(value)
    if not isinstance(value, int):
        return None
    if not YEAR_MIN <= value <= _max_plausible_year():
        return None
    return value


RequiredText = Annotated[str, BeforeValidator(_strip_text), Field(min_length=1)]
"""A string that must be there. Stripped; empty after stripping is an error."""

OptionalText = Annotated[str | None, BeforeValidator(_blank_to_none)]
"""A string that may be missing. Stripped; empty after stripping becomes `None`."""

TextList = Annotated[list[str], AfterValidator(_dedupe_text_list)]
"""A list of short labels: blanks dropped, repeats dropped, order kept."""

CtcLpa = Annotated[float | None, BeforeValidator(_plausible_ctc)]
"""A salary in lakhs per annum, or `None` if it is missing or implausible."""

PlausibleYear = Annotated[int | None, BeforeValidator(_plausible_year)]
"""A four-digit year, or `None` if it is missing or outside the plausible range."""


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------


class Round(BaseModel):
    """One stage of an interview process.

    A post's value to a student is mostly here: which rounds exist, what they
    cover and what was actually asked.
    """

    model_config = ConfigDict(extra="forbid")

    name: RequiredText = Field(
        description=(
            "The round as the post labels it, e.g. 'Online Assessment', "
            "'Round 2: DSA', 'HR Interview'. Never null: if the post "
            "describes a round at all it has something to call it, so use "
            "'Round 1', 'Round 2' and so on when no better label is given."
        )
    )
    type: RoundType = Field(
        description=(
            "Which kind of round this was. Never null - use 'other' when none "
            "of aptitude, coding, technical or hr fits, rather than guessing "
            "at the closest one."
        )
    )
    topics: TextList = Field(
        default_factory=list,
        description=(
            "Subjects the round covered, as short labels, e.g. 'dynamic "
            "programming', 'OOPS', 'DBMS'. An empty list means the post did "
            "not say what the round covered; do not infer topics from the "
            "questions."
        ),
    )
    questions: TextList = Field(
        default_factory=list,
        description=(
            "Questions actually asked, quoted or closely paraphrased from the "
            "post, one per entry. An empty list means the post listed none; "
            "never write a question the post does not contain."
        ),
    )
    difficulty: Difficulty | None = Field(
        default=None,
        description=(
            "How hard the post says this round was. Null means the post did "
            "not say - do not infer difficulty from the questions."
        ),
    )


class ExtractionResult(BaseModel):
    """What the LLM must return for a single post.

    `extra="forbid"` because this is the one place an LLM's output meets the
    code: a field name the model invented, or one it misspells, should stop
    the pipeline loudly rather than disappear and leave a column empty for
    the rest of the project's life.
    """

    model_config = ConfigDict(extra="forbid")

    is_interview_experience: bool = Field(
        description=(
            "True only if the post is a first-hand account of an interview or "
            "hiring process. False for syllabi, preparation guides, company "
            "profiles and job adverts. Never null; when this is false, every "
            "other field may be left empty or null."
        )
    )
    company: OptionalText = Field(
        default=None,
        description=(
            "The company that interviewed, as written in the post. Null when "
            "the post never names one."
        ),
    )
    role: OptionalText = Field(
        default=None,
        description=(
            "The role interviewed for, e.g. 'System Engineer', 'SDE Intern'. "
            "Null when the post does not say."
        ),
    )
    year: PlausibleYear = Field(
        default=None,
        description=(
            "The four-digit year the interview happened. Null when the post "
            "gives no year and none can be read off its publication date. "
            f"Years before {YEAR_MIN}, or later than the year after the "
            "current one, are treated as null - give a full year (2023), "
            "never a two-digit one (23)."
        ),
    )
    experience_level: ExperienceLevel | None = Field(
        default=None,
        description=(
            "Which experience band the role targeted. Null when the post "
            "gives no clue - an unstated level is not the same as 'fresher'."
        ),
    )
    rounds: list[Round] = Field(
        default_factory=list,
        description=(
            "Every round described, in the order the post presents them. An "
            "empty list means the post describes no distinct rounds."
        ),
    )
    overall_difficulty: Difficulty | None = Field(
        default=None,
        description=(
            "How hard the post says the process was overall. Null when it "
            "does not say; do not average the rounds' difficulties."
        ),
    )
    outcome: Outcome = Field(
        default=Outcome.UNKNOWN,
        description=(
            "Whether the candidate was selected. Use 'unknown' - not a "
            "guess - when the post does not say how it ended, which is the "
            "common case."
        ),
    )
    skills_mentioned: TextList = Field(
        default_factory=list,
        description=(
            "Technologies, languages and tools the post names, e.g. 'Java', "
            "'React', 'SQL'. An empty list means it names none."
        ),
    )
    ctc_lpa: CtcLpa = Field(
        default=None,
        description=(
            "Annual compensation as a number in lakhs per annum (LPA). For "
            "a range such as '6-8 LPA' give the lower bound, 6. Convert a "
            "plain annual rupee figure (600000) to LPA (6.0). Null when the "
            f"post gives no compensation. Values outside {CTC_MIN_LPA}-"
            f"{CTC_MAX_LPA} LPA are treated as null. A monthly stipend is "
            "NOT compensation for this field: never multiply it out to a "
            "year. An internship paying '10,000/month' has ctc_lpa null, "
            "with the stipend recorded verbatim in ctc_text."
        ),
    )
    ctc_text: OptionalText = Field(
        default=None,
        description=(
            "Any pay the post mentions, exactly as it words it, e.g. "
            "'6-8 LPA', 'CTC: 4-5 LPA + 25,000 relocation bonus', 'Training "
            "stipend: 10,000/month'. Kept alongside `ctc_lpa` so a range, a "
            "caveat or a monthly stipend is not lost to the single annual "
            "number, and so the site can show what was really written. This "
            "is where a monthly stipend belongs, and the only place it "
            "belongs. Null when the post mentions no pay at all."
        ),
    )
    location: OptionalText = Field(
        default=None,
        description=(
            "Where the job or interview was based, as written, e.g. "
            "'Hyderabad'. Null when the post does not say."
        ),
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "How well this extraction is supported by the post, from 0.0 to "
            "1.0. Low when the post is vague or hard to read. Never null: a "
            "missing confidence cannot be distinguished from a low one, and "
            "downstream filtering depends on it."
        ),
    )


class Post(BaseModel):
    """A post as the pipeline stores it, before any extraction.

    The fields are exactly those in `data/clean/*.jsonl`, so a line of that
    file validates as-is. `extra="ignore"` rather than `"forbid"` because
    pipeline steps add their own bookkeeping to a record - `clean.py` writes a
    `word_count` - and that is working data, not part of the agreed shape.
    Ignoring it lets a cleaned record validate here without promoting every
    intermediate column to a contract the backend has to honour.
    """

    model_config = ConfigDict(extra="ignore")

    post_id: RequiredText = Field(
        description="Stable id for the post, used to join extractions back to it. Never null."
    )
    source: Source = Field(description="Where the post came from. Never null.")
    url: RequiredText = Field(
        description=(
            "Canonical link to the original post. Never null: the site must "
            "always link back to the source rather than reproduce a post in "
            "full."
        )
    )
    title: RequiredText = Field(description="The post's title, cleaned. Never null.")
    text: RequiredText = Field(
        description=(
            "The post body after cleaning and anonymising. Never null. Never "
            "shown in full on the site - at most a 200-character snippet."
        )
    )
    published_at: date | None = Field(
        default=None,
        description=(
            "Date the post was published. Null when the source shows no date, "
            "which also means no year can be inferred from it."
        ),
    )
    updated_at: date | None = Field(
        default=None,
        description=(
            "Date the post was last edited at the source. Null when the "
            "source shows none, which usually means it was never edited."
        ),
    )
    scraped_at: datetime | None = Field(
        default=None,
        description=(
            "When this copy was fetched. Null for records that were not "
            "scraped, such as consented form submissions."
        ),
    )


class ExperienceRecord(ExtractionResult):
    """An extraction joined back to the post it came from.

    This is the row the database stores and the API serves: everything the
    LLM found, plus just enough provenance to show a source link and to say
    how sure we are of the year.
    """

    post_id: RequiredText = Field(
        description="The `post_id` of the post this was extracted from. Never null."
    )
    source: Source = Field(
        description="The `source` of that post, copied so a record stands alone. Never null."
    )
    year_source: YearSource | None = Field(
        default=None,
        description=(
            "Whether `year` was stated in the post or taken from its "
            "publication date. Null exactly when `year` is null - there is no "
            "provenance for a year we do not have."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _drop_provenance_for_a_discarded_year(cls, data: Any) -> Any:
        """Forget where a year came from once the year itself is dropped.

        `_plausible_year` nulls an implausible year instead of raising, so
        that one bad field does not cost a whole extraction. Without this
        hook that leniency would be undone a moment later: the year arrives
        as None, `year_source` still says "stated", and the check below
        rejects the record - exactly the hard failure the null was meant to
        avoid.

        The clearing is deliberately narrow. It fires only when the caller
        supplied a year that we then discarded, because provenance for a
        value we threw away describes nothing. A caller who sends a
        `year_source` with no year at all has contradicted itself rather
        than been overruled, and still gets the error.
        """
        if not isinstance(data, dict) or "year" not in data:
            return data
        raw_year = data.get("year")
        if raw_year is None or _plausible_year(raw_year) is not None:
            return data
        if data.get("year_source") is None:
            return data
        data = dict(data)  # never mutate the caller's payload
        data["year_source"] = None
        return data

    @model_validator(mode="after")
    def _year_source_matches_year(self) -> ExperienceRecord:
        """Keep `year` and `year_source` from disagreeing.

        The pair is only meaningful together: a `year_source` with no year
        describes nothing, and a year with no source is a number the frontend
        cannot caption. Catching it here beats finding half-provenanced rows
        in the database later.
        """
        if self.year is None and self.year_source is not None:
            raise ValueError("year_source must be null when year is null")
        if self.year is not None and self.year_source is None:
            raise ValueError("year_source is required when year is set")
        return self


class QuestionTag(BaseModel):
    """What one question in one round was about: a topic, and a technique.

    `Round.questions` is a list of strings and `Round.topics` belongs to the
    round, so the extracted records can say that a round covered Arrays and
    Two Pointers but not *which* question was the two-pointer array problem.
    This is that missing row, produced by `pipeline/tag_questions.py` as a
    separate cheap pass over `data/extracted/records.jsonl` - the extraction
    itself is not re-run and `ExtractionResult` is unchanged, so the records
    and the 50-post answer key stay valid.

    The three indices are the join back: `post_id` plus the position of the
    round in `rounds` and of the question in that round's `questions`, both
    counted from zero. Positions rather than the question's text, because the
    text is not unique (two posts ask "Reverse a linked list") and is not a
    stable key for a database row.

    `topic` and `pattern` are deliberately two fields and not one. A student
    drills down Arrays (42) -> Two Pointers (11) -> the questions, so the
    thing the data is held in and the technique that solves it are counted
    separately; a question may well have the first and not the second, and
    most non-coding questions have no second at all.

    Both are nullable and null is the common, correct answer for a question
    whose text does not make the answer clear. A guessed label is worse than
    no label here: these counts are what the company page charts and what the
    prep plan prioritises by, so one invented pattern per round would show a
    student a technique no interviewer asked about (CLAUDE.md rule 5).
    """

    model_config = ConfigDict(extra="forbid")

    post_id: RequiredText = Field(
        description="The `post_id` of the post the question came from. Never null."
    )
    round_index: int = Field(
        ge=0,
        description=(
            "Position of the round in the record's `rounds` list, counted "
            "from zero. Never null."
        ),
    )
    question_index: int = Field(
        ge=0,
        description=(
            "Position of the question in that round's `questions` list, "
            "counted from zero. Never null."
        ),
    )
    topic: OptionalText = Field(
        default=None,
        description=(
            "What the question is about, as one topic name from the topic "
            "list you were given - any category, so an HR or a DBMS question "
            "has a topic too. Null when the question text does not make it "
            "clear; never guess. A vague mention is still a topic: 'they "
            "asked an array question' is Arrays."
        ),
    )
    pattern: OptionalText = Field(
        default=None,
        description=(
            "The technique the question is meant to be solved with, as one "
            "name from the pattern list you were given, e.g. 'Pair with "
            "given sum in a sorted array' is Two Pointers. Null whenever the "
            "question text does not make the intended technique clear, which "
            "includes every question that is not a coding problem (HR, "
            "aptitude, core CS) and every vague mention of one ('a DP "
            "problem' names a topic, not a technique it reveals). Never "
            "guess, and never put a name here that is not on the pattern "
            "list."
        ),
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "How well the question's text supports the labels above, from "
            "0.0 to 1.0. Low for a one-word mention. Never null: a missing "
            "confidence cannot be distinguished from a low one, and "
            "downstream filtering depends on it."
        ),
    )


# --------------------------------------------------------------------------
# JSON Schema for the extraction prompt
# --------------------------------------------------------------------------


def _summary_line(text: str) -> str:
    """Return just the first line of a docstring."""
    return text.strip().splitlines()[0].strip()


def extraction_json_schema() -> dict[str, Any]:
    """Return `ExtractionResult` as JSON Schema, for the LLM prompt.

    Generated rather than hand-written in the prompt so the two can never
    drift: adding a field above adds it to the instructions the model gets,
    together with the `description` that says when to return null.

    Pydantic fills each object's `description` from the class docstring,
    which here carries the rationale a developer needs and the model does
    not - why an enum is three-valued, why `extra` is forbidden, which
    CLAUDE.md rule applies. Only the summary line of those is kept, so the
    prompt holds the field instructions (written for the model, and left
    exactly as spelled above) without paragraphs of internal reasoning
    competing with them for the model's attention.
    """
    schema = ExtractionResult.model_json_schema()
    if "description" in schema:
        schema["description"] = _summary_line(schema["description"])
    for definition in schema.get("$defs", {}).values():
        if "description" in definition:
            definition["description"] = _summary_line(definition["description"])
    return schema


def extraction_json_schema_text(indent: int = 2) -> str:
    """Return `extraction_json_schema()` as the string to paste into a prompt."""
    return json.dumps(extraction_json_schema(), indent=indent, sort_keys=False)


if __name__ == "__main__":
    # `python -m core.schema` prints the contract, which is the quickest way
    # to see what a prompt change actually sends. print, not logging: this is
    # CLI output.
    print(extraction_json_schema_text())
