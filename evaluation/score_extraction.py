"""Score an extraction against the hand-labelled answer key, field by field.

One number ("the extractor is 90% accurate") hides everything worth knowing:
which fields it gets right, whether it is right because it answered well or
because it answered `null` on a field that is usually null, and whether the
difference from another extractor is bigger than the noise of a 50-post
sample. So this module reports per field, with the gold value distribution
beside each score and a 95% interval around it, and the headline is defined
below rather than left to the reader to guess at.

How each kind of field is compared, and why:

**Scalar fields** are compared for equality, with `null` a value like any
other: an extractor that answers `"fresher"` where the key says `null` is
wrong, and so is one that answers `null` where the key says `"fresher"`.
Text-valued fields (`company`, `role`, `ctc_text`, `location`) are compared
through `core.aliases.alias_key`, so case, spacing and punctuation do not
count as errors, and `company` is normalised first so "TCS" and "Tata
Consultancy Services" are one answer. Those are the only tolerances; `role`
in particular is strict, and "SDE" against "Software Development Engineer"
counts as a miss. The strictness is reported, not hidden - see
`docs/evaluation.md`.

**`year` is read as the extractor answered it, not as the pipeline stored
it.** `pipeline/extract.py` fills an empty year from the post's publication
date and marks it `year_source="post_date"`. The key labels `year` as the
year the *post states* (the model is never shown the date), so a post-date
year is scored as the `null` the model actually answered. Without this the
LLM would be marked wrong for a value it did not produce.

**List fields** (`topics`, `questions`, `skills_mentioned`) get precision,
recall and F1 rather than accuracy, because "right" is not a yes/no for a
list: an extractor that finds 3 of 5 topics and invents 2 more is a different
animal from one that finds 3 and stops, and only the P/R split tells them
apart. Items are paired by greedy best-match (`match_items`), so nothing is
counted twice.

* `topics` and `skills_mentioned` match **exactly** after alias
  normalisation. That is fair because both sides draw on the same closed
  vocabulary (`config/*.yaml`, shown to the model in the prompt and used by
  the baseline's scan), so a near-miss there is a real disagreement about
  which subject the post named.
* `questions` match on **token F1 at or above a threshold**, because the key
  holds a human's one-line summary of a question and any extractor writes its
  own - exact string equality would score every extractor near zero and
  measure paraphrase, not extraction. The threshold is arbitrary, so the
  report carries both a lenient and a strict one (`QUESTION_THRESHOLD`,
  `QUESTION_THRESHOLD_STRICT`) and the doc quotes both; a result that only
  holds at the lenient threshold is not a result.

**Rounds** are aligned by position, which is what the schema promises (both
the labeller and the model list rounds in the order the post presents them)
and all that can be done without a second matching heuristic on top. Three
numbers come out of it: whether the *number* of rounds is right, and `type`
and `name` accuracy over the aligned pairs. `name` is compared leniently, as
the labelling guide asks (5.1), and `type` exactly. Where the two extractors
disagree on how many rounds a post had, the aligned pairs are the overlap, so
`type` and `name` are scored on fewer than the full set and the `n` column
says so.

**`confidence` is not scored at all.** The key holds 0.9 on all 50 posts (see
docs/labelling-guide.md section 9), so it carries no information: scoring it
would reward an extractor for being uniformly confident and tell nobody
anything.

**The headline.** `field_level_score` is the unweighted mean of every row in
the table - the ten scalar fields, the three round numbers and the three list
F1s. Unweighted because there is no principled weighting available (what is a
topic worth against an outcome?), and stated plainly so anyone can re-weight
from the rows, which are all printed. Rounds therefore contribute three rows
of sixteen and the list fields three more, which is roughly where the value
of a post lies.

Usage:
    python -m evaluation.score_extraction \
        --gold evaluation/labelled/real_gold_50.jsonl \
        --pred llm=data/extracted/gold50_records.jsonl \
        --pred rules=data/extracted/gold50_rule_baseline.jsonl \
        --pred null=data/extracted/gold50_null_baseline.jsonl \
        --markdown --errors 5

`--markdown` prints the comparison table for `docs/evaluation.md`; `--errors
N` prints up to N disagreements per field per extractor, which is how the
example errors in that document were chosen; `--json` writes the whole report
for a diff against a later run.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from pydantic import ValidationError

from core.aliases import alias_key, normalise_company, normalise_skill, normalise_topic
from core.schema import ExtractionResult, Round
from pipeline.io import read_jsonl

log = logging.getLogger(__name__)

#: Token F1 at which two question strings are called the same question. A
#: human summary ("Reverse a linked list in groups of k") and a model's
#: ("Reverse a linked list in groups of size k") share most of their content
#: words, while two different questions from one round rarely do. 0.5 is a
#: judgement call, which is why the strict figure below is reported with it.
QUESTION_THRESHOLD: Final[float] = 0.5

#: The sceptical reading of the same data. If a comparison only survives at
#: `QUESTION_THRESHOLD`, the doc has to say so.
QUESTION_THRESHOLD_STRICT: Final[float] = 0.8

#: Token F1 at which two topic labels are called the same subject, for the
#: lenient reading reported beside the exact one. 43% of the key's topic
#: labels are names `config/topics.yaml` does not contain (the labeller is
#: told to fall back to the post's own wording), so exact matching measures
#: agreement on wording as much as on reading: "Aptitude" against
#: "Quantitative Aptitude" is a naming difference, not a misread round. Both
#: numbers are reported because neither alone is the truth.
TOPIC_LENIENT_THRESHOLD: Final[float] = 0.5

#: Token F1 at which two round names are called the same round label. Lenient
#: on purpose: the guide (5.1) says the name is the field to compare most
#: leniently, since "Round 2: DSA" and "Technical Round 2" are the same stage
#: under two headings and nothing downstream depends on which wording won.
ROUND_NAME_THRESHOLD: Final[float] = 0.5

#: Tolerance on `ctc_lpa`, in lakhs. Not zero because the field is a float
#: parsed from text on both sides and 6.0 against 6.0 must not depend on
#: binary representation; small enough that 6.0 against 6.5 is still a miss.
CTC_TOLERANCE: Final[float] = 0.01

#: Words dropped before comparing two questions. Only true function words: a
#: longer list would start deciding that "difference between" and "compare"
#: are the same question, which is the scorer taking over the extractor's job.
_STOPWORDS: Final[frozenset[str]] = frozenset(
    """a an the and or of to in on for with about from is are was were be been
    do does did i me my we our you your he she it they them this that these
    those there here what which who whom how why when where then than so as at
    by if into out up down over under again further once not no nor can could
    will would shall should may might must have has had having also any some
    such only own same too very s t just because while during before after""".split()
)

_TOKEN: Final[re.Pattern[str]] = re.compile(r"[a-z0-9+#]+")

#: The value printed for a field nobody answered. Spelled once so the table,
#: the error list and the JSON agree.
NULL: Final[str] = "null"


# --------------------------------------------------------------------------
# Readings: one extraction of one post, from the key or from a predictions file
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Reading:
    """One post's extraction, from either side of the comparison.

    `year_source` is carried because it changes what `year` means (see the
    module docstring), and `missing` because "no prediction row for this post"
    has to be distinguishable from "predicted nothing" in the summary even
    though both are scored the same way: a missing file path would otherwise
    read as a terrible extractor.
    """

    post_id: str
    extraction: ExtractionResult
    year_source: str | None = None
    missing: bool = False

    @property
    def rounds(self) -> list[Round]:
        return list(self.extraction.rounds)


#: Fields of `ExperienceRecord` that are provenance rather than extraction.
#: Stripped before validating a prediction row, because `ExtractionResult`
#: forbids extras - and they are not scored: `post_id` is the join key,
#: `source` is copied from the post, `year_source` is handled separately.
_PROVENANCE: Final[frozenset[str]] = frozenset({"post_id", "source", "year_source"})

EMPTY_EXTRACTION: Final[Mapping[str, Any]] = {
    "is_interview_experience": False,
    "outcome": "unknown",
    "confidence": 0.0,
}


def _empty_reading(post_id: str) -> Reading:
    """The reading used for a post with no prediction row: nothing answered."""
    return Reading(
        post_id=post_id,
        extraction=ExtractionResult.model_validate(dict(EMPTY_EXTRACTION)),
        missing=True,
    )


def load_gold(path: Path) -> list[Reading]:
    """Read the answer key, in file order.

    Every `label` is validated as `ExtractionResult`, so a key with a typo'd
    enum or a renamed field fails here rather than becoming a permanent
    disagreement that looks like an extractor error.
    """
    readings: list[Reading] = []
    for row in read_jsonl(path):
        post_id = row.get("post_id")
        label = row.get("label")
        if not isinstance(post_id, str) or not post_id or not isinstance(label, dict):
            raise ValueError(f"{path}: a line has no post_id or no label object")
        try:
            extraction = ExtractionResult.model_validate(label)
        except ValidationError as exc:
            raise ValueError(f"{path}: label for {post_id} is not a valid ExtractionResult: {exc}") from exc
        readings.append(Reading(post_id=post_id, extraction=extraction))
    if not readings:
        raise ValueError(f"{path}: no labelled posts")
    return readings


def load_predictions(path: Path) -> dict[str, Reading]:
    """Read a predictions JSONL, keyed by post_id.

    Accepts both shapes the project writes: `ExperienceRecord` rows from
    `pipeline/extract.py` and from `evaluation/rule_baseline.py`. Rows for
    posts outside the key are kept here and ignored by the scorer, so the full
    `data/extracted/records.jsonl` can be scored directly against the key
    without being filtered first.

    A duplicate `post_id` keeps the last row: `pipeline/extract.py` appends,
    and a file that was resumed after a partial write can hold a post twice.
    """
    predictions: dict[str, Reading] = {}
    for row in read_jsonl(path):
        post_id = row.get("post_id")
        if not isinstance(post_id, str) or not post_id:
            log.warning("%s: skipping a row with no post_id", path)
            continue
        payload = {key: value for key, value in row.items() if key not in _PROVENANCE}
        try:
            extraction = ExtractionResult.model_validate(payload)
        except ValidationError as exc:
            raise ValueError(f"{path}: prediction for {post_id} does not validate: {exc}") from exc
        year_source = row.get("year_source")
        predictions[post_id] = Reading(
            post_id=post_id,
            extraction=extraction,
            year_source=year_source if isinstance(year_source, str) else None,
        )
    return predictions


# --------------------------------------------------------------------------
# Comparing values
# --------------------------------------------------------------------------


def _text_key(value: Any) -> str | None:
    """Reduce a text value to the form two spellings are compared in."""
    if value is None:
        return None
    return alias_key(str(value))


def same_value(gold: Any, predicted: Any) -> bool:
    """Equality for enums, booleans and integers, with `null` a value."""
    return gold == predicted


def same_text(gold: Any, predicted: Any) -> bool:
    """Equality for free text, ignoring case, spacing and punctuation."""
    return _text_key(gold) == _text_key(predicted)


def _normalised_text_match(normalise: Callable[[str], str]) -> Callable[[Any, Any], bool]:
    """Text equality after `normalise`, for fields with a canonical vocabulary."""

    def compare(gold: Any, predicted: Any) -> bool:
        if gold is None or predicted is None:
            return gold is None and predicted is None
        return _text_key(normalise(str(gold))) == _text_key(normalise(str(predicted)))

    return compare


def same_number(gold: Any, predicted: Any) -> bool:
    """Equality for `ctc_lpa`, within `CTC_TOLERANCE`."""
    if gold is None or predicted is None:
        return gold is None and predicted is None
    return abs(float(gold) - float(predicted)) <= CTC_TOLERANCE


def tokens(text: str) -> frozenset[str]:
    """Content words of a string, for token-F1 similarity."""
    return frozenset(
        token for token in _TOKEN.findall(alias_key(text)) if token not in _STOPWORDS
    )


def token_f1(left: str, right: str) -> float:
    """F1 over the content words of two strings, 0.0 to 1.0.

    F1 rather than overlap or Jaccard because the two failure modes have to
    cost something: a prediction that is one word of the gold question scores
    low on recall, and one that is a whole paragraph containing it scores low
    on precision. A string whose every word is a stopword has no content to
    compare, and scores 0.0 rather than raising.
    """
    left_tokens, right_tokens = tokens(left), tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    shared = len(left_tokens & right_tokens)
    if shared == 0:
        return 0.0
    precision = shared / len(right_tokens)
    recall = shared / len(left_tokens)
    return 2 * precision * recall / (precision + recall)


def exact_similarity(normalise: Callable[[str], str]) -> Callable[[str, str], float]:
    """Similarity that is 1.0 for the same canonical name and 0.0 otherwise."""

    def similarity(left: str, right: str) -> float:
        return float(_text_key(normalise(left)) == _text_key(normalise(right)))

    return similarity


# --------------------------------------------------------------------------
# Matching two lists of strings
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Match:
    """The result of pairing a gold list with a predicted list."""

    true_positives: int
    false_positives: int
    false_negatives: int
    #: Predicted items that matched nothing, and gold items nothing matched.
    #: Kept because the example errors in `docs/evaluation.md` are chosen from
    #: them, and a count alone cannot say what an extractor invented.
    spurious: tuple[str, ...] = ()
    missed: tuple[str, ...] = ()

    @property
    def precision(self) -> float | None:
        predicted = self.true_positives + self.false_positives
        return self.true_positives / predicted if predicted else None

    @property
    def recall(self) -> float | None:
        gold = self.true_positives + self.false_negatives
        return self.true_positives / gold if gold else None

    @property
    def f1(self) -> float | None:
        precision, recall = self.precision, self.recall
        if precision is None or recall is None or precision + recall == 0:
            return None if precision is None or recall is None else 0.0
        return 2 * precision * recall / (precision + recall)


def match_items(
    gold: Sequence[str],
    predicted: Sequence[str],
    similarity: Callable[[str, str], float],
    threshold: float,
) -> Match:
    """Pair gold items with predicted ones, greedily, best similarity first.

    Greedy rather than optimal (Hungarian) matching: the lists here are a
    handful of items long, the pairs that matter are the obvious ones, and a
    dependency on scipy for a baseline comparison is not worth it (CLAUDE.md
    rule 9). Greedy can in principle pick a pair that blocks a better one; at
    these sizes the difference is a single item in a rare post, and the
    direction of the error is to under-count matches, which favours neither
    side of the comparison.

    Each item is used at most once, so repeating a true topic five times
    cannot earn five true positives.
    """
    pairs = sorted(
        (
            (similarity(gold_item, predicted_item), gold_index, predicted_index)
            for gold_index, gold_item in enumerate(gold)
            for predicted_index, predicted_item in enumerate(predicted)
            if similarity(gold_item, predicted_item) >= threshold
        ),
        key=lambda pair: (-pair[0], pair[1], pair[2]),
    )
    used_gold: set[int] = set()
    used_predicted: set[int] = set()
    for _, gold_index, predicted_index in pairs:
        if gold_index in used_gold or predicted_index in used_predicted:
            continue
        used_gold.add(gold_index)
        used_predicted.add(predicted_index)
    return Match(
        true_positives=len(used_gold),
        false_positives=len(predicted) - len(used_predicted),
        false_negatives=len(gold) - len(used_gold),
        spurious=tuple(
            item for index, item in enumerate(predicted) if index not in used_predicted
        ),
        missed=tuple(item for index, item in enumerate(gold) if index not in used_gold),
    )


# --------------------------------------------------------------------------
# Field definitions
# --------------------------------------------------------------------------


def _year_as_answered(reading: Reading) -> int | None:
    """`year` as the extractor answered it. See the module docstring."""
    if reading.year_source == "post_date":
        return None
    return reading.extraction.year


@dataclass(frozen=True)
class ScalarField:
    """A field compared for equality, one answer per post."""

    name: str
    read: Callable[[Reading], Any]
    equal: Callable[[Any, Any], bool]


@dataclass(frozen=True)
class ListField:
    """A field compared as a set of short strings, one set per post."""

    name: str
    read: Callable[[Reading], list[str]]
    similarity: Callable[[str, str], float]
    threshold: float


def _all_topics(reading: Reading) -> list[str]:
    """Every topic the extraction names, across all rounds.

    Pooled per post rather than scored per round because rounds are only
    aligned by position: a post the extractor split into two rounds where the
    key has one would otherwise lose every topic in it twice over, which
    measures the round split a second time instead of the topics.
    """
    return [topic for round_ in reading.rounds for topic in round_.topics]


def _all_questions(reading: Reading) -> list[str]:
    """Every question the extraction names, across all rounds. Pooled as above."""
    return [question for round_ in reading.rounds for question in round_.questions]


SCALAR_FIELDS: Final[tuple[ScalarField, ...]] = (
    ScalarField("is_interview_experience", lambda r: r.extraction.is_interview_experience, same_value),
    ScalarField("company", lambda r: r.extraction.company, _normalised_text_match(normalise_company)),
    ScalarField("role", lambda r: r.extraction.role, same_text),
    ScalarField("year", _year_as_answered, same_value),
    ScalarField("experience_level", lambda r: r.extraction.experience_level, same_value),
    ScalarField("overall_difficulty", lambda r: r.extraction.overall_difficulty, same_value),
    ScalarField("outcome", lambda r: r.extraction.outcome, same_value),
    ScalarField("ctc_lpa", lambda r: r.extraction.ctc_lpa, same_number),
    ScalarField("ctc_text", lambda r: r.extraction.ctc_text, same_text),
    ScalarField("location", lambda r: r.extraction.location, same_text),
    ScalarField("rounds (count)", lambda r: len(r.rounds), same_value),
)

LIST_FIELDS: Final[tuple[ListField, ...]] = (
    ListField("topics", _all_topics, exact_similarity(normalise_topic), 1.0),
    ListField("questions", _all_questions, token_f1, QUESTION_THRESHOLD),
    ListField(
        "skills_mentioned",
        lambda r: list(r.extraction.skills_mentioned),
        exact_similarity(normalise_skill),
        1.0,
    ),
)

#: The same two list fields read differently - questions at the sceptical
#: threshold, topics at the lenient one. Reported beside the table rather than
#: in it, because each is a field the table already scores and summing it into
#: the headline would count that field twice.
EXTRA_FIELDS: Final[tuple[ListField, ...]] = (
    ListField("questions (strict)", _all_questions, token_f1, QUESTION_THRESHOLD_STRICT),
    ListField("topics (lenient)", _all_topics, token_f1, TOPIC_LENIENT_THRESHOLD),
)


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------


def wilson_interval(correct: int, total: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% confidence interval for a proportion, or `None` for an empty count.

    Wilson rather than the textbook normal interval because n is 50 and the
    proportions are near 0 and 1, where the normal interval runs past 100% and
    stops being a statement about anything. The labelling guide asks for the
    interval to be reported (section 7); this is it.
    """
    if total <= 0:
        return None
    proportion = correct / total
    denominator = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    spread = (
        z
        * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
        / denominator
    )
    return max(0.0, centre - spread), min(1.0, centre + spread)


@dataclass(frozen=True)
class Disagreement:
    """One field of one post where an extractor and the key differ."""

    post_id: str
    field: str
    gold: str
    predicted: str


@dataclass(frozen=True)
class ScalarResult:
    """Accuracy of one scalar field over the whole key."""

    name: str
    correct: int
    total: int
    interval: tuple[float, float] | None
    #: Gold values and their counts, most common first. The guide (section 7)
    #: asks for this beside the score: 92% on a field that is `null` 46 times
    #: out of 50 is a measure of restraint, not of reading.
    distribution: tuple[tuple[str, int], ...]

    @property
    def score(self) -> float:
        return self.correct / self.total if self.total else 0.0


@dataclass(frozen=True)
class ListResult:
    """Precision, recall and F1 of one list field, pooled over the whole key."""

    name: str
    match: Match
    #: Gold and predicted item counts, so a tiny F1 on two items is not read
    #: as a tiny F1 on four hundred.
    gold_items: int
    predicted_items: int

    @property
    def score(self) -> float:
        return self.match.f1 or 0.0


@dataclass
class Report:
    """Everything the scorer found about one extractor."""

    name: str
    posts: int
    missing: int
    scalars: list[ScalarResult] = field(default_factory=list)
    lists: list[ListResult] = field(default_factory=list)
    extras: list[ListResult] = field(default_factory=list)
    disagreements: list[Disagreement] = field(default_factory=list)
    #: How many predicted years came from the post's publication date and are
    #: therefore scored as the `null` the extractor answered.
    year_from_post_date: int = 0

    @property
    def rows(self) -> list[ScalarResult | ListResult]:
        """Every row that counts towards the headline, in table order."""
        return [*self.scalars, *self.lists]

    @property
    def field_level_score(self) -> float:
        """Unweighted mean of every row's score. See the module docstring."""
        rows = self.rows
        return sum(row.score for row in rows) / len(rows) if rows else 0.0


def _describe(value: Any) -> str:
    """Render a field value for the table, the error list and the JSON."""
    if value is None:
        return NULL
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _aligned_rounds(
    gold: Reading, predicted: Reading
) -> list[tuple[Round, Round]]:
    """Pair gold rounds with predicted ones by position. See the module docstring."""
    return list(zip(gold.rounds, predicted.rounds, strict=False))


def score(
    name: str,
    gold_readings: Sequence[Reading],
    predictions: Mapping[str, Reading],
) -> Report:
    """Score one predictions file against the key and return the whole report."""
    report = Report(name=name, posts=len(gold_readings), missing=0)
    pairs: list[tuple[Reading, Reading]] = []
    for gold in gold_readings:
        predicted = predictions.get(gold.post_id)
        if predicted is None:
            predicted = _empty_reading(gold.post_id)
            report.missing += 1
        if predicted.year_source == "post_date":
            report.year_from_post_date += 1
        pairs.append((gold, predicted))

    for scalar in SCALAR_FIELDS:
        correct = 0
        counts: dict[str, int] = {}
        for gold, predicted in pairs:
            gold_value = scalar.read(gold)
            predicted_value = scalar.read(predicted)
            counts[_describe(gold_value)] = counts.get(_describe(gold_value), 0) + 1
            if scalar.equal(gold_value, predicted_value):
                correct += 1
            else:
                report.disagreements.append(
                    Disagreement(
                        post_id=gold.post_id,
                        field=scalar.name,
                        gold=_describe(gold_value),
                        predicted=_describe(predicted_value),
                    )
                )
        report.scalars.append(
            ScalarResult(
                name=scalar.name,
                correct=correct,
                total=len(pairs),
                interval=wilson_interval(correct, len(pairs)),
                distribution=tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
            )
        )

    report.scalars.extend(_score_round_fields(pairs, report))

    for list_field in LIST_FIELDS:
        report.lists.append(_score_list_field(list_field, pairs, report))
    for list_field in EXTRA_FIELDS:
        report.extras.append(_score_list_field(list_field, pairs, report))
    return report


def _score_round_fields(
    pairs: Sequence[tuple[Reading, Reading]], report: Report
) -> list[ScalarResult]:
    """Accuracy of `type` and `name` over position-aligned rounds."""
    results: list[ScalarResult] = []
    for label, read, equal in (
        ("round type (aligned)", lambda r: r.type.value, same_value),
        ("round name (aligned)", lambda r: r.name, _loose_name_match),
    ):
        correct = 0
        total = 0
        counts: dict[str, int] = {}
        for gold, predicted in pairs:
            for gold_round, predicted_round in _aligned_rounds(gold, predicted):
                total += 1
                gold_value = read(gold_round)
                predicted_value = read(predicted_round)
                counts[_describe(gold_value)] = counts.get(_describe(gold_value), 0) + 1
                if equal(gold_value, predicted_value):
                    correct += 1
                else:
                    report.disagreements.append(
                        Disagreement(
                            post_id=gold.post_id,
                            field=label,
                            gold=_describe(gold_value),
                            predicted=_describe(predicted_value),
                        )
                    )
        results.append(
            ScalarResult(
                name=label,
                correct=correct,
                total=total,
                interval=wilson_interval(correct, total),
                distribution=tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
            )
        )
    return results


def _loose_name_match(gold: Any, predicted: Any) -> bool:
    """Do two round labels name the same stage? See `ROUND_NAME_THRESHOLD`."""
    if gold is None or predicted is None:
        return gold is None and predicted is None
    return token_f1(str(gold), str(predicted)) >= ROUND_NAME_THRESHOLD


def _score_list_field(
    list_field: ListField, pairs: Sequence[tuple[Reading, Reading]], report: Report
) -> ListResult:
    """Pool one list field over every post and return its micro P/R/F1.

    Micro (one pooled count) rather than macro (mean of per-post F1s) because
    a post with one topic would otherwise weigh as much as a post with twenty,
    and the question the site asks is "of all the topics we show, how many are
    real".
    """
    true_positives = false_positives = false_negatives = 0
    gold_items = predicted_items = 0
    for gold, predicted in pairs:
        gold_list = list_field.read(gold)
        predicted_list = list_field.read(predicted)
        gold_items += len(gold_list)
        predicted_items += len(predicted_list)
        match = match_items(
            gold_list, predicted_list, list_field.similarity, list_field.threshold
        )
        true_positives += match.true_positives
        false_positives += match.false_positives
        false_negatives += match.false_negatives
        for item in match.spurious:
            report.disagreements.append(
                Disagreement(
                    post_id=gold.post_id,
                    field=f"{list_field.name} (invented)",
                    gold="-",
                    predicted=item,
                )
            )
        for item in match.missed:
            report.disagreements.append(
                Disagreement(
                    post_id=gold.post_id,
                    field=f"{list_field.name} (missed)",
                    gold=item,
                    predicted="-",
                )
            )
    return ListResult(
        name=list_field.name,
        match=Match(
            true_positives=true_positives,
            false_positives=false_positives,
            false_negatives=false_negatives,
        ),
        gold_items=gold_items,
        predicted_items=predicted_items,
    )


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------


def _percent(value: float | None) -> str:
    """Format a proportion as a percentage, or "n/a" when there is none."""
    return "n/a" if value is None else f"{value * 100:.0f}%"


def _interval(result: ScalarResult) -> str:
    """Format a Wilson interval as a percentage range."""
    if result.interval is None:
        return ""
    low, high = result.interval
    return f" ({low * 100:.0f}-{high * 100:.0f})"


def _distribution(result: ScalarResult, limit: int = 3) -> str:
    """Format the gold value distribution, most common first."""
    shown = ", ".join(f"{value} {count}" for value, count in result.distribution[:limit])
    if len(result.distribution) > limit:
        shown += f", +{len(result.distribution) - limit} more"
    return shown


def format_report(report: Report) -> str:
    """The plain-text report for one extractor."""
    lines = [
        f"== {report.name}",
        f"posts scored:        {report.posts}",
    ]
    if report.missing:
        lines.append(f"no prediction row:   {report.missing} (scored as answering nothing)")
    if report.year_from_post_date:
        lines.append(
            f"year from post date: {report.year_from_post_date} "
            "(scored as the null the extractor answered)"
        )
    lines.append(f"field-level score:   {_percent(report.field_level_score)}")
    lines.append("")
    lines.append(f"{'field':<24}{'n':>5}  {'score':>7}  gold values")
    for result in report.scalars:
        lines.append(
            f"{result.name:<24}{result.total:>5}  "
            f"{_percent(result.score):>7}  {_distribution(result)}"
        )
    for result in (*report.lists, *report.extras):
        lines.append(
            f"{result.name:<24}{result.gold_items:>5}  "
            f"{_percent(result.score):>7}  "
            f"P {_percent(result.match.precision)} R {_percent(result.match.recall)}, "
            f"{result.predicted_items} predicted"
        )
    return "\n".join(lines)


def format_markdown(reports: Sequence[Report]) -> str:
    """The comparison table, for pasting into `docs/evaluation.md`.

    One row per field, one column per extractor, the gold distribution in its
    own column so no score is read without it. Accuracy rows carry their
    Wilson interval; F1 rows carry precision and recall underneath in the same
    cell, because an F1 without them hides whether an extractor invents or
    omits.
    """
    names = [report.name for report in reports]
    header = f"| Field | Metric | n | Gold values | {' | '.join(names)} |"
    divider = "|---|---|---|---|" + "---|" * len(names)
    lines = [header, divider]

    first = reports[0]
    for index, result in enumerate(first.scalars):
        scored = [report.scalars[index] for report in reports]
        # The round rows are scored over aligned pairs, so their denominator
        # depends on how many rounds the extractor found: an extractor that
        # reported no rounds at all has nothing aligned. Quoting one `n` for
        # the row would then attribute the first column's denominator to every
        # column, so when they differ each cell carries its own.
        shared_total = len({one.total for one in scored}) == 1
        cells = [
            f"{_percent(one.score)}{_interval(one)}"
            + ("" if shared_total else f" (n={one.total})")
            for one in scored
        ]
        lines.append(
            f"| `{result.name}` | accuracy | {result.total if shared_total else 'varies'} | "
            f"{_distribution(result)} | {' | '.join(cells)} |"
        )
    for attribute, metric in (("lists", "P/R/F1"), ("extras", "P/R/F1, not in the score")):
        for index, result in enumerate(getattr(first, attribute)):
            cells = [
                f"F1 {_percent(one.score)}<br>P {_percent(one.match.precision)} "
                f"R {_percent(one.match.recall)}"
                for one in (getattr(report, attribute)[index] for report in reports)
            ]
            lines.append(
                f"| `{result.name}` | {metric} | {result.gold_items} labelled | "
                f"— | {' | '.join(cells)} |"
            )
    cells = [_percent(report.field_level_score) for report in reports]
    lines.append(
        f"| **field-level score** | mean of the {len(first.rows)} scored rows "
        f"| | | {' | '.join(cells)} |"
    )
    return "\n".join(lines)


def format_disagreements(report: Report, limit: int) -> str:
    """Up to `limit` disagreements per field, for choosing example errors."""
    lines = [f"== {report.name}: disagreements (up to {limit} per field)"]
    seen: dict[str, int] = {}
    for item in report.disagreements:
        shown = seen.get(item.field, 0)
        if shown >= limit:
            continue
        seen[item.field] = shown + 1
        lines.append(
            f"  {item.post_id}  {item.field}\n"
            f"      gold: {item.gold}\n"
            f"      pred: {item.predicted}"
        )
    return "\n".join(lines)


def report_as_dict(report: Report) -> dict[str, Any]:
    """The report as JSON, for `--json` and for diffing two runs."""
    return {
        "name": report.name,
        "posts": report.posts,
        "missing_predictions": report.missing,
        "year_from_post_date": report.year_from_post_date,
        "field_level_score": report.field_level_score,
        "scalar_fields": [
            {
                "field": result.name,
                "correct": result.correct,
                "total": result.total,
                "accuracy": result.score,
                "wilson_95": list(result.interval) if result.interval else None,
                "gold_distribution": dict(result.distribution),
            }
            for result in report.scalars
        ],
        "list_fields": [
            {
                "field": result.name,
                "gold_items": result.gold_items,
                "predicted_items": result.predicted_items,
                "true_positives": result.match.true_positives,
                "false_positives": result.match.false_positives,
                "false_negatives": result.match.false_negatives,
                "precision": result.match.precision,
                "recall": result.match.recall,
                "f1": result.match.f1,
            }
            for result in (*report.lists, *report.extras)
        ],
    }


def _parse_pred(argument: str) -> tuple[str, Path]:
    """Parse a `NAME=PATH` argument, defaulting the name to the file stem."""
    name, separator, path = argument.partition("=")
    if not separator:
        return Path(name).stem, Path(name)
    if not name or not path:
        raise argparse.ArgumentTypeError(f"--pred expects NAME=PATH, got {argument!r}")
    return name, Path(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Score extractions against the hand-labelled answer key, field by field.",
    )
    parser.add_argument("--gold", type=Path, required=True, help="the answer key, e.g. evaluation/labelled/real_gold_50.jsonl")
    parser.add_argument("--pred", action="append", default=[], metavar="NAME=PATH", help="a predictions JSONL and the name to show it under; repeat for a comparison")
    parser.add_argument("--markdown", action="store_true", help="also print the comparison table for docs/evaluation.md")
    parser.add_argument("--errors", type=int, default=0, help="print up to this many disagreements per field per extractor")
    parser.add_argument("--json", dest="json_path", type=Path, default=None, help="write the full report as JSON")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    if not args.pred:
        parser.error("at least one --pred NAME=PATH is required")

    gold = load_gold(args.gold)
    reports = [
        score(name, gold, load_predictions(path)) for name, path in map(_parse_pred, args.pred)
    ]

    for report in reports:
        print(format_report(report))
        print()
    if args.markdown:
        print(format_markdown(reports))
        print()
    if args.errors > 0:
        for report in reports:
            print(format_disagreements(report, args.errors))
            print()
    if args.json_path is not None:
        args.json_path.parent.mkdir(parents=True, exist_ok=True)
        args.json_path.write_text(
            json.dumps([report_as_dict(report) for report in reports], indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"wrote {args.json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
