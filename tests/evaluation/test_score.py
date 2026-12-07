"""Tests for the extraction scorer, and for the baseline it scores.

The scorer is the one piece of this project whose bugs are invisible: a wrong
accuracy still prints as a number, gets pasted into `docs/evaluation.md` and
is believed. So the tests here are mostly about the ways a scorer flatters
somebody - counting one item twice, treating a missing prediction as a pass,
calling `null` and a value the same thing - rather than about the happy path.

`evaluation/rule_baseline.py` gets the second half of the file because the
issue allows one test module and an untested baseline would be the other way
for the comparison to go quietly wrong: the numbers in the doc are only an
argument for the LLM if the thing it beat was doing its job.

No network and no provider: neither module makes a call.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from core.aliases import known_skills, known_topics, normalise_skill, normalise_topic
from core.schema import Post, RoundType
from evaluation import rule_baseline as baseline
from evaluation import score_extraction as scorer

# --------------------------------------------------------------------------
# Fixtures: the smallest answer key and prediction that exercise a field
# --------------------------------------------------------------------------


def label(**overrides: Any) -> dict[str, Any]:
    """An `ExtractionResult`-shaped label with everything empty by default."""
    base: dict[str, Any] = {
        "is_interview_experience": True,
        "company": None,
        "role": None,
        "year": None,
        "experience_level": None,
        "rounds": [],
        "overall_difficulty": None,
        "outcome": "unknown",
        "skills_mentioned": [],
        "ctc_lpa": None,
        "ctc_text": None,
        "location": None,
        "confidence": 0.9,
    }
    base.update(overrides)
    return base


def round_(name: str = "Round 1", type_: str = "technical", **overrides: Any) -> dict[str, Any]:
    """A round, empty unless the test says otherwise."""
    base: dict[str, Any] = {
        "name": name,
        "type": type_,
        "topics": [],
        "questions": [],
        "difficulty": None,
    }
    base.update(overrides)
    return base


def write_gold(path: Path, labels: dict[str, dict[str, Any]]) -> Path:
    """Write an answer-key file: one line per post, `label` per post."""
    path.write_text(
        "".join(
            json.dumps({"post_id": post_id, "label": value}) + "\n"
            for post_id, value in labels.items()
        ),
        encoding="utf-8",
    )
    return path


def write_predictions(path: Path, records: dict[str, dict[str, Any]]) -> Path:
    """Write a predictions file in the shape `pipeline/extract.py` writes."""
    path.write_text(
        "".join(
            json.dumps({**value, "post_id": post_id, "source": "geeksforgeeks"}) + "\n"
            for post_id, value in records.items()
        ),
        encoding="utf-8",
    )
    return path


def score_one(gold: dict[str, Any], predicted: dict[str, Any], tmp_path: Path) -> scorer.Report:
    """Score a single post, which is enough for a per-field assertion."""
    gold_path = write_gold(tmp_path / "gold.jsonl", {"p1": gold})
    pred_path = write_predictions(tmp_path / "pred.jsonl", {"p1": predicted})
    return scorer.score("test", scorer.load_gold(gold_path), scorer.load_predictions(pred_path))


def field(report: scorer.Report, name: str) -> scorer.ScalarResult:
    """The scalar row named `name`."""
    for result in report.scalars:
        if result.name == name:
            return result
    raise AssertionError(f"no scalar field {name!r} in the report")


def list_field(report: scorer.Report, name: str) -> scorer.ListResult:
    """The list row named `name`, from the table or the extras."""
    for result in (*report.lists, *report.extras):
        if result.name == name:
            return result
    raise AssertionError(f"no list field {name!r} in the report")


# --------------------------------------------------------------------------
# token_f1
# --------------------------------------------------------------------------


def test_identical_strings_have_f1_one() -> None:
    assert scorer.token_f1("Reverse a linked list", "reverse a linked list!") == 1.0


def test_unrelated_strings_have_f1_zero() -> None:
    assert scorer.token_f1("Reverse a linked list", "What is normalisation?") == 0.0


def test_stopwords_alone_cannot_match() -> None:
    """Two strings made only of function words share no content to compare."""
    assert scorer.token_f1("what is the", "how are the") == 0.0


def test_a_longer_prediction_loses_precision() -> None:
    """Containing the gold question is not the same as being it."""
    exact = scorer.token_f1("reverse a linked list", "reverse a linked list")
    padded = scorer.token_f1(
        "reverse a linked list",
        "reverse a linked list and then explain the time complexity of your approach",
    )
    assert exact == 1.0
    assert 0.0 < padded < exact


def test_token_f1_is_symmetric() -> None:
    left, right = "merge two sorted arrays", "merge sorted arrays in place"
    assert scorer.token_f1(left, right) == pytest.approx(scorer.token_f1(right, left))


# --------------------------------------------------------------------------
# match_items
# --------------------------------------------------------------------------


def test_two_empty_lists_have_no_scores() -> None:
    """A field neither side answered is not a 100% and not a 0%: it is nothing."""
    match = scorer.match_items([], [], scorer.token_f1, 0.5)
    assert (match.true_positives, match.false_positives, match.false_negatives) == (0, 0, 0)
    assert match.precision is None
    assert match.recall is None
    assert match.f1 is None


def test_predicting_nothing_is_zero_recall_not_zero_precision() -> None:
    match = scorer.match_items(["DBMS"], [], scorer.token_f1, 0.5)
    assert match.recall == 0.0
    assert match.precision is None
    assert match.missed == ("DBMS",)


def test_repeating_a_right_answer_earns_one_true_positive() -> None:
    """Five copies of a true topic must not score five times."""
    match = scorer.match_items(
        ["DBMS"], ["DBMS", "DBMS", "DBMS"], scorer.exact_similarity(str), 1.0
    )
    assert match.true_positives == 1
    assert match.false_positives == 2


def test_a_topic_on_two_rounds_needs_two_predictions() -> None:
    """Pooled lists are multisets: the key says it twice, so twice is the answer."""
    match = scorer.match_items(["DBMS", "DBMS"], ["DBMS"], scorer.exact_similarity(str), 1.0)
    assert (match.true_positives, match.false_negatives) == (1, 1)


def test_below_threshold_similarity_is_not_a_match() -> None:
    match = scorer.match_items(
        ["Reverse a linked list"], ["Explain database normalisation"], scorer.token_f1, 0.5
    )
    assert match.true_positives == 0
    assert match.spurious == ("Explain database normalisation",)
    assert match.missed == ("Reverse a linked list",)


def test_the_best_pair_wins_when_two_predictions_compete() -> None:
    """Greedy matching pairs the closest first, so the near-copy is the match."""
    match = scorer.match_items(
        ["reverse a linked list in groups of k"],
        ["reverse a linked list in groups of size k", "reverse a linked list"],
        scorer.token_f1,
        0.5,
    )
    assert match.true_positives == 1
    assert match.spurious == ("reverse a linked list",)


def test_f1_is_the_harmonic_mean() -> None:
    match = scorer.match_items(
        ["a1", "b1", "c1"], ["a1", "b1", "x1", "y1"], scorer.exact_similarity(str), 1.0
    )
    assert match.precision == pytest.approx(0.5)
    assert match.recall == pytest.approx(2 / 3)
    assert match.f1 == pytest.approx(2 * 0.5 * (2 / 3) / (0.5 + 2 / 3))


# --------------------------------------------------------------------------
# Value comparison
# --------------------------------------------------------------------------


def test_text_comparison_ignores_case_and_punctuation() -> None:
    assert scorer.same_text("Jindal Steel & Power Ltd.", "jindal steel & power ltd")


def test_text_comparison_does_not_rewrite_words() -> None:
    """The tolerance is spelling, not vocabulary: "Ltd" is not "Limited"."""
    assert not scorer.same_text("Jindal Steel & Power Limited", "Jindal Steel & Power Ltd.")


def test_a_value_never_matches_a_null() -> None:
    """Both directions, because both are real errors with opposite causes."""
    assert not scorer.same_text(None, "Software Engineer")
    assert not scorer.same_text("Software Engineer", None)
    assert scorer.same_text(None, None)


def test_company_is_compared_through_the_alias_map(tmp_path: Path) -> None:
    report = score_one(
        label(company="Tata Consultancy Services"), label(company="TCS"), tmp_path
    )
    assert field(report, "company").correct == 1


def test_ctc_is_compared_with_a_tolerance_not_exactly() -> None:
    assert scorer.same_number(6.0, 6.0 + scorer.CTC_TOLERANCE / 2)
    assert not scorer.same_number(6.0, 6.5)
    assert not scorer.same_number(None, 6.0)


def test_a_year_from_the_post_date_is_scored_as_the_null_the_model_answered(
    tmp_path: Path,
) -> None:
    """The pipeline fills an empty year from `published_at`; the key does not."""
    gold_path = write_gold(tmp_path / "gold.jsonl", {"p1": label(year=None)})
    pred_path = tmp_path / "pred.jsonl"
    pred_path.write_text(
        json.dumps(
            {
                **label(year=2024),
                "post_id": "p1",
                "source": "geeksforgeeks",
                "year_source": "post_date",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    report = scorer.score("test", scorer.load_gold(gold_path), scorer.load_predictions(pred_path))
    assert field(report, "year").correct == 1
    assert report.year_from_post_date == 1


def test_a_year_the_post_stated_is_scored_as_given(tmp_path: Path) -> None:
    gold_path = write_gold(tmp_path / "gold.jsonl", {"p1": label(year=None)})
    pred_path = tmp_path / "pred.jsonl"
    pred_path.write_text(
        json.dumps(
            {
                **label(year=2024),
                "post_id": "p1",
                "source": "geeksforgeeks",
                "year_source": "stated",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    report = scorer.score("test", scorer.load_gold(gold_path), scorer.load_predictions(pred_path))
    assert field(report, "year").correct == 0


# --------------------------------------------------------------------------
# Wilson interval
# --------------------------------------------------------------------------


def test_an_empty_count_has_no_interval() -> None:
    assert scorer.wilson_interval(0, 0) is None


def test_the_interval_brackets_the_estimate() -> None:
    interval = scorer.wilson_interval(45, 50)
    assert interval is not None
    low, high = interval
    assert low < 45 / 50 < high


def test_the_interval_for_45_of_50_matches_the_labelling_guide() -> None:
    """The guide quotes roughly 79-96% for this count; that is this function."""
    interval = scorer.wilson_interval(45, 50)
    assert interval is not None
    low, high = interval
    assert low == pytest.approx(0.79, abs=0.01)
    assert high == pytest.approx(0.96, abs=0.01)


def test_the_interval_never_leaves_zero_to_one() -> None:
    """A perfect or hopeless score still has to be quoted as a proportion."""
    for correct in (0, 50):
        interval = scorer.wilson_interval(correct, 50)
        assert interval is not None
        assert 0.0 <= interval[0] <= interval[1] <= 1.0


def test_a_bigger_sample_gives_a_tighter_interval() -> None:
    small = scorer.wilson_interval(45, 50)
    large = scorer.wilson_interval(450, 500)
    assert small is not None and large is not None
    assert (large[1] - large[0]) < (small[1] - small[0])


# --------------------------------------------------------------------------
# Rounds
# --------------------------------------------------------------------------


def test_round_count_is_scored_even_when_the_rounds_are_right(tmp_path: Path) -> None:
    report = score_one(
        label(rounds=[round_("Online Assessment", "coding")]),
        label(rounds=[round_("Online Assessment", "coding"), round_("HR", "hr")]),
        tmp_path,
    )
    assert field(report, "rounds (count)").correct == 0


def test_an_inserted_round_shifts_the_alignment(tmp_path: Path) -> None:
    """One round the key does not count makes every later round compare wrong.

    This is the cost the doc reports for position alignment, pinned here so a
    later change to the alignment cannot quietly remove it.
    """
    report = score_one(
        label(rounds=[round_("Online Assessment", "coding"), round_("HR Interview", "hr")]),
        label(
            rounds=[
                round_("Resume Shortlisting", "other"),
                round_("Online Assessment", "coding"),
                round_("HR Interview", "hr"),
            ]
        ),
        tmp_path,
    )
    types = field(report, "round type (aligned)")
    assert types.total == 2  # the overlap, not the three predicted
    assert types.correct == 0


def test_round_names_are_compared_leniently(tmp_path: Path) -> None:
    """"Round 2: DSA" and "Round 2 DSA Interview" are one stage (guide 5.1)."""
    report = score_one(
        label(rounds=[round_("Round 2: DSA")]),
        label(rounds=[round_("Round 2 DSA Interview")]),
        tmp_path,
    )
    assert field(report, "round name (aligned)").correct == 1


def test_a_different_round_name_is_still_wrong(tmp_path: Path) -> None:
    report = score_one(
        label(rounds=[round_("Online Assessment")]),
        label(rounds=[round_("Managerial Interview")]),
        tmp_path,
    )
    assert field(report, "round name (aligned)").correct == 0


def test_topics_are_pooled_across_rounds(tmp_path: Path) -> None:
    """A post split differently must not lose its topics twice."""
    report = score_one(
        label(rounds=[round_(topics=["DBMS", "OOP"])]),
        label(rounds=[round_(topics=["DBMS"]), round_(topics=["OOP"])]),
        tmp_path,
    )
    topics = list_field(report, "topics")
    assert topics.match.true_positives == 2
    assert topics.match.false_positives == 0


def test_questions_match_a_paraphrase_but_not_a_different_question(tmp_path: Path) -> None:
    report = score_one(
        label(
            rounds=[
                round_(
                    questions=[
                        "Reverse a linked list in groups of k",
                        "Explain database normalisation",
                    ]
                )
            ]
        ),
        label(
            rounds=[
                round_(
                    questions=[
                        "Reverse a linked list in groups of size k",
                        "What is your greatest weakness?",
                    ]
                )
            ]
        ),
        tmp_path,
    )
    questions = list_field(report, "questions")
    assert questions.match.true_positives == 1
    assert questions.match.false_positives == 1
    assert questions.match.false_negatives == 1


def test_the_strict_question_threshold_is_harder_than_the_lenient_one(tmp_path: Path) -> None:
    report = score_one(
        label(rounds=[round_(questions=["Reverse a linked list in groups of k"])]),
        label(rounds=[round_(questions=["Reverse a linked list"])]),
        tmp_path,
    )
    assert list_field(report, "questions").match.true_positives == 1
    assert list_field(report, "questions (strict)").match.true_positives == 0


def test_topics_are_reported_exactly_and_leniently(tmp_path: Path) -> None:
    """"HR" against "HR Questions" is a naming difference, not a misread round.

    The key falls back to the post's own wording for a subject
    `config/topics.yaml` does not list, so disagreements like this one are
    about vocabulary. Both readings are reported; neither alone is the truth.
    """
    report = score_one(
        label(rounds=[round_(topics=["HR"])]),
        label(rounds=[round_(topics=["HR Questions"])]),
        tmp_path,
    )
    assert list_field(report, "topics").match.true_positives == 0
    assert list_field(report, "topics (lenient)").match.true_positives == 1


# --------------------------------------------------------------------------
# The report as a whole
# --------------------------------------------------------------------------


def test_confidence_is_not_a_field_in_the_report(tmp_path: Path) -> None:
    """The key holds 0.9 on all 50 posts, so scoring it would mean nothing."""
    report = score_one(label(confidence=0.9), label(confidence=0.1), tmp_path)
    assert all(result.name != "confidence" for result in report.scalars)
    assert report.field_level_score > 0


def test_the_field_level_score_is_the_mean_of_the_rows(tmp_path: Path) -> None:
    report = score_one(label(company="TCS"), label(company="Infosys"), tmp_path)
    rows = report.rows
    assert report.field_level_score == pytest.approx(sum(r.score for r in rows) / len(rows))


def test_a_perfect_prediction_scores_one_on_every_answered_field(tmp_path: Path) -> None:
    perfect = label(
        company="Infosys",
        role="Systems Engineer",
        year=2023,
        experience_level="fresher",
        outcome="selected",
        skills_mentioned=["Java"],
        rounds=[round_("Online Assessment", "coding", topics=["Arrays"], questions=["Sort an array"])],
    )
    report = score_one(perfect, perfect, tmp_path)
    assert report.field_level_score == pytest.approx(1.0)
    assert report.disagreements == []


def test_a_missing_prediction_is_counted_and_scored_as_answering_nothing(
    tmp_path: Path,
) -> None:
    """A wrong `--pred` path must look like a missing file, not a bad extractor."""
    gold_path = write_gold(
        tmp_path / "gold.jsonl", {"p1": label(company="Infosys"), "p2": label(company="TCS")}
    )
    pred_path = write_predictions(tmp_path / "pred.jsonl", {"p1": label(company="Infosys")})
    report = scorer.score("test", scorer.load_gold(gold_path), scorer.load_predictions(pred_path))
    assert report.missing == 1
    assert field(report, "company").correct == 1


def test_predictions_for_posts_outside_the_key_are_ignored(tmp_path: Path) -> None:
    """So the full records.jsonl can be scored without being filtered first."""
    gold_path = write_gold(tmp_path / "gold.jsonl", {"p1": label(company="Infosys")})
    pred_path = write_predictions(
        tmp_path / "pred.jsonl",
        {"p1": label(company="Infosys"), "p9": label(company="Nonsense")},
    )
    report = scorer.score("test", scorer.load_gold(gold_path), scorer.load_predictions(pred_path))
    assert report.posts == 1
    assert field(report, "company").correct == 1


def test_the_gold_distribution_is_reported_beside_the_score(tmp_path: Path) -> None:
    """A score on a mostly-null field is meaningless without its distribution."""
    gold_path = write_gold(
        tmp_path / "gold.jsonl",
        {
            "p1": label(overall_difficulty=None),
            "p2": label(overall_difficulty=None),
            "p3": label(overall_difficulty="hard"),
        },
    )
    pred_path = write_predictions(
        tmp_path / "pred.jsonl",
        {name: label(overall_difficulty=None) for name in ("p1", "p2", "p3")},
    )
    report = scorer.score("test", scorer.load_gold(gold_path), scorer.load_predictions(pred_path))
    result = field(report, "overall_difficulty")
    assert result.correct == 2
    assert result.distribution == (("null", 2), ("hard", 1))


def test_disagreements_name_the_post_the_field_and_both_values(tmp_path: Path) -> None:
    report = score_one(label(outcome="selected"), label(outcome="rejected"), tmp_path)
    outcome = [item for item in report.disagreements if item.field == "outcome"]
    assert outcome == [
        scorer.Disagreement(post_id="p1", field="outcome", gold="selected", predicted="rejected")
    ]


def test_an_invalid_label_in_the_key_is_an_error_not_a_disagreement(tmp_path: Path) -> None:
    """A typo'd enum in the key would otherwise read as a permanent miss."""
    path = write_gold(tmp_path / "gold.jsonl", {"p1": label(outcome="pending")})
    with pytest.raises(ValueError, match="not a valid ExtractionResult"):
        scorer.load_gold(path)


def test_an_empty_key_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "gold.jsonl"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="no labelled posts"):
        scorer.load_gold(path)


def test_provenance_fields_do_not_break_a_prediction_row(tmp_path: Path) -> None:
    """`ExtractionResult` forbids extras, so the loader has to strip them."""
    path = write_predictions(tmp_path / "pred.jsonl", {"p1": label(year=2023)})
    predictions = scorer.load_predictions(path)
    assert predictions["p1"].extraction.year == 2023


def test_a_duplicate_prediction_keeps_the_last_row(tmp_path: Path) -> None:
    """Extraction appends; a resumed run can hold the same post twice."""
    path = tmp_path / "pred.jsonl"
    path.write_text(
        json.dumps({**label(company="Wrong"), "post_id": "p1", "source": "geeksforgeeks"})
        + "\n"
        + json.dumps({**label(company="Infosys"), "post_id": "p1", "source": "geeksforgeeks"})
        + "\n",
        encoding="utf-8",
    )
    assert scorer.load_predictions(path)["p1"].extraction.company == "Infosys"


def test_the_markdown_table_has_a_column_per_extractor(tmp_path: Path) -> None:
    gold_path = write_gold(tmp_path / "gold.jsonl", {"p1": label(company="Infosys")})
    good = write_predictions(tmp_path / "good.jsonl", {"p1": label(company="Infosys")})
    bad = write_predictions(tmp_path / "bad.jsonl", {"p1": label(company="TCS")})
    gold = scorer.load_gold(gold_path)
    reports = [
        scorer.score("good", gold, scorer.load_predictions(good)),
        scorer.score("bad", gold, scorer.load_predictions(bad)),
    ]
    table = scorer.format_markdown(reports)
    assert "| Field | Metric | n | Gold values | good | bad |" in table
    assert "field-level score" in table
    assert "`company`" in table


# --------------------------------------------------------------------------
# The rule baseline
# --------------------------------------------------------------------------


def post(text: str, title: str = "Infosys Interview Experience") -> Post:
    """A minimal `Post` for the baseline to read."""
    return Post.model_validate(
        {
            "post_id": "p1",
            "source": "geeksforgeeks",
            "url": "https://example.test/post",
            "title": title,
            "text": text,
        }
    )


def test_the_longest_vocabulary_match_wins() -> None:
    """"binary search tree" is one topic, not "binary search" plus a word."""
    found = baseline.scan_vocabulary(
        baseline.tokenise("We discussed binary search tree insertion"),
        normalise_topic,
        known_topics(),
    )
    assert found == ["Binary Search Tree"]


def test_a_vocabulary_name_in_a_sentence_is_found_once() -> None:
    """Without the minimality check, every window holding "DBMS" would match."""
    found = baseline.scan_vocabulary(
        baseline.tokenise("He then asked me about dbms queries for a while"),
        normalise_topic,
        known_topics(),
    )
    assert found == ["DBMS"]


def test_a_lowercase_short_name_is_not_a_technology() -> None:
    """"go through the code" is not the Go language; "Go" is."""

    def scan(text: str) -> list[str]:
        return baseline.scan_vocabulary(
            baseline.tokenise(text), normalise_skill, known_skills()
        )

    assert "Go" not in scan("I had to go through my code again")
    assert "Go" in scan("The service was written in Go")


def test_rounds_are_split_on_the_post_s_own_headings() -> None:
    segments, outside = baseline.split_rounds(
        "I applied through the portal.\n"
        "Round 1: Online Assessment\n"
        "Two coding questions.\n"
        "Round 2: Technical Interview\n"
        "He asked about DBMS.\n"
    )
    assert [segment.name for segment in segments] == [
        "Round 1: Online Assessment",
        "Round 2: Technical Interview",
    ]
    assert "applied through the portal" in outside


def test_overall_difficulty_ignores_what_a_round_said() -> None:
    """Guide 5.4: a verdict on one round is not a verdict on the process."""
    record = baseline.extract_one(
        post(
            "Round 1: Online Assessment\n"
            "The coding round was easy.\n"
            "Round 2: Technical Interview\n"
            "This one was tough.\n"
        )
    )
    assert record.overall_difficulty is None
    assert [round_.difficulty for round_ in record.rounds] == ["easy", "hard"]


def test_a_count_of_questions_is_not_a_question() -> None:
    """Guide 5.3: "there were 4 coding questions" yields no entries."""
    assert baseline.find_questions("There were 4 questions.") == []


def test_a_question_mark_and_a_list_item_are_both_questions() -> None:
    found = baseline.find_questions(
        "He asked: What is a deadlock in an operating system?\n"
        "1. Reverse a linked list in groups of k\n"
    )
    assert any("deadlock" in question for question in found)
    assert any(question.startswith("Reverse a linked list") for question in found)


def test_a_monthly_stipend_never_becomes_an_annual_ctc() -> None:
    """The one conversion the schema and the guide both forbid."""
    record = baseline.extract_one(post("The stipend was 40,000 per month during training."))
    assert record.ctc_lpa is None
    assert record.ctc_text is not None


def test_an_annual_package_is_read_as_lpa() -> None:
    record = baseline.extract_one(post("The final CTC was 6.5 LPA for this role."))
    assert record.ctc_lpa == pytest.approx(6.5)
    assert record.ctc_text is not None and "6.5" in record.ctc_text


def test_a_range_gives_its_lower_bound() -> None:
    record = baseline.extract_one(post("They offered 6-8 LPA."))
    assert record.ctc_lpa == pytest.approx(6.0)


def test_the_baseline_never_reads_the_publication_date() -> None:
    """The model is not shown it, so a baseline that used it would not compare."""
    dated = Post.model_validate(
        {
            "post_id": "p1",
            "source": "geeksforgeeks",
            "url": "https://example.test/post",
            "title": "Infosys Interview Experience",
            "text": "I was interviewed on campus and the process went well.",
            "published_at": "2024-05-10",
        }
    )
    record = baseline.extract_one(dated)
    assert record.year is None
    assert record.year_source is None


def test_a_stated_year_is_marked_as_stated() -> None:
    record = baseline.extract_one(post("The drive happened in 2023 at our campus."))
    assert record.year == 2023
    assert record.year_source == "stated"


def test_an_implausible_year_is_not_reported() -> None:
    """A 1998 in the text is not this corpus's interview year."""
    record = baseline.extract_one(post("My father joined the company in 1988."))
    assert record.year is None


def test_the_last_outcome_phrase_wins() -> None:
    """A write-up narrates its setbacks on the way to its ending."""
    record = baseline.extract_one(
        post("I was rejected in my first attempt. A year later I got the offer.")
    )
    assert record.outcome == "selected"


def test_no_outcome_phrase_means_unknown() -> None:
    record = baseline.extract_one(post("The process had three rounds in total."))
    assert record.outcome == "unknown"


def test_an_unlabelled_round_is_typed_other_rather_than_guessed() -> None:
    segment = baseline.Segment(name="Round 1", body="It went on for an hour.")
    assert baseline._round_type(segment) == RoundType.OTHER


def test_the_heading_outweighs_the_body_when_typing_a_round() -> None:
    segment = baseline.Segment(
        name="HR Round", body="We talked a little about my coding assignment."
    )
    assert baseline._round_type(segment) == RoundType.HR


def test_the_null_mode_answers_nothing() -> None:
    record = baseline.empty_one(post("Round 1: Online Assessment\nTwo coding questions.\n"))
    assert record.is_interview_experience is False
    assert record.rounds == []
    assert record.company is None
    assert record.outcome == "unknown"


def test_the_baseline_output_is_the_same_shape_the_pipeline_writes() -> None:
    """One scorer reads both files, so both have to validate as the same model."""
    record = baseline.extract_one(
        post("Round 1: Online Assessment\nTwo coding questions on arrays.\n")
    )
    row = record.model_dump(mode="json")
    assert row["post_id"] == "p1"
    assert row["source"] == "geeksforgeeks"
    assert "confidence" in row


def test_only_selects_and_orders_the_posts_the_key_names(tmp_path: Path) -> None:
    """A predictions file is written in the key's order, so a diff is readable."""
    posts = tmp_path / "posts.jsonl"
    posts.write_text(
        "".join(
            json.dumps(
                {
                    "post_id": post_id,
                    "source": "geeksforgeeks",
                    "url": "https://example.test/p",
                    "title": "Infosys Interview Experience",
                    "text": "Round 1: Online Assessment\nTwo coding questions.\n",
                }
            )
            + "\n"
            for post_id in ("a", "b", "c")
        ),
        encoding="utf-8",
    )
    out = tmp_path / "pred.jsonl"
    written, skipped = baseline.run(posts, out, only=["c", "a"])
    assert (written, skipped) == (2, 0)
    assert [json.loads(line)["post_id"] for line in out.read_text().splitlines()] == ["c", "a"]


def test_a_row_that_is_not_a_post_is_skipped_not_fatal(tmp_path: Path) -> None:
    posts = tmp_path / "posts.jsonl"
    posts.write_text(
        json.dumps({"post_id": "a", "source": "geeksforgeeks"})
        + "\n"
        + json.dumps(
            {
                "post_id": "b",
                "source": "geeksforgeeks",
                "url": "https://example.test/p",
                "title": "Infosys Interview Experience",
                "text": "Round 1: Online Assessment\n",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    written, skipped = baseline.run(posts, tmp_path / "pred.jsonl")
    assert (written, skipped) == (1, 1)
