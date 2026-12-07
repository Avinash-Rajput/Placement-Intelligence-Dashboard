"""Tests for the answer-key sampler.

Two things are worth testing here, and they are not the usual ones. The first
is reproducibility: the sample is the methodology, so "same corpus and seed
gives the same 50 post_ids, whatever order the file is in" is the property the
evaluation rests on. The second is that `--check` actually refuses a key that
would flatter the extractor - a key missing its hard posts, or holding labels
attached to the wrong post, must fail loudly rather than score well.

No network and no LLM here: the module under test never calls one, which is
itself part of the point (the key is written blind to the model's output).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from core.schema import ExtractionResult
from evaluation.sample_for_labelling import (
    DEFAULT_SEED,
    OTHER_STRATUM,
    allocate,
    build_template,
    check_gold,
    choose,
    company_stratum,
    empty_label,
    empty_round,
    group_posts,
    is_unlabelled,
    main,
    template_row,
    worksheet_rows,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_PATH = REPO_ROOT / "evaluation" / "labelled" / "label_template.jsonl"
CORPUS_PATH = REPO_ROOT / "data" / "clean" / "posts_anon.jsonl"

#: Titles chosen so the strata are predictable: three companies the config
#: knows, in descending frequency, plus titles it cannot resolve.
_TITLES: dict[str, int] = {
    "TCS Interview Experience for Ninja": 12,
    "Amazon Interview Experience for SDE-1": 6,
    "Google Interview Experience for SWE": 3,
    "Odoo Interview Experience for Software Engineer": 2,
    "Interview Experience for Technical Lead": 1,
}


def _post(index: int, title: str) -> dict[str, Any]:
    """A corpus record, minimal but valid against `Post`."""
    return {
        "post_id": f"post{index:03d}",
        "source": "geeksforgeeks",
        "url": f"https://www.geeksforgeeks.org/interview-experiences/post-{index}/",
        "title": title,
        "text": f"Body of post {index}. I applied and there were two rounds.",
        "published_at": "2024-05-10",
        "word_count": 12,  # extra key: Post ignores it, like a real cleaned record
    }


def _corpus() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for title, count in _TITLES.items():
        for _ in range(count):
            records.append(_post(len(records), title))
    return records


@pytest.fixture
def corpus_file(tmp_path: Path) -> Path:
    path = tmp_path / "posts_anon.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for record in _corpus():
            handle.write(json.dumps(record) + "\n")
    return path


def _filled_label() -> dict[str, Any]:
    """A label that validates, for testing `--check` rather than labelling."""
    label = empty_label()
    label.update(
        is_interview_experience=True,
        company="TCS",
        outcome="unknown",
        confidence=0.8,
        rounds=[
            {
                "name": "Online Assessment",
                "type": "coding",
                "topics": ["Arrays"],
                "questions": ["Find the missing number in an array"],
                "difficulty": None,
            }
        ],
    )
    return label


def _write(path: Path, rows: list[dict[str, Any]]) -> Path:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    return path


# --------------------------------------------------------------------------
# Strata
# --------------------------------------------------------------------------


def test_company_stratum_uses_canonical_name() -> None:
    assert company_stratum("TCS Interview Experience for Ninja") == "TCS"
    assert company_stratum("Tata Consultancy Services interview") == "TCS"


def test_company_stratum_buckets_unknown_and_ambiguous_titles() -> None:
    # Not in config/companies.yaml.
    assert company_stratum("Odoo Interview Experience") == OTHER_STRATUM
    # No company at all.
    assert company_stratum("Interview Experience for Technical Lead") == OTHER_STRATUM
    # Two companies: `normalise_company` refuses to choose, and so do we.
    assert company_stratum("Amazon vs Google Interview Experience") == OTHER_STRATUM


def test_group_posts_buckets_by_stratum(corpus_file: Path) -> None:
    from pipeline.io import read_jsonl

    by_stratum = group_posts(read_jsonl(corpus_file))
    assert {name: len(posts) for name, posts in by_stratum.items()} == {
        "TCS": 12,
        "Amazon": 6,
        "Google": 3,
        OTHER_STRATUM: 3,
    }


# --------------------------------------------------------------------------
# Allocation
# --------------------------------------------------------------------------


def test_allocation_sums_to_total() -> None:
    sizes = {"a": 250, "b": 100, "c": 10, "d": 1}
    assert sum(allocate(sizes, 50).values()) == 50


def test_allocation_never_exceeds_a_stratum_size() -> None:
    allocation = allocate({"a": 100, "b": 2}, 20)
    assert allocation["b"] <= 2
    assert sum(allocation.values()) == 20


def test_allocation_is_between_equal_and_proportional() -> None:
    """The point of square-root weighting, stated as a test.

    Proportional would give the 2,830-post bucket 29 of 50 slots; equal would
    give it the same as a 3-post company. It should land strictly between.
    """
    sizes = {"big": 2830, "mid": 250, "small": 3}
    allocation = allocate(sizes, 50)
    proportional = 50 * 2830 / sum(sizes.values())
    equal = 50 / len(sizes)
    assert equal < allocation["big"] < proportional
    assert allocation["big"] > allocation["mid"] > allocation["small"] >= 1


def test_allocation_ignores_dict_order() -> None:
    sizes = {"a": 250, "b": 100, "c": 10, "d": 1}
    reversed_sizes = dict(reversed(list(sizes.items())))
    assert allocate(sizes, 17) == allocate(reversed_sizes, 17)


def test_allocation_rejects_more_slots_than_posts() -> None:
    with pytest.raises(ValueError, match="cannot draw 10 posts from 4"):
        allocate({"a": 3, "b": 1}, 10)


def test_allocation_of_nothing_is_all_zero() -> None:
    assert allocate({"a": 3, "b": 1}, 0) == {"a": 0, "b": 0}


def test_allocation_skips_empty_strata() -> None:
    allocation = allocate({"a": 5, "empty": 0}, 3)
    assert allocation == {"a": 3, "empty": 0}


# --------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------


def test_choose_is_reproducible(corpus_file: Path) -> None:
    from pipeline.io import read_jsonl

    first = choose(group_posts(read_jsonl(corpus_file)), 10, DEFAULT_SEED)
    second = choose(group_posts(read_jsonl(corpus_file)), 10, DEFAULT_SEED)
    assert [post.post_id for _, post in first] == [post.post_id for _, post in second]


def test_choose_ignores_corpus_order(corpus_file: Path) -> None:
    """A re-run of the upstream pipeline must not change which posts are drawn."""
    from pipeline.io import read_jsonl

    forward = choose(group_posts(read_jsonl(corpus_file)), 10, DEFAULT_SEED)
    shuffled = choose(group_posts(reversed(list(read_jsonl(corpus_file)))), 10, DEFAULT_SEED)
    assert [p.post_id for _, p in forward] == [p.post_id for _, p in shuffled]


def test_choose_returns_distinct_posts_of_the_requested_size(corpus_file: Path) -> None:
    from pipeline.io import read_jsonl

    chosen = choose(group_posts(read_jsonl(corpus_file)), 10, DEFAULT_SEED)
    post_ids = [post.post_id for _, post in chosen]
    assert len(post_ids) == 10
    assert len(set(post_ids)) == 10


def test_choose_spreads_across_strata(corpus_file: Path) -> None:
    from pipeline.io import read_jsonl

    chosen = choose(group_posts(read_jsonl(corpus_file)), 10, DEFAULT_SEED)
    strata = {stratum for stratum, _ in chosen}
    assert strata == {"TCS", "Amazon", "Google", OTHER_STRATUM}


def test_choose_groups_a_stratum_together(corpus_file: Path) -> None:
    """Posts of one company sit next to each other, so a labeller stays consistent."""
    from pipeline.io import read_jsonl

    strata = [stratum for stratum, _ in choose(group_posts(read_jsonl(corpus_file)), 10, DEFAULT_SEED)]
    # Each stratum appears as one unbroken run: as many runs as distinct strata.
    runs = [stratum for index, stratum in enumerate(strata) if index == 0 or strata[index - 1] != stratum]
    assert len(runs) == len(set(strata))
    # Largest stratum first, which is `_stratum_order`.
    assert runs[0] == "TCS"


def test_a_different_seed_draws_a_different_sample(corpus_file: Path) -> None:
    from pipeline.io import read_jsonl

    by_stratum = group_posts(read_jsonl(corpus_file))
    base = {post.post_id for _, post in choose(by_stratum, 10, DEFAULT_SEED)}
    other = {post.post_id for _, post in choose(by_stratum, 10, DEFAULT_SEED + 1)}
    assert base != other


# --------------------------------------------------------------------------
# Template rows
# --------------------------------------------------------------------------


def test_empty_label_covers_every_schema_field() -> None:
    assert empty_label().keys() == ExtractionResult.model_fields.keys()


def test_empty_label_is_null_everywhere_and_does_not_validate() -> None:
    """An unfilled template must fail validation, so `--check` can spot it."""
    label = empty_label()
    assert label["rounds"] == [] and label["skills_mentioned"] == []
    assert all(value is None for key, value in label.items() if key not in {"rounds", "skills_mentioned"})
    with pytest.raises(Exception):
        ExtractionResult.model_validate(label)


def test_empty_round_covers_every_round_field() -> None:
    from core.schema import Round

    assert empty_round().keys() == Round.model_fields.keys()


def test_template_row_carries_provenance_but_never_the_post_body(corpus_file: Path) -> None:
    rows = build_template(corpus_file, 5, DEFAULT_SEED)
    assert len(rows) == 5
    for row in rows:
        assert set(row) == {
            "post_id",
            "url",
            "title",
            "published_at",
            "company_stratum",
            "notes",
            "label",
        }
        assert "text" not in row
        assert row["published_at"] == "2024-05-10"  # a JSON string, not a date object
        assert is_unlabelled(row["label"])


def test_template_row_keeps_the_post_id_and_stratum_it_was_given() -> None:
    from core.schema import Post

    post = Post.model_validate(_post(1, "TCS Interview Experience"))
    row = template_row(post, "TCS")
    assert row["post_id"] == post.post_id and row["company_stratum"] == "TCS"


def test_worksheet_carries_the_text_for_the_same_posts(corpus_file: Path) -> None:
    template = build_template(corpus_file, 5, DEFAULT_SEED)
    worksheet = worksheet_rows(corpus_file, 5, DEFAULT_SEED)
    assert [row["post_id"] for row in worksheet] == [row["post_id"] for row in template]
    assert all(row["text"] for row in worksheet)


# --------------------------------------------------------------------------
# Checking a key
# --------------------------------------------------------------------------


def _key(corpus_file: Path, tmp_path: Path, size: int = 5) -> tuple[Path, list[dict[str, Any]]]:
    rows = build_template(corpus_file, size, DEFAULT_SEED)
    for row in rows:
        row["label"] = _filled_label()
    return _write(tmp_path / "gold.jsonl", rows), rows


def test_check_accepts_a_complete_key(corpus_file: Path, tmp_path: Path) -> None:
    gold, _ = _key(corpus_file, tmp_path)
    report = check_gold(gold, corpus_file, 5, DEFAULT_SEED)
    assert report.ok
    assert report.labelled == 5 and report.expected == 5
    assert report.interview_experiences == 5
    assert report.rounds == 5 and report.questions == 5


def test_check_reports_unlabelled_lines(corpus_file: Path, tmp_path: Path) -> None:
    gold = _write(tmp_path / "gold.jsonl", build_template(corpus_file, 5, DEFAULT_SEED))
    report = check_gold(gold, corpus_file, 5, DEFAULT_SEED)
    assert not report.ok
    assert len(report.unlabelled) == 5 and report.labelled == 0
    assert not report.problems  # untouched is not corrupt, just unfinished


def test_check_rejects_a_missing_post(corpus_file: Path, tmp_path: Path) -> None:
    gold, rows = _key(corpus_file, tmp_path)
    dropped = rows.pop()
    _write(gold, rows)
    report = check_gold(gold, corpus_file, 5, DEFAULT_SEED)
    assert not report.ok
    assert any(dropped["post_id"] in problem for problem in report.problems)


def test_check_rejects_a_post_outside_the_sample(corpus_file: Path, tmp_path: Path) -> None:
    gold, rows = _key(corpus_file, tmp_path)
    smuggled = dict(rows[0])
    smuggled["post_id"] = "post999"
    _write(gold, [*rows, smuggled])
    report = check_gold(gold, corpus_file, 5, DEFAULT_SEED)
    assert any("not in the sample" in problem for problem in report.problems)


def test_check_rejects_a_duplicate_post(corpus_file: Path, tmp_path: Path) -> None:
    gold, rows = _key(corpus_file, tmp_path)
    _write(gold, [*rows, rows[0]])
    report = check_gold(gold, corpus_file, 5, DEFAULT_SEED)
    assert any("duplicate post_id" in problem for problem in report.problems)


def test_check_rejects_a_label_attached_to_the_wrong_post(corpus_file: Path, tmp_path: Path) -> None:
    """Catches the labeller who edited the line above the one they were reading."""
    gold, rows = _key(corpus_file, tmp_path)
    rows[0]["title"] = "Some other post entirely"
    _write(gold, rows)
    report = check_gold(gold, corpus_file, 5, DEFAULT_SEED)
    assert any("does not match the corpus" in problem for problem in report.problems)


def test_check_rejects_an_invalid_label(corpus_file: Path, tmp_path: Path) -> None:
    gold, rows = _key(corpus_file, tmp_path)
    rows[0]["label"]["outcome"] = "Selected"  # wrong case: not a member of the enum
    rows[1]["label"]["rounds"][0]["type"] = "tech"  # not a RoundType
    _write(gold, rows)
    report = check_gold(gold, corpus_file, 5, DEFAULT_SEED)
    assert sum("does not validate" in problem for problem in report.problems) == 2


def test_check_rejects_a_line_with_no_post_id(corpus_file: Path, tmp_path: Path) -> None:
    gold, rows = _key(corpus_file, tmp_path)
    rows[0].pop("post_id")
    _write(gold, rows)
    report = check_gold(gold, corpus_file, 5, DEFAULT_SEED)
    assert any("no post_id" in problem for problem in report.problems)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def test_cli_writes_a_template(corpus_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "template.jsonl"
    assert main(["--in", str(corpus_file), "--out", str(out), "--size", "5"]) == 0
    assert sum(1 for _ in out.read_text(encoding="utf-8").splitlines()) == 5
    assert "5 posts to label" in capsys.readouterr().out


def test_cli_is_idempotent(corpus_file: Path, tmp_path: Path) -> None:
    out = tmp_path / "template.jsonl"
    args = ["--in", str(corpus_file), "--out", str(out), "--size", "5"]
    main(args)
    first = out.read_text(encoding="utf-8")
    main(args)
    assert out.read_text(encoding="utf-8") == first


def test_cli_also_writes_the_worksheet_when_asked(corpus_file: Path, tmp_path: Path) -> None:
    out = tmp_path / "template.jsonl"
    texts = tmp_path / "worksheet.jsonl"
    main(["--in", str(corpus_file), "--out", str(out), "--texts", str(texts), "--size", "5"])
    worksheet = [json.loads(line) for line in texts.read_text(encoding="utf-8").splitlines()]
    assert len(worksheet) == 5 and all("text" in row for row in worksheet)


def test_cli_refuses_to_overwrite_labelled_work(corpus_file: Path, tmp_path: Path) -> None:
    """The guard that stands between a typo'd --out and hours of labelling."""
    gold, _ = _key(corpus_file, tmp_path)
    with pytest.raises(SystemExit, match="already contains labels"):
        main(["--in", str(corpus_file), "--out", str(gold), "--size", "5"])


def test_cli_overwrites_an_untouched_template(corpus_file: Path, tmp_path: Path) -> None:
    out = tmp_path / "template.jsonl"
    main(["--in", str(corpus_file), "--out", str(out), "--size", "5"])
    assert main(["--in", str(corpus_file), "--out", str(out), "--size", "5"]) == 0


def test_cli_check_fails_on_an_unfinished_key(corpus_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    gold = _write(tmp_path / "gold.jsonl", build_template(corpus_file, 5, DEFAULT_SEED))
    assert main(["--in", str(corpus_file), "--check", str(gold), "--size", "5"]) == 1
    assert "NOT READY" in capsys.readouterr().out


def test_cli_check_passes_on_a_finished_key(corpus_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    gold, _ = _key(corpus_file, tmp_path)
    assert main(["--in", str(corpus_file), "--check", str(gold), "--size", "5"]) == 0
    assert "OK" in capsys.readouterr().out


def test_cli_needs_an_action(corpus_file: Path) -> None:
    with pytest.raises(SystemExit):
        main(["--in", str(corpus_file)])


# --------------------------------------------------------------------------
# The committed template
# --------------------------------------------------------------------------


def test_committed_template_is_fifty_unlabelled_posts() -> None:
    rows = [json.loads(line) for line in TEMPLATE_PATH.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 50
    assert len({row["post_id"] for row in rows}) == 50
    assert all(is_unlabelled(row["label"]) for row in rows)
    assert all(row["url"].startswith("https://") and row["title"] for row in rows)
    assert all("text" not in row for row in rows), "post bodies must not be committed"


@pytest.mark.skipif(not CORPUS_PATH.exists(), reason="corpus is gitignored; run the pipeline first")
def test_committed_template_matches_a_fresh_draw() -> None:
    """The committed template is exactly what seed 14 draws from the corpus."""
    fresh = build_template(CORPUS_PATH)
    committed = [json.loads(line) for line in TEMPLATE_PATH.read_text(encoding="utf-8").splitlines()]
    assert [row["post_id"] for row in fresh] == [row["post_id"] for row in committed]


# --------------------------------------------------------------------------
# The committed answer key
# --------------------------------------------------------------------------

GOLD_PATH = REPO_ROOT / "evaluation" / "labelled" / "real_gold_50.jsonl"


def _gold() -> list[dict[str, Any]]:
    return [json.loads(line) for line in GOLD_PATH.read_text(encoding="utf-8").splitlines()]


def test_committed_key_is_fifty_valid_labels() -> None:
    """The key is the answer sheet for every later score: it must validate."""
    rows = _gold()
    assert len(rows) == 50
    assert len({row["post_id"] for row in rows}) == 50
    for row in rows:
        ExtractionResult.model_validate(row["label"])
        assert not is_unlabelled(row["label"])
        assert "text" not in row, "post bodies must not be committed"


def test_committed_key_covers_the_drawn_sample() -> None:
    template = [json.loads(line) for line in TEMPLATE_PATH.read_text(encoding="utf-8").splitlines()]
    assert {row["post_id"] for row in _gold()} == {row["post_id"] for row in template}


def test_committed_key_keeps_provenance_from_the_template() -> None:
    """A label must still be attached to the post it was written for."""
    template = {
        json.loads(line)["post_id"]: json.loads(line)
        for line in TEMPLATE_PATH.read_text(encoding="utf-8").splitlines()
    }
    for row in _gold():
        assert row["url"] == template[row["post_id"]]["url"]
        assert row["title"] == template[row["post_id"]]["title"]


@pytest.mark.skipif(not CORPUS_PATH.exists(), reason="corpus is gitignored; run the pipeline first")
def test_committed_key_never_infers_a_year_from_the_publication_date() -> None:
    """The guide's hardest rule, machine-checked.

    The model is not sent `published_at` (`pipeline/prompts.py`), so a year the
    post does not state cannot be known to it. A key that filled `year` in from
    the post date would score the extractor as wrong for obeying its
    instructions, so every year in the key has to appear in the text it was
    read from.
    """
    from pipeline.io import read_jsonl

    corpus = {record["post_id"]: record for record in read_jsonl(CORPUS_PATH)}
    for row in _gold():
        year = row["label"]["year"]
        if year is None:
            continue
        post = corpus[row["post_id"]]
        assert str(year) in f"{post['title']} {post['text']}", (
            f"{row['post_id']}: year {year} is in neither the title nor the body"
        )
