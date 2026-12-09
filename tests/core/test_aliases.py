"""Tests for company, topic and skill name normalisation.

Three failure modes are worth a test, in descending order of how much damage
they do:

* a name that matches *inside* another name - "Java" winning on "JavaScript",
  "C" winning on "C++" - which silently relabels a whole round;
* an unknown or ambiguous name that gets mapped anyway, which invents data;
* a config file the loader accepts although it is wrong (a typo'd category, one
  alias claimed by two names), which pushes both problems above into the site.

The first group is the reason this module reduces text to whole words instead
of doing substring matching, so those cases are the bulk of the file.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from core import aliases
from core.aliases import (
    TOPIC_CATEGORIES,
    TOPIC_KINDS,
    AliasMap,
    alias_key,
    known_companies,
    known_skills,
    known_topics,
    normalise_company,
    normalise_skill,
    normalise_topic,
    patterns,
    reload,
    structures,
    topic_category,
    topic_kind,
)


@pytest.fixture
def config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Point the loader at a fixture config and drop the cached real one.

    The parsed config is cached for the life of the process, so a test that
    writes its own files has to invalidate it both on the way in and on the way
    out - otherwise the fixture leaks into every later test.
    """

    def write(name: str, data: object) -> None:
        (tmp_path / name).write_text(yaml.safe_dump(data), encoding="utf-8")

    monkeypatch.setattr(aliases, "CONFIG_DIR", tmp_path)
    reload()
    yield write
    reload()


# --------------------------------------------------------------------------
# Whole-word matching: the bugs that would quietly relabel content
# --------------------------------------------------------------------------


def test_java_does_not_match_javascript() -> None:
    """"Java" is a prefix of "JavaScript", so substring matching gets this wrong."""
    assert normalise_topic("JavaScript") == "JavaScript"
    assert normalise_skill("JavaScript") == "JavaScript"


@pytest.mark.parametrize(
    "text",
    ["JavaScript", "javascript", "JavaScript closures", "JS", "java script", "ecmascript"],
)
def test_javascript_spellings_never_become_java(text: str) -> None:
    assert normalise_skill(text) == "JavaScript"
    assert normalise_topic(text) == "JavaScript"


@pytest.mark.parametrize("text", ["Java", "core java", "Java programming", "JAVA"])
def test_java_spellings_stay_java(text: str) -> None:
    assert normalise_topic(text) == "Java"


def test_c_does_not_match_cpp_or_csharp() -> None:
    """`+` and `#` stay part of the word, so "C" cannot match "C++" or "C#"."""
    assert normalise_topic("C++") == "C++"
    assert normalise_topic("C#") == "C#"
    assert normalise_topic("C") == "C"
    assert normalise_skill("cpp") == "C++"
    assert normalise_skill("c sharp") == "C#"


def test_alias_is_not_found_inside_a_longer_word() -> None:
    """An alias must line up with word boundaries, not just appear in the text."""
    assert normalise_company("Infosystems Pvt Ltd") == "Infosystems Pvt Ltd"
    assert normalise_skill("Goland") == "Goland"


def test_longest_alias_wins_over_a_shorter_one_inside_it() -> None:
    """"binary search tree" is its own topic, not "binary search" plus "tree"."""
    assert normalise_topic("binary search tree") == "Binary Search Tree"
    assert normalise_topic("binary search") == "Binary Search"
    assert normalise_topic("BST round") == "Binary Search Tree"


# --------------------------------------------------------------------------
# Normalisation of real spellings
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("TCS", "TCS"),
        ("tcs", "TCS"),
        ("Tata Consultancy Services", "TCS"),
        ("tata consultancy", "TCS"),
        ("TCS NQT", "TCS"),
        ("Infy", "Infosys"),
        ("HCL Technologies", "HCLTech"),
        ("hcl-tech", "HCLTech"),
        ("CTS", "Cognizant"),
        ("Mindtree", "LTIMindtree"),
        ("L&T Infotech", "LTIMindtree"),
        ("Ernst & Young", "EY"),
        ("ernst and young", "EY"),
        ("amazon web services", "Amazon"),
        ("  Wipro  ", "Wipro"),
    ],
)
def test_normalise_company(text: str, expected: str) -> None:
    assert normalise_company(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("DP", "Dynamic Programming"),
        ("dp", "Dynamic Programming"),
        ("dynamic programing", "Dynamic Programming"),
        ("memoization", "Dynamic Programming"),
        ("OOPS", "OOP"),
        ("oops concepts", "OOP"),
        ("object-oriented programming", "OOP"),
        ("OS", "Operating System"),
        ("CN", "Computer Networks"),
        ("hashmap", "Hashing"),
        ("2D array", "Matrix"),
        ("Big O notation", "Time and Space Complexity"),
        ("HLD", "System Design"),
        ("quant", "Quantitative Aptitude"),
        ("brain teasers", "Puzzles"),
    ],
)
def test_normalise_topic(text: str, expected: str) -> None:
    assert normalise_topic(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("reactjs", "React"),
        ("React.js", "React"),
        ("nodejs", "Node.js"),
        ("node js", "Node.js"),
        ("NODE.JS", "Node.js"),
        ("k8s", "Kubernetes"),
        ("sklearn", "scikit-learn"),
        ("postgres", "PostgreSQL"),
        ("dotnet", ".NET"),
        ("asp.net", ".NET"),
        ("ms excel", "Microsoft Excel"),
        ("gcp", "Google Cloud Platform"),
        ("nlp", "Natural Language Processing"),
    ],
)
def test_normalise_skill(text: str, expected: str) -> None:
    assert normalise_skill(text) == expected


def test_a_name_wrapped_in_noise_words_still_maps() -> None:
    """Posts write "DP questions", not "Dynamic Programming"."""
    assert normalise_topic("lots of DP questions") == "Dynamic Programming"
    assert normalise_company("Interview at Deloitte USI, Bengaluru") == "Deloitte"


def test_spring_boot_is_not_spring() -> None:
    """Adjacent is not the same: claiming Spring Boot from "Spring" would
    tell a student they have a skill their resume never mentions."""
    assert normalise_skill("Spring") == "Spring"
    assert normalise_skill("spring mvc") == "Spring"
    assert normalise_skill("springboot") == "Spring Boot"


# --------------------------------------------------------------------------
# Unknown and ambiguous text is handed back untouched
# --------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["Quantum Computing", "Some Startup Pvt Ltd", "", "   ", "???"])
def test_unknown_text_is_returned_unchanged(text: str) -> None:
    """Byte-for-byte unchanged: callers rely on nothing being lost or trimmed."""
    assert normalise_company(text) == text
    assert normalise_topic(text) == text
    assert normalise_skill(text) == text


def test_two_different_names_in_one_label_is_left_unchanged() -> None:
    """Choosing between Graphs and Trees here would be a guess shown as fact."""
    assert normalise_topic("Graphs and Trees") == "Graphs and Trees"
    assert normalise_company("Amazon vs Flipkart") == "Amazon vs Flipkart"


def test_the_same_name_twice_still_maps() -> None:
    """Repeats are one answer, not an ambiguity."""
    assert normalise_company("TCS (Tata Consultancy Services)") == "TCS"


def test_topic_category_is_none_for_an_unmapped_mention() -> None:
    """`None` is what the extraction report counts as unmapped."""
    assert topic_category("Quantum Computing") is None
    assert topic_category("Graphs and Trees") is None
    assert topic_category("dp") == "dsa"
    assert topic_category("Tell me about yourself") == "behavioural"


# --------------------------------------------------------------------------
# alias_key: the one function both sides of a comparison go through
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("TCS", "tcs"),
        ("  HCL-Tech  ", "hcl tech"),
        ("Node.js", "node js"),
        ("C++", "c++"),
        ("C#", "c#"),
        (".NET", "net"),
        ("CI/CD", "ci cd"),
        ("L&T Infotech", "l t infotech"),
        ("ＴＣＳ", "tcs"),  # full-width, as pasted from a PDF
        ("", ""),
    ],
)
def test_alias_key(text: str, expected: str) -> None:
    assert alias_key(text) == expected


# --------------------------------------------------------------------------
# The shipped config files
# --------------------------------------------------------------------------


def test_config_files_load() -> None:
    """A broken config file must fail here, not during a pipeline run."""
    assert len(known_companies()) >= 60, "issue #10 asks for at least 60 companies"
    assert known_topics()
    assert known_skills()


def test_every_shipped_topic_has_a_known_category() -> None:
    categories = {topic_category(topic) for topic in known_topics()}
    assert categories <= TOPIC_CATEGORIES
    # Every category is used: an empty group on the company page is a sign the
    # config lost entries rather than that students stopped being asked.
    assert categories == TOPIC_CATEGORIES


def test_canonical_names_map_to_themselves() -> None:
    """A canonical name is always its own alias, in all three files."""
    for name in known_companies():
        assert normalise_company(name) == name
    for name in known_topics():
        assert normalise_topic(name) == name
    for name in known_skills():
        assert normalise_skill(name) == name


# --------------------------------------------------------------------------
# Loader: a wrong config file must fail loudly
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# Structure or pattern: the two closed lists a question's labels come from
#
# `pipeline/tag_questions.py` offers these lists to the model as the only
# labels it may answer with, and drops anything else to null. A list that
# quietly loses an entry therefore costs accuracy with no error anywhere,
# which is what the first group below is about; the second is the loader
# refusing a `kind` that would put a non-technique into `patterns()`.
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Arrays", "structure"),
        ("2d array", "structure"),      # an alias answers like its canonical name
        ("bst", "structure"),
        ("Two Pointers", "pattern"),
        ("two pointer", "pattern"),
        ("dp", "pattern"),
        ("prefix sums", "pattern"),     # added for issue #51
        ("merge intervals", "pattern"),
        ("Searching", None),            # a dsa topic deliberately left kindless
        ("Data Structures", None),
        ("Time and Space Complexity", None),
        ("OOP", None),                  # not dsa, so it can have no kind
        ("HR Questions", None),
        ("something nobody lists", None),
    ],
)
def test_topic_kind(text: str, expected: str | None) -> None:
    assert topic_kind(text) == expected


def test_the_two_lists_are_disjoint_and_hold_only_dsa_topics() -> None:
    """A topic in both lists would be counted twice on the company page; one
    outside dsa would put "OOP" or "HR Questions" into a technique list."""
    assert not set(structures()) & set(patterns())
    for name in [*structures(), *patterns()]:
        assert topic_category(name) == "dsa", name
        assert name in known_topics(), name


def test_the_shipped_lists_hold_what_the_company_page_groups_by() -> None:
    """Named outright rather than counted, so dropping an entry from
    `config/topics.yaml` fails here instead of silently shrinking a chart."""
    assert set(structures()) == {
        "Arrays", "Strings", "Linked List", "Stack", "Queue", "Trees",
        "Binary Search Tree", "Heap", "Trie", "Graphs", "Matrix",
        "Disjoint Set", "Segment Tree", "Fenwick Tree",
    }
    assert set(patterns()) == {
        "Two Pointers", "Sliding Window", "Binary Search", "Hashing",
        "Dynamic Programming", "Greedy", "Recursion", "Backtracking",
        "Sorting", "Bit Manipulation", "BFS", "DFS", "Divide and Conquer",
        "Math", "Prefix Sum", "Intervals",
    }


def test_the_lists_are_sorted() -> None:
    """They are rendered into an LLM prompt: a list that reshuffled between
    processes would defeat prompt caching and make two runs incomparable."""
    assert structures() == sorted(structures())
    assert patterns() == sorted(patterns())


def test_every_shipped_kind_is_a_known_kind() -> None:
    kinds = {topic_kind(topic) for topic in known_topics()} - {None}
    assert kinds == TOPIC_KINDS


def test_an_unknown_kind_raises(config_dir) -> None:
    config_dir("topics.yaml", {"Arrays": {"category": "dsa", "kind": "technique"}})
    with pytest.raises(ValueError, match="expected one of"):
        structures()


def test_a_kind_on_a_non_dsa_topic_raises(config_dir) -> None:
    """It would reach `patterns()`, which is the list a question's solution
    technique is chosen from - and "OOP" is not a technique."""
    config_dir("topics.yaml", {"OOP": {"category": "core", "kind": "pattern"}})
    with pytest.raises(ValueError, match="kind belongs to 'dsa' topics only"):
        patterns()


def test_a_dsa_topic_may_have_no_kind(config_dir) -> None:
    """`kind` is optional: an umbrella label like "Data Structures" is neither
    a thing to store data in nor a technique, and must stay a legal entry."""
    config_dir("topics.yaml", {"Data Structures": {"category": "dsa", "aliases": ["dsa"]}})
    assert normalise_topic("DSA") == "Data Structures"
    assert topic_kind("Data Structures") is None
    assert structures() == []
    assert patterns() == []


def test_duplicate_alias_across_two_names_raises(config_dir) -> None:
    """There is no safe answer, and keeping the last one would make the result
    depend on the order the file happens to be written in."""
    config_dir("companies.yaml", {"Infosys": ["infy"], "Infosys BPM": ["infy"]})
    with pytest.raises(ValueError, match="claimed by both"):
        normalise_company("infy")


def test_duplicate_alias_under_one_name_is_fine(config_dir) -> None:
    """"n-queens" and "n queens" reduce to the same key; that is not a conflict."""
    config_dir("topics.yaml", {"Backtracking": {"category": "dsa", "aliases": ["n-queens", "n queens"]}})
    assert normalise_topic("N Queens") == "Backtracking"


def test_unknown_topic_category_raises(config_dir) -> None:
    config_dir("topics.yaml", {"OOP": {"category": "behavioral", "aliases": ["oops"]}})
    with pytest.raises(ValueError, match="expected one of"):
        normalise_topic("oops")


def test_topic_without_a_category_raises(config_dir) -> None:
    config_dir("topics.yaml", {"OOP": {"aliases": ["oops"]}})
    with pytest.raises(ValueError, match="expected one of"):
        normalise_topic("oops")


def test_aliases_must_be_a_list_of_strings(config_dir) -> None:
    config_dir("skills.yaml", {"Python": "python3"})
    with pytest.raises(ValueError, match="must be a list of strings"):
        normalise_skill("python3")


def test_a_file_that_is_not_a_mapping_raises(config_dir) -> None:
    config_dir("skills.yaml", ["Python", "Java"])
    with pytest.raises(ValueError, match="expected a mapping"):
        normalise_skill("Python")


def test_a_skill_with_no_aliases_is_allowed(config_dir) -> None:
    """Most skills have no alias worth listing; `Flask: []` must stay legal."""
    config_dir("skills.yaml", {"Flask": [], "Tableau": None})
    assert normalise_skill("flask") == "Flask"
    assert normalise_skill("TABLEAU") == "Tableau"


def test_config_is_parsed_once_per_process(config_dir, monkeypatch: pytest.MonkeyPatch) -> None:
    """Extraction normalises every topic of every round of every post, so the
    files must not be re-read per call."""
    config_dir("companies.yaml", {"TCS": ["tata consultancy services"]})
    loads = 0
    real_load = aliases._load_flat

    def counting_load(path: Path) -> AliasMap:
        nonlocal loads
        loads += 1
        return real_load(path)

    monkeypatch.setattr(aliases, "_load_flat", counting_load)
    reload()
    for _ in range(5):
        assert normalise_company("tcs") == "TCS"
    assert loads == 1

    # ...and `reload()` is the way to pick up an edited file.
    config_dir("companies.yaml", {"Infosys": ["infy"]})
    reload()
    assert normalise_company("infy") == "Infosys"
    assert loads == 2
