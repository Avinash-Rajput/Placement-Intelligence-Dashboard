"""Map the many ways a company, topic or skill is written to one name.

Posts are written by students, in a hurry, from memory: one says "TCS", the
next "Tata Consultancy Services"; one lists "DP", another "dynamic programing"
or "memoization". Left alone, every spelling becomes its own company page and
its own bar in a topic chart, so the site would claim 70 companies asked about
DP when 70 students described the same four companies asking the same topic.
This module is the single place that decides which spelling wins, reading the
three YAML files in `config/` that hold the answer.

Three design decisions worth explaining:

**Matching is whole-word.** The obvious implementation - "does the alias
appear in the text?" - turns "JavaScript" into "Java", because "Java" is a
prefix of it. That one bug would misreport the language of a whole round, so
text and aliases are both reduced to a list of words (`alias_key`) and an
alias only matches a complete run of them. `+` and `#` survive that reduction
so "C++" and "C#" stay single words and cannot be matched by "C".

**An unknown name is returned unchanged.** `normalise_*` never guesses and
never drops data: it answers with the canonical name when the config file
knows the text, and with exactly the text it was given when it does not. The
caller therefore cannot tell "unmapped" from "mapped to itself" by accident,
and an alias missing from the config costs one odd label on the site rather
than a lost experience (CLAUDE.md rule 5: never invent data).

**Ambiguity is also returned unchanged.** "Graphs and Trees" contains two
different canonical topics. Picking one would be a coin flip presented to
students as a fact, so the original text survives and the extraction report
counts it as unmapped - which is the signal that the config needs a new entry.

The config is parsed once per process and cached: `pipeline/extract.py` calls
these functions for every topic of every round of every post, and re-reading
three YAML files per call would dominate its runtime. `reload()` exists for
tests and for a long-running backend that is given an edited config.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Final

import yaml

logger = logging.getLogger(__name__)

#: Where the alias files live. `core/` sits next to `config/` in the repo and
#: nothing here is installed as a package (see pyproject.toml), so the path is
#: derived from this file rather than from the current working directory - a
#: pipeline step must behave the same whichever folder it is run from.
CONFIG_DIR: Final[Path] = Path(__file__).resolve().parent.parent / "config"

COMPANIES_FILE: Final[str] = "companies.yaml"
TOPICS_FILE: Final[str] = "topics.yaml"
SKILLS_FILE: Final[str] = "skills.yaml"

#: The categories `config/topics.yaml` may use. Closed on purpose: the company
#: page groups topics by these and only these, so a typo ("behavioral") must
#: fail the load instead of quietly creating a seventh, empty group.
TOPIC_CATEGORIES: Final[frozenset[str]] = frozenset(
    {"dsa", "core", "aptitude", "design", "behavioural", "language"}
)

#: The kinds a dsa topic may carry. Closed for the same reason the categories
#: are, and with more riding on it: `pipeline/tag_questions.py` sends
#: `structures()` and `patterns()` to the model as the only labels it may
#: answer with, and counts the answers. A typo'd kind would quietly shrink one
#: of those lists, and the questions it would have covered would come back
#: null - a measurable accuracy loss with no error anywhere.
TOPIC_KINDS: Final[frozenset[str]] = frozenset({"structure", "pattern"})

#: The one category `kind` is allowed on. A pattern is a way of solving a
#: coding problem; "OOP" and "HR Questions" have no technique to name, and
#: letting them carry one would put them in a list the frontend groups by.
KIND_CATEGORY: Final[str] = "dsa"

#: Everything that is not a letter, a digit, `+` or `#` separates words. `+`
#: and `#` are kept because they are part of a name ("C++", "C#"); dropping
#: them would collapse both onto "c" and make all three languages one topic.
_WORD_SEPARATOR: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9+#]+")


def alias_key(text: str) -> str:
    """Reduce a name to the form aliases are matched in: lowercase words.

    Both sides of every comparison go through this, which is what makes
    matching case- and punctuation-insensitive without storing "HCLTech",
    "hcltech" and "HCL-Tech" as three aliases. NFKC first, so a name pasted
    from a PDF with full-width or ligature characters matches the plain one.
    """
    folded = unicodedata.normalize("NFKC", text).casefold()
    return _WORD_SEPARATOR.sub(" ", folded).strip()


@dataclass(frozen=True)
class AliasMap:
    """Aliases of one kind of name, ready to match against.

    `by_key` maps an `alias_key` to its canonical name and includes each
    canonical name as an alias of itself. `max_words` is the longest alias in
    words, which bounds the phrase scan in `_scan` - without it that scan would
    try every slice of a long text.
    """

    by_key: Mapping[str, str]
    max_words: int
    #: Canonical topic -> category. Empty for companies and skills, which have
    #: no category; kept on the same object so one cache entry holds one file.
    categories: Mapping[str, str]
    #: Canonical topic -> kind, for the dsa topics that declare one. Sparse on
    #: purpose: a topic absent from here has no kind, which is different from
    #: having a kind we failed to read.
    kinds: Mapping[str, str] = field(default_factory=dict)

    @property
    def canonical_names(self) -> frozenset[str]:
        """The names this map can produce, for callers that need the vocabulary."""
        return frozenset(self.by_key.values())


def _build(entries: Mapping[str, Sequence[str]], source: str) -> dict[str, str]:
    """Turn `{canonical: [alias, ...]}` into `{alias_key: canonical}`.

    Raises on an alias claimed by two different canonical names: that is a
    config bug with no safe resolution (which of the two did the author mean?),
    and silently keeping the last one would make normalisation depend on file
    order. The same alias repeated under one name is harmless and deduped.
    """
    by_key: dict[str, str] = {}
    for canonical, aliases in entries.items():
        for name in (canonical, *(aliases or ())):
            key = alias_key(name)
            if not key:
                raise ValueError(f"{source}: empty alias under {canonical!r}")
            owner = by_key.get(key)
            if owner is not None and owner != canonical:
                raise ValueError(
                    f"{source}: alias {name!r} is claimed by both "
                    f"{owner!r} and {canonical!r}"
                )
            by_key[key] = canonical
    return by_key


def _read_yaml(path: Path) -> dict[str, object]:
    """Read one config file as a mapping, failing loudly on anything else."""
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path.name}: expected a mapping of names, got {type(data).__name__}")
    return data


def _load_flat(path: Path) -> AliasMap:
    """Load a `canonical: [aliases]` file (companies, skills)."""
    raw = _read_yaml(path)
    entries: dict[str, Sequence[str]] = {}
    for canonical, aliases in raw.items():
        if aliases is None:
            aliases = []
        if not isinstance(aliases, list) or not all(isinstance(a, str) for a in aliases):
            raise ValueError(f"{path.name}: aliases of {canonical!r} must be a list of strings")
        entries[str(canonical)] = aliases
    by_key = _build(entries, path.name)
    return AliasMap(
        by_key=by_key,
        max_words=max((len(k.split(" ")) for k in by_key), default=1),
        categories={},
        kinds={},
    )


def _load_topics(path: Path) -> AliasMap:
    """Load `canonical: {category, aliases}` from config/topics.yaml.

    Topics carry a category because the company page groups a round's topics by
    it ("DSA", "Core CS") and the prep plan orders revision by it, so the
    category belongs with the name rather than in a second file that could
    drift out of step with this one.
    """
    raw = _read_yaml(path)
    entries: dict[str, Sequence[str]] = {}
    categories: dict[str, str] = {}
    kinds: dict[str, str] = {}
    for canonical, value in raw.items():
        name = str(canonical)
        if not isinstance(value, dict):
            raise ValueError(f"{path.name}: {name!r} must be a mapping with a category")
        category = value.get("category")
        if category not in TOPIC_CATEGORIES:
            raise ValueError(
                f"{path.name}: {name!r} has category {category!r}, "
                f"expected one of {sorted(TOPIC_CATEGORIES)}"
            )
        kind = value.get("kind")
        if kind is not None:
            if kind not in TOPIC_KINDS:
                raise ValueError(
                    f"{path.name}: {name!r} has kind {kind!r}, "
                    f"expected one of {sorted(TOPIC_KINDS)}"
                )
            if category != KIND_CATEGORY:
                # A kind on a non-dsa topic would put "OOP" or "HR Questions"
                # into `patterns()`, which is the closed list a question's
                # solution technique is chosen from.
                raise ValueError(
                    f"{path.name}: {name!r} is {category!r}, so it cannot have "
                    f"a kind; kind belongs to {KIND_CATEGORY!r} topics only"
                )
            kinds[name] = kind
        aliases = value.get("aliases") or []
        if not isinstance(aliases, list) or not all(isinstance(a, str) for a in aliases):
            raise ValueError(f"{path.name}: aliases of {name!r} must be a list of strings")
        entries[name] = aliases
        categories[name] = category
    by_key = _build(entries, path.name)
    return AliasMap(
        by_key=by_key,
        max_words=max((len(k.split(" ")) for k in by_key), default=1),
        categories=categories,
        kinds=kinds,
    )


@lru_cache(maxsize=1)
def _companies() -> AliasMap:
    return _load_flat(CONFIG_DIR / COMPANIES_FILE)


@lru_cache(maxsize=1)
def _topics() -> AliasMap:
    return _load_topics(CONFIG_DIR / TOPICS_FILE)


@lru_cache(maxsize=1)
def _skills() -> AliasMap:
    return _load_flat(CONFIG_DIR / SKILLS_FILE)


def reload() -> None:
    """Forget the parsed config so the next call re-reads `config/`.

    Needed because the maps are cached for the life of the process: a test that
    points `CONFIG_DIR` at a fixture, and a backend handed an edited config,
    both need a way to invalidate that cache.
    """
    _companies.cache_clear()
    _topics.cache_clear()
    _skills.cache_clear()


def _scan(words: list[str], amap: AliasMap) -> list[str]:
    """Find aliases that appear as whole word-runs in `words`, left to right.

    Longest alias first at each position, so "binary search tree" is read as
    one topic rather than as "binary search" followed by "tree". Matched words
    are consumed for the same reason.
    """
    found: list[str] = []
    index = 0
    while index < len(words):
        for length in range(min(amap.max_words, len(words) - index), 0, -1):
            canonical = amap.by_key.get(" ".join(words[index : index + length]))
            if canonical is not None:
                found.append(canonical)
                index += length
                break
        else:
            index += 1
    return found


def _normalise(text: str, amap: AliasMap) -> str:
    """Canonical name for `text`, or `text` unchanged if unknown or ambiguous."""
    key = alias_key(text)
    if not key:
        return text

    # The whole label is a known name: the common case, since callers pass one
    # mention ("tcs", "DP") rather than a sentence.
    exact = amap.by_key.get(key)
    if exact is not None:
        return exact

    # Otherwise the label may carry noise around a name ("DP questions",
    # "Amazon SDE Intern"). One name in there is an answer; two is a guess.
    distinct = list(dict.fromkeys(_scan(key.split(" "), amap)))
    if len(distinct) == 1:
        return distinct[0]
    if len(distinct) > 1:
        logger.debug("ambiguous name %r matches %s; left unchanged", text, distinct)
    return text


def normalise_company(text: str) -> str:
    """Canonical company name for `text`, or `text` unchanged if unknown.

    >>> normalise_company("tata consultancy services")
    'TCS'
    """
    return _normalise(text, _companies())


def normalise_topic(text: str) -> str:
    """Canonical topic name for `text`, or `text` unchanged if unknown.

    >>> normalise_topic("OOPS concepts")
    'OOP'
    """
    return _normalise(text, _topics())


def normalise_skill(text: str) -> str:
    """Canonical skill name for `text`, or `text` unchanged if unknown.

    >>> normalise_skill("reactjs")
    'React'
    """
    return _normalise(text, _skills())


def topic_category(text: str) -> str | None:
    """Category of the topic `text` names, or `None` if it is not a known topic.

    `None` means "unmapped", which is what the extraction report counts to
    check the config still covers what posts talk about.
    """
    return _topics().categories.get(normalise_topic(text))


def topic_kind(text: str) -> str | None:
    """Kind of the topic `text` names: "structure", "pattern", or `None`.

    `None` covers three different things on purpose - an unknown name, a topic
    outside dsa, and a dsa topic the config gives no kind - because every
    caller treats them the same way: the label is not a pattern, so a
    question's `pattern` stays null rather than being guessed.
    """
    return _topics().kinds.get(normalise_topic(text))


def _of_kind(kind: str) -> list[str]:
    """The canonical topics of one kind, sorted.

    Sorted rather than in file order because the result is rendered into an
    LLM prompt (`pipeline/prompts.py`): a list that reshuffles between
    processes would defeat a provider's prompt caching and make two tagging
    runs impossible to compare.
    """
    return sorted(name for name, value in _topics().kinds.items() if value == kind)


def structures() -> list[str]:
    """The dsa topics that name where data is held: Arrays, Trees, Graphs, ...

    One of the two closed lists `pipeline/tag_questions.py` offers the model.
    """
    return _of_kind("structure")


def patterns() -> list[str]:
    """The dsa topics that name a solution technique: Two Pointers, DP, BFS, ...

    The *only* values a question's `pattern` may take. A question tagged with
    anything outside this list has its pattern dropped to null, because the
    frontend counts patterns and a label it cannot count is worse than none.
    """
    return _of_kind("pattern")


def known_companies() -> frozenset[str]:
    """Every canonical company name, e.g. to seed a company filter."""
    return _companies().canonical_names


def known_topics() -> frozenset[str]:
    """Every canonical topic name."""
    return _topics().canonical_names


def known_skills() -> frozenset[str]:
    """Every canonical skill name."""
    return _skills().canonical_names
