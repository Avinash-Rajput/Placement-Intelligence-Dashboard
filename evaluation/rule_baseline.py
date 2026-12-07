"""Extract interview records from posts with keywords and regexes, no LLM.

This module exists to answer one question with a number: *is the LLM actually
needed?* Issue #15 asks for the comparison, and a comparison is only worth
reading if the thing being compared to is a real attempt. So this is not a
straw man. It splits a post into rounds by its own headings, reads topics and
skills through the same `config/*.yaml` vocabulary the prompt shows the model,
picks a round type by weighted keyword vote, pulls questions out by shape, and
reads pay, year, outcome and experience level with regexes written against
real GeeksforGeeks posts. Where a rule can be made fairer without becoming a
classifier in disguise, it was (see `_year`, `_round_type`).

It is also deliberately honest about what rules cannot do, because that is the
finding:

* **A keyword cannot tell reporting from inference.** The labelling guide's
  hardest rule (section 5.2) is that a round's topics are only the subjects
  the post *names*, never subjects read off its questions. A vocabulary scan
  cannot honour that: "find the longest increasing subsequence" contains no
  topic word, while a sentence that merely mentions C in passing contains
  one. So this baseline over-reports topics it finds words for and
  under-reports topics stated in prose it has no words for, and the
  precision/recall split in `docs/evaluation.md` is exactly that failure
  measured.
* **A regex has no notion of evidence.** `confidence` is a constant here
  (`BASELINE_CONFIDENCE`) because rules cannot say how well a post supports
  their reading. The scorer does not score that field for anyone.
* **Three fields are barely reachable by rule at all** - `role`, `location`
  and `ctc_text` are free text whose wording the post chooses. The rules below
  catch the common phrasings and nothing else.

Design notes worth the words:

**It reads exactly what the model reads.** Title plus body, truncated at
`pipeline.prompts.MAX_POST_CHARS`. Not the url (which names the company the
post may never state), not `published_at` (withheld from the model, so a year
from it would be measuring a different thing - see `_year`). A baseline given
more evidence than the model would flatter itself.

**It shares the project's vocabulary, not its own.** Company, topic and skill
names come from `core.aliases`, so "DP" and "dynamic programing" land on
`Dynamic Programming` here as they do everywhere else, and the comparison is
not polluted by two modules spelling the same topic differently. The output
then passes through `pipeline.extract.normalise_names` - the same
post-processing the LLM's answer gets - and validates as the same
`ExperienceRecord`, so one scorer reads both files.

**`--mode null` is part of the measurement.** The labelling guide (section 7)
warns that most fields in the key are null or one value most of the time, and
that an extractor which always answers null scores well on them. A table with
only "rules" and "LLM" in it hides that; the degenerate baseline is the floor
both are standing on, so it is cheap to produce and reported beside them.

Usage:
    # predictions for the 50 labelled posts
    python -m evaluation.rule_baseline \
        --in data/clean/posts_anon.jsonl \
        --out data/extracted/gold50_rule_baseline.jsonl \
        --only evaluation/labelled/real_gold_50.jsonl

    # the all-null floor, for the same posts
    python -m evaluation.rule_baseline \
        --in data/clean/posts_anon.jsonl \
        --out data/extracted/gold50_null_baseline.jsonl \
        --only evaluation/labelled/real_gold_50.jsonl --mode null

Re-running overwrites the output: this step costs nothing and has no cache.
"""

from __future__ import annotations

import argparse
import logging
import re
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Final

from pydantic import ValidationError

from core.aliases import (
    alias_key,
    known_companies,
    known_skills,
    known_topics,
    normalise_company,
    normalise_skill,
    normalise_topic,
)
from core.schema import (
    YEAR_MIN,
    Difficulty,
    ExperienceRecord,
    Outcome,
    Post,
    RoundType,
    YearSource,
)
from pipeline.extract import normalise_names
from pipeline.io import read_jsonl, write_jsonl
from pipeline.prompts import MAX_POST_CHARS

log = logging.getLogger(__name__)

#: What the baseline reports for `confidence`. Required by the schema and
#: meaningless here: rules cannot judge how well a post supports their own
#: reading. 0.5 rather than 0.9 or 0.0 so nobody reads it as either a claim or
#: a disclaimer. `evaluation/score_extraction.py` does not score this field -
#: the key holds 0.9 on all 50 posts, so it carries no information for anyone.
BASELINE_CONFIDENCE: Final[float] = 0.5

#: Longest alias in `config/*.yaml` today, in words ("why do you want to join
#: us" is seven). The window scan needs an upper bound or it would try every
#: slice of a post; a cap that is too small silently loses the long aliases,
#: so it is written here next to the reason rather than guessed at the call
#: site. `core.aliases` exposes no maximum, hence the constant.
MAX_ALIAS_WORDS: Final[int] = 7

#: A one- or two-character name ("C", "Go", "R") is a word of ordinary English
#: as often as it is a technology, and matching it in lower case turns "go
#: through the code" into the Go language. Short matches therefore have to be
#: capitalised in the post. Longer names ("Java", "DBMS") do not: there is no
#: English word they collide with.
SHORT_NAME_CHARS: Final[int] = 2

#: Characters that make up a word, matching `core.aliases.alias_key`'s own
#: rule, so a token here is exactly one alias word there. `+` and `#` are part
#: of a name ("C++", "C#").
_WORD: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9+#]+")


# --------------------------------------------------------------------------
# Tokens and vocabulary scanning
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Token:
    """One word of a post, in the post's spelling and in alias form.

    Both are needed: aliases match on `key`, while the short-name rule above
    needs to know whether the post wrote "Go" or "go".
    """

    surface: str
    key: str


def tokenise(text: str) -> list[Token]:
    """Split text into the words aliases are matched on.

    NFKC first for the same reason `core.aliases.alias_key` does it: a name
    pasted out of a PDF with full-width characters should match the plain one.
    """
    normalised = unicodedata.normalize("NFKC", text)
    return [
        Token(surface=match.group(), key=alias_key(match.group()))
        for match in _WORD.finditer(normalised)
    ]


def _is_tight(phrase: str, canonical: str, normalise: Callable[[str], str]) -> bool:
    """Is `phrase` the shortest window that yields `canonical`?

    `core.aliases.normalise_*` answers with a canonical name both when the
    whole label is an alias *and* when the label merely contains one ("DP
    questions" -> `Dynamic Programming`). That second behaviour is right for
    its callers and wrong for a scan over running text: without this check,
    every seven-word window holding one topic word would match, and a post
    would report a topic per sentence.

    So a multi-word match is accepted only if dropping either end changes the
    answer - which is what makes "binary search tree" one topic rather than
    "binary search" plus noise, while "asked about dbms queries" shrinks to
    "dbms".
    """
    words = phrase.split(" ")
    if len(words) == 1:
        return True
    return (
        normalise(" ".join(words[1:])) != canonical
        and normalise(" ".join(words[:-1])) != canonical
    )


def scan_vocabulary(
    tokens: Sequence[Token],
    normalise: Callable[[str], str],
    vocabulary: frozenset[str],
) -> list[str]:
    """Find canonical names from one `config/` vocabulary in a run of tokens.

    Longest match first at each position, matched words consumed, which is how
    "binary search tree" beats "binary search" - the same rule
    `core.aliases` applies internally, reproduced here because the scan over a
    whole post is not part of its public surface.

    Returns names in the order they appear, with repeats: a caller that wants
    a set gets one from the schema's own list validator, and the order is
    information (a round lists its subjects in the order it covered them).
    """
    found: list[str] = []
    index = 0
    while index < len(tokens):
        window_max = min(MAX_ALIAS_WORDS, len(tokens) - index)
        for length in range(window_max, 0, -1):
            window = tokens[index : index + length]
            phrase = " ".join(token.key for token in window)
            canonical = normalise(phrase)
            if (
                canonical in vocabulary
                and _is_tight(phrase, canonical, normalise)
                and _survives_short_name_rule(window, phrase)
            ):
                found.append(canonical)
                index += length
                break
        else:
            index += 1
    return found


def _survives_short_name_rule(window: Sequence[Token], phrase: str) -> bool:
    """Reject a very short match the post wrote in lower case. See `SHORT_NAME_CHARS`."""
    if len(phrase) > SHORT_NAME_CHARS:
        return True
    return any(token.surface != token.surface.lower() for token in window)


def _unique(names: Iterable[str]) -> list[str]:
    """Drop repeats, keeping the first spelling and the order."""
    return list(dict.fromkeys(names))


# --------------------------------------------------------------------------
# Rounds
# --------------------------------------------------------------------------

#: Lines that start a round. Posts announce a stage either by number ("Round
#: 1:-", "Round-2", "2nd Round") or by name ("Online Assessment", "Technical
#: Interview", "HR Round"), usually on a line of its own, which is the only
#: signal available without reading the prose. Written as one alternation so
#: the scan stays a single pass per line.
_ROUND_HEADING: Final[re.Pattern[str]] = re.compile(
    r"""^\s*(?:
        (?:round|phase|stage)\s*[-:#.]?\s*\d+              # Round 2, Stage-3
      | \d+\s*(?:st|nd|rd|th)?\s*[-:.)]?\s*round           # 2nd round, 3) round
      | (?:first|second|third|fourth|fifth|sixth|final|last)\s+round
      | (?:online|written|aptitude|coding|technical|telephonic|virtual|group)
        \s+(?:assessment|test|exam(?:ination)?|round|interview|discussion)
      | (?:online\s+)?assessment\s+round
      | (?:hr|human\s+resource|managerial|manager|behaviou?ral|personal|panel|
           system\s+design|machine\s+coding|case\s+study|puzzle|essay)
        \s+(?:round|interview|discussion)?
      | (?:hr|technical|managerial|coding|aptitude)\s*[-:]\s*
      | interview\s+round
      | pre[-\s]?placement\s+interview
    )\b""",
    re.IGNORECASE | re.VERBOSE,
)

#: How long a round's `name` may be. A heading is a label, and a post that
#: buries "Round 2" in the middle of a paragraph gives a whole paragraph as
#: the match; cutting it keeps the field a name rather than a retelling.
MAX_ROUND_NAME_CHARS: Final[int] = 80

#: Keyword votes per round type. The labelling guide (5.1) types a round by
#: what the post *spends* it on, so the rules count evidence instead of
#: stopping at the first word found: a "Technical Round" that turns out to be
#: all aptitude sections should not be typed off its title alone. The heading
#: still outweighs the body (`_HEADING_WEIGHT`), because the post's own label
#: is the single best piece of evidence there is.
_TYPE_KEYWORDS: Final[Mapping[RoundType, tuple[str, ...]]] = {
    RoundType.APTITUDE: (
        "aptitude", "quantitative", "quant", "logical reasoning", "verbal",
        "psychometric", "amcat", "mcq", "reasoning", "english", "comprehension",
        "data interpretation", "numerical",
    ),
    RoundType.CODING: (
        "coding", "code", "codes", "programming", "program", "dsa", "algorithm",
        "data structure", "compiler", "test case", "hackerrank", "leetcode",
        "codility", "hackerearth", "online judge", "time complexity", "debugging",
    ),
    RoundType.TECHNICAL: (
        "technical", "oops", "oop", "dbms", "sql", "operating system",
        "computer network", "system design", "project", "resume", "interviewer",
        "cs fundamental", "core subject", "api", "database",
    ),
    RoundType.HR: (
        "hr", "human resource", "managerial", "manager", "behavioural",
        "behavioral", "salary", "relocation", "notice period", "family",
        "strengths", "weakness", "why do you want", "yourself", "fit",
        "motivation",
    ),
    RoundType.OTHER: (
        "group discussion", "gd", "machine coding", "take home", "assignment",
        "essay", "case study", "presentation", "typing test",
    ),
}

#: How much more a keyword in the heading counts than one in the body. Four
#: rather than two so a clearly labelled round is not out-voted by a long
#: paragraph that happens to mention code; and not infinite, because mixed
#: rounds ("OA: aptitude + 2 coding questions") are common and the guide asks
#: for the balance of the account, not the title.
_HEADING_WEIGHT: Final[int] = 4

#: Difficulty words as posts write them. Order matters only within a value;
#: the *first* difficulty word in a segment wins (see `_difficulty`).
_DIFFICULTY_WORDS: Final[Mapping[Difficulty, tuple[str, ...]]] = {
    Difficulty.EASY: ("easy", "easily", "simple", "straightforward", "basic", "cakewalk"),
    Difficulty.MEDIUM: ("medium", "moderate", "average", "intermediate"),
    Difficulty.HARD: (
        "hard", "difficult", "tough", "brutal", "challenging", "tricky", "lengthy",
    ),
}

_DIFFICULTY_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"\b(" + "|".join(
        word for words in _DIFFICULTY_WORDS.values() for word in words
    ) + r")\b",
    re.IGNORECASE,
)

_DIFFICULTY_BY_WORD: Final[Mapping[str, Difficulty]] = {
    word: value for value, words in _DIFFICULTY_WORDS.items() for word in words
}


@dataclass(frozen=True)
class Segment:
    """A round heading and the lines that follow it, up to the next heading."""

    name: str
    body: str

    @property
    def text(self) -> str:
        """Heading and body together, for keyword votes that span both."""
        return f"{self.name}\n{self.body}"


def split_rounds(text: str) -> tuple[list[Segment], str]:
    """Split a post into round segments and the prose outside them.

    The leftover matters as much as the segments: a post's verdict on the
    process as a whole ("overall it was a moderate process") and its outcome
    live in the preamble and the closing lines, not inside a round, and
    `overall_difficulty` is read from there (see `_overall_difficulty`) so a
    sentence about one round is not promoted to a sentence about all of them.
    """
    segments: list[Segment] = []
    outside: list[str] = []
    current: Segment | None = None
    body: list[str] = []

    def close() -> None:
        if current is not None:
            segments.append(Segment(name=current.name, body="\n".join(body)))

    for line in text.splitlines():
        if _ROUND_HEADING.match(line):
            close()
            body = []
            current = Segment(name=_round_name(line), body="")
            continue
        if current is None:
            outside.append(line)
        else:
            body.append(line)
    close()
    return segments, "\n".join(outside)


def _round_name(line: str) -> str:
    """Trim a heading line down to the round's label.

    Cut at the first sentence end when the line runs on, because a heading
    that continues into prose ("Round 2: DSA. The interviewer began by...")
    gives its label up to the full stop and nothing after it is a name.
    """
    name = line.strip().strip("-:*•# \t")
    sentence_end = re.search(r"[.!?](?:\s|$)", name)
    if sentence_end is not None and sentence_end.start() >= 3:
        name = name[: sentence_end.start()]
    name = name.strip().strip("-:*•# \t")
    if len(name) > MAX_ROUND_NAME_CHARS:
        name = name[:MAX_ROUND_NAME_CHARS].rsplit(" ", 1)[0]
    return name or "Round"


def _count_words(haystack: str, words: Iterable[str]) -> int:
    """Count whole-word occurrences of any of `words` in `haystack`.

    Whole-word because the alternative turns "gd" into a hit inside "widget"
    and "hr" into one inside "through" - the same trap `core.aliases`
    documents, in a cheaper form because these phrases are fixed.
    """
    lowered = haystack.casefold()
    return sum(
        len(re.findall(rf"\b{re.escape(word)}\b", lowered)) for word in words
    )


def _round_type(segment: Segment) -> RoundType:
    """Type a round by weighted keyword vote, defaulting to `other`.

    A tie, or no keyword at all, gives `other` rather than a guess at the
    nearest plausible type: `RoundType.OTHER` exists for exactly the rounds
    that do not fit, and inventing a type for an unreadable round would be
    the kind of confident wrong answer this project treats as worse than a
    blank (CLAUDE.md rule 5).
    """
    scores: dict[RoundType, int] = {}
    for round_type, words in _TYPE_KEYWORDS.items():
        scores[round_type] = (
            _HEADING_WEIGHT * _count_words(segment.name, words)
            + _count_words(segment.body, words)
        )
    best = max(scores.values())
    if best == 0:
        return RoundType.OTHER
    winners = [rt for rt, score in scores.items() if score == best]
    return winners[0] if len(winners) == 1 else RoundType.OTHER


def _difficulty(text: str) -> Difficulty | None:
    """The first difficulty word in `text`, mapped to the enum, or `None`.

    First rather than most frequent: a post that says "the OA was easy" and
    then spends a paragraph on a difficult question is reporting the first and
    narrating the second. This is also the rule that cannot be made right -
    the guide (5.4) forbids reading difficulty off the questions, and a regex
    cannot tell "the round was tough" from "the second question was tough",
    which is visible in the baseline's difficulty precision.
    """
    match = _DIFFICULTY_PATTERN.search(text)
    if match is None:
        return None
    return _DIFFICULTY_BY_WORD[match.group(1).casefold()]


# --------------------------------------------------------------------------
# Questions
# --------------------------------------------------------------------------

#: How a question looks when a post writes one down. Three shapes, because
#: posts use all three: an actual question ("What is a deadlock?"), a list
#: item ("1. Trapping Rain Water"), and an imperative problem statement
#: ("Reverse a linked list in groups of k").
_LIST_ITEM: Final[re.Pattern[str]] = re.compile(r"^\s*(?:\(?\d+[.)\]]|[-*•>])\s+(?P<body>.+)$")

_QUESTION_OPENERS: Final[tuple[str, ...]] = (
    "what", "why", "how", "when", "where", "which", "who", "whose",
    "explain", "describe", "define", "differentiate", "difference between",
    "implement", "write", "wap", "find", "given", "print", "reverse", "sort",
    "search", "design", "solve", "code", "construct", "check", "count",
    "merge", "detect", "remove", "rotate", "tell me", "introduce",
    "do you", "are you", "can you", "have you", "asked about", "asked me",
)

_QUESTION_OPENER_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^(?:" + "|".join(re.escape(opener) for opener in _QUESTION_OPENERS) + r")\b",
    re.IGNORECASE,
)

#: Longest `ctc_text` the fallback may return. The field is the post's own
#: wording, and when no figure parses the smallest honest unit is the sentence
#: that mentions pay - cut here so a run-on paragraph does not become the
#: value the site shows.
MAX_CTC_TEXT_CHARS: Final[int] = 200

#: Shortest and longest a question entry may be. The floor drops list
#: furniture ("2.", "Yes"), the ceiling keeps an entry a question rather than
#: the paragraph it sat in - the guide (5.3) asks for one line each.
MIN_QUESTION_CHARS: Final[int] = 12
MAX_QUESTION_CHARS: Final[int] = 200

#: Sentence boundary: a full stop, question mark or exclamation followed by
#: space. Deliberately crude - "e.g." and "Ph.D" split wrongly - because the
#: alternative is a sentence tokeniser, and a dependency for a baseline whose
#: job is to be beaten is not worth it (CLAUDE.md rule 9).
_SENTENCE_SPLIT: Final[re.Pattern[str]] = re.compile(r"(?<=[.!?])\s+")


def find_questions(text: str) -> list[str]:
    """Pull question-shaped sentences and list items out of a round's text.

    A count is not a question (guide 5.3), and `MIN_QUESTION_CHARS` is what
    enforces that in practice: "There were 4 coding questions" is a sentence
    about questions, not one of them, and nothing here turns it into four
    entries.
    """
    found: list[str] = []
    for line in text.splitlines():
        item = _LIST_ITEM.match(line)
        if item is not None:
            found.extend(_clean_questions([item.group("body")]))
            continue
        found.extend(
            _clean_questions(
                sentence
                for sentence in _SENTENCE_SPLIT.split(line)
                if sentence.strip().endswith("?")
                or _QUESTION_OPENER_PATTERN.match(sentence.strip())
            )
        )
    return _unique(found)


def _clean_questions(candidates: Iterable[str]) -> list[str]:
    """Trim candidate questions and drop the ones that are not usable."""
    kept: list[str] = []
    for candidate in candidates:
        text = re.sub(r"\s+", " ", candidate).strip().strip("-*•> \t")
        if len(text) < MIN_QUESTION_CHARS:
            continue
        if len(text) > MAX_QUESTION_CHARS:
            text = text[:MAX_QUESTION_CHARS].rsplit(" ", 1)[0]
        kept.append(text)
    return kept


# --------------------------------------------------------------------------
# Post-level fields
# --------------------------------------------------------------------------

#: Words whose presence makes a post look like an interview write-up. Used as
#: a vote, not a trigger: a single "interview" appears in posts about college
#: admissions too, which is why `_is_interview_experience` needs several.
_EXPERIENCE_MARKERS: Final[tuple[str, ...]] = (
    "interview", "interviewer", "round", "rounds", "shortlisted", "hr",
    "resume", "selected", "recruitment", "placement", "hiring", "offer",
    "candidate", "aptitude", "coding",
)

#: How many distinct markers a post needs when neither its title says
#: "interview" nor any round heading was found. Four is strict enough to
#: exclude the college-journey and syllabus posts in the corpus and loose
#: enough for a terse write-up.
MIN_EXPERIENCE_MARKERS: Final[int] = 4

#: Company name as the title spells it, when `config/companies.yaml` has never
#: heard of it. Most GFG titles are "<Company> Interview Experience for
#: <Role>", so the words before the phrase are a real signal and dropping them
#: would hand the long tail to the LLM for free.
_TITLE_COMPANY: Final[re.Pattern[str]] = re.compile(
    r"^(?P<company>[^|,(]{2,60}?)\s+(?:interview|recruitment|hiring|placement|campus)\b",
    re.IGNORECASE,
)

#: Role, from the phrasings posts actually use. Tried in order; the first
#: match wins.
_ROLE_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(
        r"interview\s+experience\s+for\s+(?:the\s+)?(?:(?:role|post|position)\s+of\s+)?"
        r"(?P<role>[A-Za-z0-9/&+.\- ]{3,60})",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:role|post|position|profile|designation)\s*(?:of|:|was|is)\s*"
        r"(?P<role>[A-Za-z0-9/&+.\- ]{3,60})",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:hiring|recruiting|selection)\s+for\s+(?:the\s+)?(?:role\s+of\s+)?"
        r"(?P<role>[A-Za-z0-9/&+.\- ]{3,60})",
        re.IGNORECASE,
    ),
)

#: Words a role string must not end on: the regexes above happily swallow the
#: conjunction that follows the role ("for SDE and the process was...").
_ROLE_TRAILING_NOISE: Final[re.Pattern[str]] = re.compile(
    r"\s+(?:and|at|in|on|with|from|during|the|a|an|was|were|is|are|which|that)$",
    re.IGNORECASE,
)

#: Experience bands, as posts state them. A stated year count wins over a
#: word, because "2 years of experience" is specific and "fresher" is often
#: boilerplate in the same post.
_YOE: Final[re.Pattern[str]] = re.compile(
    r"\b(?P<years>\d{1,2})(?:\.\d)?\s*\+?\s*(?:years?|yrs?|yoe)\b"
    r"(?:\s+(?:of\s+)?(?:work\s+|industry\s+|professional\s+)?experience)?",
    re.IGNORECASE,
)

_INTERN_WORDS: Final[tuple[str, ...]] = ("intern", "internship", "summer intern")
_FRESHER_WORDS: Final[tuple[str, ...]] = (
    "fresher", "freshers", "fresh graduate", "final year", "on-campus",
    "on campus", "graduate", "college placement", "batch",
)

#: Years are everywhere in these posts - CGPA cut-offs, batch years, "10th in
#: 2016". A year near a word about the hiring event is far more likely to be
#: the year of the interview, so that is tried first and a bare year second.
_EVENT_WORDS: Final[str] = (
    r"interview|interviewed|drive|placement|recruitment|hiring|campus|visited|"
    r"came|round|offer|joined|selected|assessment|batch\s+of"
)
_YEAR: Final[re.Pattern[str]] = re.compile(r"\b(?P<year>(?:19|20)\d{2})\b")
_YEAR_NEAR_EVENT: Final[re.Pattern[str]] = re.compile(
    rf"(?:(?:{_EVENT_WORDS})\W{{0,40}}\b(?P<before>(?:19|20)\d{{2}})\b"
    rf"|\b(?P<after>(?:19|20)\d{{2}})\b\W{{0,40}}(?:{_EVENT_WORDS}))",
    re.IGNORECASE,
)

#: Outcome phrases. Both lists are searched over the whole post and the match
#: that appears *last* wins, because a write-up narrates its setbacks on the
#: way to its ending - "I was rejected in my first attempt ... finally I got
#: the offer" is a selection, and the last mention is the one that says so.
_SELECTED_PHRASES: Final[tuple[str, ...]] = (
    "i was selected", "got selected", "i got the offer", "received the offer",
    "offer letter", "i was placed", "got placed", "i cleared all",
    "cleared all the rounds", "selected for the role", "i am selected",
    "finally selected", "happy to share that i", "got the job",
)
_REJECTED_PHRASES: Final[tuple[str, ...]] = (
    "i was rejected", "got rejected", "was not selected", "did not get selected",
    "didn't get selected", "could not clear", "couldn't clear", "did not clear",
    "didn't clear", "was eliminated", "got eliminated", "did not make it",
    "didn't make it", "never heard back", "no response from",
    "i did not qualify", "didn't qualify",
)

#: Pay. `ctc_lpa` is only ever read from an annual figure: a monthly stipend
#: goes in `ctc_text` and is never multiplied out, which is both the schema's
#: rule and the guide's (4.10).
_LPA: Final[re.Pattern[str]] = re.compile(
    r"(?P<low>\d{1,3}(?:\.\d{1,2})?)\s*(?:-|to|–|—)?\s*(?:\d{1,3}(?:\.\d{1,2})?)?\s*"
    r"(?:lpa|l\.p\.a|lakhs?\s*(?:per\s*annum|p\.?a\.?)?|lacs?)\b",
    re.IGNORECASE,
)
_ANNUAL_RUPEES: Final[re.Pattern[str]] = re.compile(
    r"(?:rs\.?|inr|₹)?\s*(?P<amount>\d{1,2}(?:,\d{2,3})+|\d{6,8})\s*"
    r"(?:(?:rs\.?|inr|₹)\s*)?(?:per\s*annum|p\.?a\.?|annually|per\s*year|/\s*year|a\s*year)",
    re.IGNORECASE,
)
_MONTHLY: Final[re.Pattern[str]] = re.compile(
    # The amount alternation is grouped on purpose: at the top level, `|`
    # would split the whole pattern and the "per month" requirement would
    # apply to only one branch, so any comma-grouped number in the post
    # ("10,000 students applied") would read as a stipend.
    r"(?:rs\.?|inr|₹)?\s*(?:\d{1,2}(?:,\d{3})+|\d{4,6})\s*"
    r"(?:(?:rs\.?|inr|₹)\s*)?(?:per\s*month|p\.?m\.?|/\s*month|monthly|a\s*month)",
    re.IGNORECASE,
)
_PAY_WORDS: Final[re.Pattern[str]] = re.compile(
    r"\b(?:ctc|package|salary|stipend|compensation|lpa|lakhs?)\b", re.IGNORECASE
)

#: Location, from the two phrasings that are safe to read. Anything looser
#: ("in Hyderabad" anywhere in a post) picks up the college's city, the
#: candidate's home town and the venue of a different company's drive, so this
#: field is mostly left null - honestly, rather than filled with a guess.
_LOCATION_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"\blocation\s*(?:[:\-]|was|is)\s*(?P<place>[A-Z][A-Za-z.\- ]{2,40})"),
    re.compile(
        r"\b(?:based\s+(?:in|out\s+of)|office\s+(?:in|at)|posting\s+(?:in|at)|"
        r"job\s+location\s*(?:[:\-]|was|is)?)\s*(?P<place>[A-Z][A-Za-z.\- ]{2,40})"
    ),
)

#: Trailing words the location regexes swallow, same problem as `_ROLE_*`.
_PLACE_TRAILING_NOISE: Final[re.Pattern[str]] = re.compile(
    r"\s+(?:and|the|was|were|is|are|office|branch|for|with|which|that|where)$",
    re.IGNORECASE,
)


def _latest_phrase(text: str, phrases: Iterable[str]) -> int:
    """Index of the last occurrence of any phrase, or -1 if none appear."""
    lowered = text.casefold()
    return max((lowered.rfind(phrase) for phrase in phrases), default=-1)


def _is_interview_experience(title: str, text: str, rounds: Sequence[Segment]) -> bool:
    """Decide whether the post is a first-hand interview account.

    Three ways to qualify, in falling order of how much they prove: the title
    says "interview", a round heading was found, or the body uses at least
    `MIN_EXPERIENCE_MARKERS` different interview words. The third exists for
    the write-ups that use no headings at all; it is also where the false
    positives come from, since a company profile or a preparation guide
    discusses the same vocabulary without anyone being interviewed.
    """
    if re.search(r"\binterview", title, re.IGNORECASE):
        return True
    if rounds:
        return True
    lowered = text.casefold()
    present = sum(
        1 for marker in _EXPERIENCE_MARKERS if re.search(rf"\b{marker}\b", lowered)
    )
    return present >= MIN_EXPERIENCE_MARKERS


def _company(title: str, text: str) -> str | None:
    """Best guess at the company, from the title first and the body second.

    The title is tried first because GFG titles name the company in the first
    position almost always, and a body mentions other employers (the previous
    company, the one a friend joined). Within the body the *most frequent*
    canonical company wins, which is the one cheap defence against that.
    """
    companies = known_companies()
    in_title = scan_vocabulary(tokenise(title), normalise_company, companies)
    if in_title:
        return in_title[0]

    match = _TITLE_COMPANY.match(title.strip())
    if match is not None:
        candidate = match.group("company").strip(" -:•")
        # "[URL] / Josh Technology" and friends: a placeholder is not a name.
        candidate = re.sub(r"\[(?:NAME|EMAIL|PHONE|URL)\]", "", candidate).strip(" /-")
        if len(candidate) >= 2:
            return candidate

    in_text = scan_vocabulary(tokenise(text), normalise_company, companies)
    if not in_text:
        return None
    return max(set(in_text), key=in_text.count)


def _role(title: str, text: str) -> str | None:
    """Role from the title's "... for <role>" shape, or a stated role in the body."""
    for pattern in _ROLE_PATTERNS:
        for haystack in (title, text):
            match = pattern.search(haystack)
            if match is None:
                continue
            role = re.sub(r"\s+", " ", match.group("role")).strip(" -:,.")
            role = _ROLE_TRAILING_NOISE.sub("", role).strip(" -:,.")
            if len(role) >= 3:
                return role
    return None


def _year(title: str, text: str) -> int | None:
    """The year the post states, preferring one next to a hiring word.

    Only the post's own text is read - never `published_at`. The model is not
    shown the publication date (`pipeline/prompts.py`), the key labels `year`
    as "the year the post states" (guide 4.4), and the inference from the post
    date is a separate step in `pipeline/extract.py` tagged
    `year_source="post_date"`. A baseline that peeked at the date would score
    on a field the others were not asked about.
    """
    haystack = f"{title}\n{text}"
    near = _YEAR_NEAR_EVENT.search(haystack)
    if near is not None:
        year = int(near.group("before") or near.group("after"))
        if _plausible(year):
            return year
    for match in _YEAR.finditer(haystack):
        year = int(match.group("year"))
        if _plausible(year):
            return year
    return None


def _plausible(year: int) -> bool:
    """Is this a year an interview could have happened in?

    The same window `core/schema.py` enforces - `YEAR_MIN` to one past the
    current year - applied here so the baseline does not hand the schema a
    value it will null out and then look as though it answered.
    """
    return YEAR_MIN <= year <= date.today().year + 1


def _experience_level(title: str, text: str) -> str | None:
    """Experience band from a stated year count, or from "intern"/"fresher"."""
    haystack = f"{title}\n{text}"
    years_match = _YOE.search(haystack)
    if years_match is not None:
        years = int(years_match.group("years"))
        if years <= 0:
            return "fresher"
        if years <= 3:
            return "1-3"
        if years <= 7:
            return "3-7"
        return "7+"
    lowered = haystack.casefold()
    if any(re.search(rf"\b{word}\b", lowered) for word in _INTERN_WORDS):
        return "intern"
    if any(re.search(rf"\b{word}\b", lowered) for word in _FRESHER_WORDS):
        return "fresher"
    return None


def _outcome(text: str) -> Outcome:
    """Selected, rejected or unknown, from the last outcome phrase in the post."""
    selected_at = _latest_phrase(text, _SELECTED_PHRASES)
    rejected_at = _latest_phrase(text, _REJECTED_PHRASES)
    if selected_at < 0 and rejected_at < 0:
        return Outcome.UNKNOWN
    return Outcome.SELECTED if selected_at > rejected_at else Outcome.REJECTED


def _overall_difficulty(outside_rounds: str) -> Difficulty | None:
    """Difficulty of the process as a whole, read only from prose outside the rounds.

    Guide 5.4: a verdict on one round is not a verdict on the process, and
    `overall_difficulty` must not be averaged from the rounds. Restricting the
    search to the text that sits outside every round segment is the closest a
    rule can get to that - it still cannot tell "the process was tough" from
    "the market is tough", which is why this field is one of the baseline's
    worst.
    """
    return _difficulty(outside_rounds)


def _pay(text: str) -> tuple[float | None, str | None]:
    """Return `(ctc_lpa, ctc_text)` for whatever pay the post mentions.

    `ctc_text` prefers the tight match ("6-8 LPA") and falls back to the
    sentence that mentions pay, because the field is defined as the post's own
    wording and a sentence is the smallest honest unit when no figure parses.
    A monthly stipend sets `ctc_text` only: multiplying it to a year is the
    one conversion both the schema and the guide forbid outright.
    """
    lpa = _LPA.search(text)
    if lpa is not None:
        return float(lpa.group("low")), lpa.group().strip()

    annual = _ANNUAL_RUPEES.search(text)
    if annual is not None:
        rupees = float(annual.group("amount").replace(",", ""))
        return rupees / 100_000, annual.group().strip()

    monthly = _MONTHLY.search(text)
    if monthly is not None:
        return None, monthly.group().strip()

    for sentence in _SENTENCE_SPLIT.split(text):
        if _PAY_WORDS.search(sentence):
            trimmed = re.sub(r"\s+", " ", sentence).strip()
            return None, trimmed[:MAX_CTC_TEXT_CHARS]
    return None, None


def _location(text: str) -> str | None:
    """Location, but only where the post labels it as one. See `_LOCATION_PATTERNS`."""
    for pattern in _LOCATION_PATTERNS:
        match = pattern.search(text)
        if match is None:
            continue
        place = re.sub(r"\s+", " ", match.group("place")).strip(" -:,.")
        place = _PLACE_TRAILING_NOISE.sub("", place).strip(" -:,.")
        if len(place) >= 3:
            return place
    return None


# --------------------------------------------------------------------------
# Putting one post together
# --------------------------------------------------------------------------


def extract_one(post: Post) -> ExperienceRecord:
    """Extract one post with rules only, returning the same shape the LLM does.

    Validated as `ExperienceRecord` so the scorer reads one file format, and
    so the schema's own normalisation (blank to null, implausible numbers to
    null, repeats dropped) applies to the baseline exactly as it applies to
    the model. Never returns `None`: rules cannot fail the way a provider can,
    and a post they can make nothing of comes back as empty fields - which is
    a prediction, and is scored as one.
    """
    title = post.title
    body = post.text[:MAX_POST_CHARS]
    full = f"{title}\n{body}"

    segments, outside = split_rounds(body)
    rounds = [
        {
            "name": segment.name,
            "type": _round_type(segment),
            "topics": _unique(
                scan_vocabulary(tokenise(segment.text), normalise_topic, known_topics())
            ),
            "questions": find_questions(segment.text),
            "difficulty": _difficulty(segment.text),
        }
        for segment in segments
    ]

    is_experience = _is_interview_experience(title, body, segments)
    ctc_lpa, ctc_text = _pay(full)
    year = _year(title, body)

    data: dict[str, Any] = {
        "is_interview_experience": is_experience,
        "company": _company(title, body),
        "role": _role(title, body),
        "year": year,
        "experience_level": _experience_level(title, body),
        "rounds": rounds,
        "overall_difficulty": _overall_difficulty(outside),
        "outcome": _outcome(full),
        "skills_mentioned": _unique(
            scan_vocabulary(tokenise(full), normalise_skill, known_skills())
        ),
        "ctc_lpa": ctc_lpa,
        "ctc_text": ctc_text,
        "location": _location(full),
        "confidence": BASELINE_CONFIDENCE,
        "post_id": post.post_id,
        "source": post.source,
        # Never `post_date`: see `_year`. A year found here was found in the
        # text, which is what "stated" means.
        "year_source": YearSource.STATED if year is not None else None,
    }
    # The same post-processing the model's answer gets, so a difference in the
    # table is a difference in reading the post and not in spelling a name.
    return ExperienceRecord.model_validate(normalise_names(data))


def empty_one(post: Post) -> ExperienceRecord:
    """The degenerate prediction: nothing was found, for any post.

    The floor the table needs. `is_interview_experience` has to be a bool and
    `outcome` has to be an enum, so "answer nothing" means false and
    "unknown" - which, as the guide warns, is already the right answer often
    enough to score respectably.
    """
    return ExperienceRecord.model_validate(
        {
            "is_interview_experience": False,
            "outcome": Outcome.UNKNOWN,
            "confidence": BASELINE_CONFIDENCE,
            "post_id": post.post_id,
            "source": post.source,
        }
    )


MODES: Final[Mapping[str, Callable[[Post], ExperienceRecord]]] = {
    "rules": extract_one,
    "null": empty_one,
}


def load_post_ids(path: Path) -> list[str]:
    """Read the `post_id`s out of a JSONL file, in order, for `--only`."""
    ids: list[str] = []
    for row in read_jsonl(path):
        post_id = row.get("post_id")
        if isinstance(post_id, str) and post_id:
            ids.append(post_id)
    return ids


def run(
    in_path: Path,
    out_path: Path,
    *,
    mode: str = "rules",
    only: Iterable[str] | None = None,
) -> tuple[int, int]:
    """Extract every post in `in_path` (or just `only`) and write the records.

    Returns `(written, skipped)`, where skipped counts rows that would not
    validate as a `Post` - a malformed row is the input's problem, and one of
    them must not end a run over thousands.

    Output is ordered as `only` is, so a predictions file lines up with the
    answer key line for line and a diff between two runs is readable.
    """
    extract = MODES[mode]
    wanted = list(only) if only is not None else None
    position = {post_id: index for index, post_id in enumerate(wanted or ())}

    records: list[tuple[int, dict[str, Any]]] = []
    skipped = 0
    for index, row in enumerate(read_jsonl(in_path)):
        if wanted is not None and row.get("post_id") not in position:
            continue
        try:
            post = Post.model_validate(row)
        except ValidationError as exc:
            skipped += 1
            # Field paths only, never the row: the same rule the extraction
            # step follows, for the same reason (CLAUDE.md rules 6 and 7).
            log.warning(
                "skipping row %d: %s",
                index,
                "; ".join(".".join(str(p) for p in e["loc"]) for e in exc.errors()),
            )
            continue
        order = position.get(post.post_id, index) if wanted is not None else index
        records.append((order, extract(post).model_dump(mode="json")))

    records.sort(key=lambda pair: pair[0])
    written = write_jsonl(out_path, [record for _, record in records])
    return written, skipped


def format_summary(written: int, skipped: int, mode: str, out_path: Path) -> str:
    """The CLI's closing lines: what was written, and nothing that was not measured."""
    lines = [f"mode:    {mode}", f"written: {written}  -> {out_path}"]
    if skipped:
        lines.append(f"skipped: {skipped} rows that are not valid posts")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Extract interview records with keywords and regexes only, as the "
            "baseline the LLM is measured against."
        ),
    )
    parser.add_argument("--in", dest="in_path", type=Path, required=True, help="anonymised posts JSONL")
    parser.add_argument("--out", dest="out_path", type=Path, required=True, help="JSONL output of records (overwritten)")
    parser.add_argument("--only", type=Path, default=None, help="JSONL whose post_ids select and order the posts to extract, e.g. the answer key")
    parser.add_argument("--mode", choices=sorted(MODES), default="rules", help="rules: keyword and regex extraction. null: the all-empty floor")
    parser.add_argument("-v", "--verbose", action="store_true", help="log skipped rows")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(message)s",
    )

    only = load_post_ids(args.only) if args.only is not None else None
    written, skipped = run(args.in_path, args.out_path, mode=args.mode, only=only)
    print(format_summary(written, skipped, args.mode, args.out_path))
    if only is not None and written != len(only):
        # A predictions file with holes in it would be scored as "predicted
        # nothing" for the missing posts, which looks like a bad extractor
        # rather than a bad input path. Say so loudly instead.
        print(f"WARNING: {len(only) - written} of {len(only)} requested posts were not found in {args.in_path}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
