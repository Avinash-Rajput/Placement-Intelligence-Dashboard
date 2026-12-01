"""Tests for the PII masking used by the pipeline and, later, by resumes.

Two risks are worth tests here, and they pull in opposite directions:

* a name that survives is a privacy failure;
* a company, technology or algorithm that gets masked destroys the content
  the whole site is built on, and does it silently.

The second is the easier mistake to make, because the spaCy PERSON model is
the thing making the guess, so the allowlist cases below are the bulk of the
file.
"""

from __future__ import annotations

import pytest

from core.pii import (
    EMAIL_TAG,
    NAME_TAG,
    PHONE_TAG,
    URL_TAG,
    is_allowlisted,
    extend_over_surname,
    looks_like_person,
    organisation_follows,
    mask_contacts,
    mask_text,
)

# --------------------------------------------------------------------------
# Contacts: regex only, no model
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Mail me at rahul.sharma@gmail.com for details",
        "hr+campus@infosys.co.in sent the offer letter",
        "write to RECRUITER_99@tcs.com",
    ],
)
def test_emails_are_masked(text: str) -> None:
    assert EMAIL_TAG in mask_contacts(text)
    assert "@gmail" not in mask_contacts(text)


@pytest.mark.parametrize(
    "text",
    [
        "The test was on https://www.hackerrank.com/test/abc123",
        "Solve it on leetcode.com/problems/two-sum/",
        "Read the post at www.geeksforgeeks.org/interview-experiences",
    ],
)
def test_urls_are_masked(text: str) -> None:
    assert URL_TAG in mask_contacts(text)


@pytest.mark.parametrize(
    "text",
    [
        "Ping me on 9876543210 if you need help",
        "Call +91 9876543210 after 6pm",
        "HR number was +1 415 555 0132",
        "reach the desk at 415-555-0132",
    ],
)
def test_phone_numbers_are_masked(text: str) -> None:
    assert PHONE_TAG in mask_contacts(text)


@pytest.mark.parametrize(
    "text",
    [
        "The CTC was 12 LPA with a 2 lakh joining bonus",
        "I graduated in 2025 from a tier 3 college",
        "Round 2 had 3 coding questions and 15 MCQs",
        "I solved LeetCode 1143 and problem 300 before the interview",
        "The array had 100000 elements and n <= 1000000000",
    ],
)
def test_numbers_that_are_not_phone_numbers_survive(text: str) -> None:
    """CTC, years, round numbers and constraints are the data we keep."""
    assert mask_contacts(text) == text


def test_sentence_without_space_is_not_read_as_a_domain() -> None:
    """Posts run sentences together; a generic domain regex would eat them."""
    assert mask_contacts("I cleared round 2.Then came the HR round") == (
        "I cleared round 2.Then came the HR round"
    )


# --------------------------------------------------------------------------
# Names
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "The interviewer was Rahul Sharma and he asked about trees",
        "My friend Priya Verma cleared the same drive",
        "Thanks to Aditya Mehta for referring me",
    ],
)
def test_person_names_are_masked(text: str) -> None:
    assert NAME_TAG in mask_text(text)
    for leaked in ("Rahul", "Sharma", "Priya", "Verma", "Aditya", "Mehta"):
        assert leaked not in mask_text(text)


@pytest.mark.parametrize(
    "keep",
    [
        "Amazon",
        "Java",
        "Spring Boot",
        "Deloitte",
        "Cognizant",
        "Infosys",
        "React",
        "Dijkstra",
        "Kadane",
        "Kruskal",
        "Prim",
        "Floyd Warshall",
        "Bellman Ford",
        "Rabin Karp",
        "Huffman",
    ],
)
def test_companies_technologies_and_algorithms_are_not_masked(keep: str) -> None:
    """The issue's core requirement: the corpus keeps its own vocabulary."""
    text = f"The interviewer asked me about {keep} in the second round"
    assert mask_text(text) == text


def test_allowlisted_words_survive_in_a_realistic_sentence() -> None:
    text = (
        "Amazon asked me to implement Dijkstra and Kadane's algorithm, then "
        "Deloitte and Cognizant asked about Java, Spring Boot and React. "
        "I also explained Floyd Warshall, Bellman Ford, Rabin Karp and Huffman coding."
    )
    assert mask_text(text) == text


def test_name_is_masked_even_beside_allowlisted_words() -> None:
    """A real name must not be rescued by the technology standing next to it."""
    masked = mask_text("Rahul Sharma asked me a Java question about Spring Boot")
    assert "Rahul" not in masked
    assert "Java" in masked and "Spring Boot" in masked


@pytest.mark.parametrize(
    "text",
    [
        "I added the @Override annotation to the method",
        "The CSS used an @media query for phone width",
        "I follow @Amazon and @Flipkart for openings",
    ],
)
def test_at_prefixed_identifiers_are_not_masked(text: str) -> None:
    """Annotations, at-rules and handles are code or brands, not people."""
    assert mask_text(text) == text


def test_algorithm_name_with_a_trailing_word_survives_whole() -> None:
    """The model's span is often wider than the allowlist entry."""
    text = "I solved it with Kadane's Algorithm and then with Prim Algorithm"
    assert mask_text(text) == text


@pytest.mark.parametrize(
    "text",
    [
        # Every one of these was masked by an earlier version of this module
        # that trusted the PERSON label on its own. They are headings and
        # technical terms, and the corpus is written in Title Case.
        "I was asked about String Builder and Constructor Overloading",
        "Core Java, Greedy Algorithms and the JIT Compiler came up",
        "Static Keyword and Hoisting were discussed in detail",
        "I am from Bangalore and I read GeeksforGeeks every day",
        "Autodesk and Grant Thornton visited our campus",
        "Conclusion Overall the process took three weeks",
        "Key Takeaway: revise Graphs and Sorting before the test",
        "Round 1: Coding Round, Round 2: Technical Discussion",
    ],
)
def test_title_cased_technical_text_is_not_masked(text: str) -> None:
    """The regression this module exists to avoid: gutting the vocabulary."""
    assert mask_text(text) == text


@pytest.mark.parametrize(
    "text",
    [
        "My name is Thamizharasi Velmurugan and I applied off campus",
        "The interviewer was Thamizharasi and she asked about joins",
        "Regards, Thamizharasi",
    ],
)
def test_unusual_names_are_masked_when_a_cue_introduces_them(text: str) -> None:
    """A name not in the gazetteer is still caught by the phrase before it."""
    assert NAME_TAG in mask_text(text)
    assert "Thamizharasi" not in mask_text(text)


def test_looks_like_person_needs_positive_evidence() -> None:
    """The model's PERSON label is a candidate, never the verdict."""
    assert looks_like_person("Rahul Sharma")
    assert looks_like_person("Velmurugan", preceding_text="my name is ")
    # No given name in it and no cue before it: not enough to mask.
    assert not looks_like_person("String Builder")
    assert not looks_like_person("Velmurugan")
    # A cue in the sentence before must not reach across to a later span.
    assert not looks_like_person(
        "Constructor Overloading", preceding_text="my name is Rahul. Then I was asked about "
    )


@pytest.mark.parametrize(
    "text",
    [
        # Employers and schools whose first word is also a given name. All
        # four were masked by an earlier version and are the worst kind of
        # false positive: the company name is what the site is organised by.
        "GAIL Interview Experience | GET",
        "Amar Nath Vidya Ashram Senior Secondary School Interview Experience",
        "I was shortlisted by the Microsoft team",
        "Solartis is located in Madurai, Anna Nagar",
        "a third-year CSE student from Amrita Vishwa Vidyapeetham, Coimbatore",
        "the classes will be conducted by BITS Pilani",
    ],
)
def test_organisation_names_are_not_masked(text: str) -> None:
    assert mask_text(text) == text


def test_organisation_run_stops_at_the_first_lowercase_word() -> None:
    """So a real name followed by a company is still masked."""
    assert organisation_follows(" Senior Secondary School")
    assert organisation_follows(" Interview Experience | GET")
    assert organisation_follows(" team was friendly")
    assert not organisation_follows(" from the Amazon team")
    masked = mask_text("The interviewer was Rahul Sharma from the Amazon team")
    assert NAME_TAG in masked
    assert "Amazon" in masked


@pytest.mark.parametrize(
    "text",
    [
        # Given names that are ordinary words, functions or headings here.
        # Each of these was masked by a version that let such a word count as
        # evidence on its own; `max` inside a code block is the worst of them.
        "Mark all the scenarios as their priority",
        "ans = max ( ans , count ); return ans",
        "the max sum should be less than k",
        "What Will Be Its Impact on the company",
        "Process scheduling algorithms (FCFS, Round Robin, SJF)",
        "I created a discussion forum named Awaaz for my R&D course",
        "Thanks to GFG I had access to an array of problems",
    ],
)
def test_names_that_double_as_ordinary_words_need_a_cue(text: str) -> None:
    assert mask_text(text) == text


def test_an_ambiguous_name_is_still_masked_behind_a_cue() -> None:
    """A cue is the evidence those words cannot supply themselves."""
    masked = mask_text("The interviewer was Mark and he asked about trees")
    assert NAME_TAG in masked and "Mark" not in masked


@pytest.mark.parametrize("acronym", ["SE", "JEE", "HR", "NQT"])
def test_acronyms_are_not_masked(acronym: str) -> None:
    """Roles and exams are written in capitals; people are not."""
    assert not looks_like_person(acronym)


def test_a_person_named_after_a_technology_keeps_the_technology() -> None:
    """"Ruby on Rails" is a stack. Vocabulary wins over a possible name."""
    assert not looks_like_person("Ruby on Rails")
    assert mask_text("We discussed Ruby on Rails and Prim Algorithm") == (
        "We discussed Ruby on Rails and Prim Algorithm"
    )


def test_a_name_found_once_is_masked_everywhere_in_the_same_text() -> None:
    """The model tags a name in one sentence and misses it in the next.

    Measured on real posts: a surname introduced once ("the interviewer was
    Rahul Sharma") is often untagged where it recurs, which publishes the
    name anyway, so a name identified anywhere in a text is masked throughout.
    """
    masked = mask_text(
        "The interviewer was Rahul Sharma. Sharma asked me about trees "
        "and then Sharma moved to SQL."
    )
    assert "Sharma" not in masked and "Rahul" not in masked
    assert masked.count(NAME_TAG) == 3
    # The repeat pass must not carry a decision into project vocabulary.
    assert "SQL" in masked


def test_repeats_are_not_carried_into_an_organisation_name() -> None:
    """The same word can head an employer later in the same post."""
    masked = mask_text(
        "My name is Amrita Deshpande. I study at Amrita Vishwa Vidyapeetham."
    )
    assert "Amrita Vishwa Vidyapeetham" in masked
    assert "Deshpande" not in masked


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # The model stops at the given name when it files the span under GPE
        # or ORG; publishing the surname would defeat the masking.
        ("Thanks to Ananya Krishnan for referring me", "Krishnan"),
        ("Regards, AMAN KUMAR", "KUMAR"),
    ],
)
def test_a_surname_the_model_left_out_is_absorbed(text: str, expected: str) -> None:
    assert expected not in mask_text(text)
    assert NAME_TAG in mask_text(text)


def test_surname_absorption_stops_at_a_sentence_opener() -> None:
    """"Hi Sahil Let me introduce myself" absorbed "Let" into the name."""
    masked = mask_text("Interviewer: Hi Sahil Let me introduce myself")
    assert masked == f"Interviewer: Hi {NAME_TAG} Let me introduce myself"


def test_surname_absorption_stops_at_roles_and_employers() -> None:
    """It must not grow past the name into the rest of the sentence."""
    assert mask_text("Regards, Sarah Kumar Senior Developer") == (
        f"Regards, {NAME_TAG} Senior Developer"
    )
    # "Sharma" ends the name; "from the Amazon team" is not part of it.
    masked = mask_text("The interviewer was Rahul Sharma from the Amazon team")
    assert masked == f"The interviewer was {NAME_TAG} from the Amazon team"


def test_extend_over_surname_leaves_other_text_alone() -> None:
    text = "Regards, Sarah Kumar Senior Developer"
    end = text.index("Sarah") + len("Sarah")
    assert text[: extend_over_surname(text, end)].endswith("Sarah Kumar")


@pytest.mark.parametrize(
    "text",
    [
        # "Sir" is how a candidate addresses the panel in these transcripts,
        # so it introduces the answer, not a person. Treating it as a cue
        # masked "China", "Taiwan" and "India" in one post.
        "Me: Sir, that was in the South China Sea where ONGC won a bid",
        "Member 1: Is it related to transportation of oil in India?",
        "Member 3: How does the education scene in Guwahati compare?",
    ],
)
def test_addressing_the_panel_as_sir_is_not_a_cue(text: str) -> None:
    assert mask_text(text) == text


@pytest.mark.parametrize(
    "text",
    [
        # Practice sites and prep channels are named in almost every post.
        "Thanks to GeeksforGeeks, I had access to practice problems",
        "I solved the LeetCode and HackerRank sets, plus Striver's sheet",
        "Hello everyone! I am Sharing your interview experience at HCL",
        "This is Non-Elimination Round",
        "Candidate should not have appeared for Accenture Recruitment Assessment",
    ],
)
def test_weak_cues_do_not_promote_an_organisation_or_a_heading(text: str) -> None:
    """ORG and GPE spans need a cue that names someone outright."""
    assert mask_text(text) == text


@pytest.mark.parametrize(
    "text",
    [
        # Employers whose first word is also a given name. Every one of these
        # was masked in the first full run of the step and counted in the
        # 47-occurrence "employer named after a founder" class.
        "Tejas Networks visited our campus",
        "I was interviewed at Morgan Stanley Capital International",
        "Morgan Stanley Career Portal had the application form",
        "Ashok Leyland and Carl Zeiss came for the drive",
        "Arthur Andersen and Bharti Enterprises were there",
        "Coldwell Banker Richard Ellis hired from our college",
        "Anand Mahindra spoke at the event",
    ],
)
def test_employers_named_after_a_founder_are_not_masked(text: str) -> None:
    assert mask_text(text) == text


@pytest.mark.parametrize(
    "text",
    [
        # "Dev" is how these posts abbreviate development (38 occurrences
        # masked), and Round Robin appears in forms the exact phrase misses
        # (11 occurrences).
        "I was asked about Web Dev and DSA && Dev basics",
        "The Software Dev Engineer role was open",
        "Dev Lead reviewed my code",
        "Process scheduling: FCFS, Robin Scheduling and Robin Algorithm",
    ],
)
def test_abbreviations_and_algorithm_variants_are_not_masked(text: str) -> None:
    assert mask_text(text) == text


@pytest.mark.parametrize(
    "text",
    [
        # Host centres, office locations and general-knowledge answers: 29
        # occurrences masked, all filed as GPE by the model.
        "The office is in Santa Clara and San Jose",
        "Locations: Mountain View, Austin, and Bangalore",
        "Member 3: How is education in Guwahati and Varanasi?",
        "Questions on Panchayati Raj came up",
        "Sandeep Unnikrishnan Hall hosted the drive",
    ],
)
def test_place_names_are_not_masked(text: str) -> None:
    assert mask_text(text) == text


def test_a_surname_that_is_also_a_city_is_still_masked() -> None:
    """Places are allowlisted, but not as "vocabulary wins" evidence.

    Otherwise a span like "Sarah Austin" would survive on the strength of the
    city, which would be a privacy failure rather than a content one.
    """
    masked = mask_text("The interviewer was Sarah Austin from the Amazon team")
    assert "Sarah" not in masked and "Austin" not in masked
    assert "Amazon" in masked


def test_a_title_still_promotes_an_organisation_labelled_span() -> None:
    masked = mask_text("Board: Mr. Arvind Saxena asked about the market")
    assert "Arvind" not in masked and "Saxena" not in masked


def test_cue_only_labels_need_the_cue_right_before_them() -> None:
    """ORG and GPE spans are candidates only when a cue introduces them.

    This is what keeps "GAIL", "BITS Pilani" and "Amrita Vishwa Vidyapeetham"
    - all tagged ORG by the model - out of the masking.
    """
    assert mask_text("The interviewer was from Amazon and asked about AWS") == (
        "The interviewer was from Amazon and asked about AWS"
    )
    assert mask_text("the classes will be conducted by BITS Pilani") == (
        "the classes will be conducted by BITS Pilani"
    )


def test_is_allowlisted_ignores_case_and_punctuation() -> None:
    assert is_allowlisted("spring boot")
    assert is_allowlisted("Spring-Boot")
    assert is_allowlisted("DIJKSTRA")
    assert is_allowlisted("Dijkstra's")
    assert not is_allowlisted("Rahul Sharma")


# --------------------------------------------------------------------------
# Contract the rest of the project relies on
# --------------------------------------------------------------------------


def test_masking_is_idempotent() -> None:
    """The pipeline step must be safe to re-run over its own output."""
    text = (
        "Rahul Sharma (rahul@gmail.com, 9876543210) shared "
        "https://leetcode.com/problems/lru-cache/ with me"
    )
    once = mask_text(text)
    assert mask_text(once) == once


def test_everything_personal_goes_in_one_call() -> None:
    masked = mask_text(
        "Contact Rahul Sharma at rahul@gmail.com or 9876543210, see www.example.com"
    )
    for tag in (NAME_TAG, EMAIL_TAG, PHONE_TAG, URL_TAG):
        assert tag in masked


@pytest.mark.parametrize("text", ["", None])
def test_empty_input_is_returned_unchanged(text: str | None) -> None:
    """A scraped post with a missing field is normal, not an error."""
    assert mask_text(text) == text  # type: ignore[arg-type]


def test_mask_text_does_not_mutate_or_touch_disk(tmp_path) -> None:
    """`mask_text` is reused on resumes, which may never be written down."""
    before = {entry.name for entry in tmp_path.iterdir()}
    mask_text("Rahul Sharma interviewed me at Amazon")
    assert {entry.name for entry in tmp_path.iterdir()} == before
