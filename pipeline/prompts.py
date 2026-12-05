"""Every word the extraction step says to a model, in one file.

`pipeline/extract.py` owns the control flow - call, validate, retry, give up -
and this module owns the text. They are split because the two change for
different reasons and at different rates: the retry logic is settled, while
the prompt is tuned against `evaluation/` for as long as the project runs,
and a prompt edit should be a diff in one file that a reviewer can read as
English rather than a change inside a function that also handles errors.

What is *not* here is the data shape. Both providers are handed
`ExtractionResult` as a JSON Schema by `core/llm/base.json_schema_for`, which
carries every field name and every per-field "when to return null" from
`core/schema.py`. Repeating that here would double the token cost of each
call and, worse, give the model two specifications to reconcile - and the
copy in the prompt is the one that would quietly fall behind. So the system
prompt below holds only what a schema cannot express: the standard of
evidence, how to word a question, and which spelling of a name to prefer.

Three decisions worth the explanation:

**The canonical name lists are in the prompt.** They come from
`core/aliases.py`, so the lists the model sees and the map that normalises
its answer afterwards are generated from the same `config/*.yaml`. The model
is asked to prefer a name from the list and to copy the post's own wording
when nothing fits - never to force the closest match, because "Infosys BPM"
answered as "Infosys" is a wrong fact, not a tidier one. Normalisation after
the call (`pipeline/extract.py`) is the safety net for the mentions it still
spells its own way; the list is what keeps that net from having to catch
everything.

**The publication date is not sent.** `ExtractionResult.year` would accept a
year read off the post's date, but then the model's answer would mix a year
the post stated with a year inferred from when it was published, and
`year_source` could no longer tell them apart. So the model only ever sees
the text, its `year` always means "the post says so", and the inference from
`published_at` happens in code where it can be labelled `post_date`.

**The retry prompt carries the validator's complaint verbatim.** That is safe
precisely because of how `core/llm/base.py` builds those messages: field
paths and error types, never the offending values. A message built the
obvious way would embed the model's output, and sending it back would be the
one place in this project where a post's text could be echoed to a provider
inside an error string (CLAUDE.md rule 6 applies the same way to resumes).
"""

from __future__ import annotations

from collections.abc import Iterable

from core.aliases import known_companies, known_skills, known_topics
from core.pii import EMAIL_TAG, NAME_TAG, PHONE_TAG, URL_TAG
from core.schema import Post

#: How many characters of a post's body are sent. Deliberately generous: the
#: longest post in `data/samples/` is about 7k characters and the cheapest
#: model either provider offers takes far more, so this is a guard against a
#: scraper accident (a whole category page landing in one record) rather than
#: a real budget. Truncation is announced in the prompt, because a model that
#: cannot see the end of a post should not report an outcome as if it could.
MAX_POST_CHARS: int = 24_000

TRUNCATION_NOTICE: str = "\n[The post is longer than this; the rest was not included.]"


def _as_list(names: Iterable[str]) -> str:
    """Format a vocabulary as one sorted comma-separated line.

    Sorted so the prompt is byte-identical between runs: an unordered `set`
    would reshuffle the list on every process start, which would defeat a
    provider's prompt caching and make two extraction runs impossible to
    compare in `evaluation/`.
    """
    return ", ".join(sorted(names))


#: The instructions, with the three vocabularies filled in from `config/`.
#:
#: Built once at import. The lists behind it are cached in `core.aliases` for
#: the life of the process anyway, and extraction calls this for thousands of
#: posts, so there is nothing to gain from rebuilding the string per post -
#: and a module-level constant is also what makes the prompt diffable.
SYSTEM_PROMPT: str = f"""\
You read a student's write-up of a job interview and return it as structured \
JSON. Your output is shown to other students preparing for the same company, \
so a detail you invented is worse for them than a detail left out.

EVIDENCE
1. Report only what the post states. Never guess, never infer, never fill a \
gap with what is usually true of such a company or such a role.
2. When the post does not say, the answer is null - or an empty list for a \
list of things. An unstated value is not a default: a post that never \
mentions experience level has experience_level null, not "fresher", and a \
post that never says how it ended has outcome "unknown".
3. Do not derive one field from another. Do not read difficulty off how hard \
the questions look, and do not average the rounds into overall_difficulty.
4. {NAME_TAG}, {EMAIL_TAG}, {PHONE_TAG} and {URL_TAG} are placeholders: \
personal details were removed from the post before you saw it. Treat them as \
information you do not have, never as a name or a company.
5. Set is_interview_experience false when the post is not a first-hand \
account of an interview or hiring process - a syllabus, a preparation guide, \
a company profile, a job advert. Then leave every other field null or empty \
and say so in confidence.
6. confidence is how well the post supports what you returned: high for a \
clear round-by-round account, low for a vague one, low when you could barely \
tell what happened.

NAMES
7. For company, topics and skills_mentioned, prefer the spelling from the \
lists below when the post means that company, topic or skill, whatever \
wording or abbreviation it uses.
8. When a mention is not on a list, copy the post's own wording. Never \
replace it with the nearest name on the list, and never add a name the post \
does not mention. A company the list does not cover is still a real company.
9. skills_mentioned holds technologies, languages and tools the post names, \
across the whole post. Round topics are the subjects a particular round \
covered, listed on that round.

Companies: {_as_list(known_companies())}

Topics: {_as_list(known_topics())}

Skills: {_as_list(known_skills())}

ROUNDS AND QUESTIONS
10. List the rounds in the order the post presents them, and name each one as \
the post labels it ("Online Assessment", "Round 2: DSA"). When a round has no \
label, use "Round 1", "Round 2" and so on in order.
11. A round's topics are the subject matter the post says that round covered, \
however the post words it - a list, a sentence, or an account of what was \
discussed. "an aptitude test on puzzles, reasoning, math and verbal skills" \
gives Puzzles, Logical Reasoning, Quantitative Aptitude and Verbal Ability; \
"asked about class and object concepts, polymorphism and inheritance" gives \
OOP. Putting the post's own words onto the list above is reporting, not \
guessing, and is what you should do.
12. What you must not do is classify a question into a subject the post never \
names: a question about the longest increasing subsequence does not make the \
round's topics Dynamic Programming unless the post says so. And never add a \
topic because a company usually asks it. A round the post says nothing about \
has an empty topics list.
13. Each entry in questions is one question, written as a short summary of \
what was asked - one line, no numbering, no answer, no commentary. \
"Reverse a linked list in groups of k" rather than three sentences of \
retelling. Keep a question's own technical terms.
14. A question the post reports rather than quotes is still a question: "they \
asked about my strengths and weaknesses" gives "What are your strengths and \
weaknesses?". Only a post that names no question at all - "the usual DSA \
questions" - leaves the list empty. Never write a question the post does not \
contain.

PAY
15. ctc_lpa is a number of lakhs per annum, and only when the post states \
annual pay. For a range, give the lower bound. Convert a plain annual rupee \
figure to lakhs (600000 -> 6.0).
16. A monthly stipend is not annual pay. Never multiply it out to a year: \
ctc_lpa stays null and the stipend goes in ctc_text as written.
17. ctc_text is whatever the post says about pay, in its own words, including \
a range or a caveat. Both pay fields are null when the post mentions none.

WHEN THE INTERVIEW HAPPENED
18. year is the year the post says the interview happened. You are not told \
when the post was published, and you must not estimate it: no year in the \
text means year is null.

Return only the JSON. No explanation, no markdown fence, no field that is not \
in the schema."""


def build_user_prompt(post: Post) -> str:
    """Render one post as the user message to extract from.

    Only the title and the body. The other fields of `Post` are provenance -
    `post_id`, `source` and `url` are copied onto the record by
    `pipeline/extract.py`, and the dates are handled there too (see the module
    docstring on why `published_at` is withheld) - so sending them would spend
    tokens on things the model must not use and, in the case of the url, hand
    it a company name it could repeat without the post ever stating one.
    """
    body = post.text
    if len(body) > MAX_POST_CHARS:
        body = body[:MAX_POST_CHARS] + TRUNCATION_NOTICE
    return f"TITLE: {post.title}\n\nPOST:\n{body}"


def build_repair_prompt(post: Post, error: str) -> str:
    """Render the second attempt, after the first answer failed validation.

    The post is sent again rather than the model being asked to patch its own
    answer: neither provider is asked to keep state between calls, and quoting
    its rejected output back at it would make that text the thing it edits,
    which is how a wrong value survives a repair. Re-reading the post with the
    complaint in hand is the attempt that can actually come out different.

    `error` is an `LLMResponseError` message - field paths and error types, no
    values (see the module docstring).
    """
    return (
        f"{build_user_prompt(post)}\n\n"
        "YOUR PREVIOUS ANSWER WAS REJECTED\n"
        f"{error}\n\n"
        "Read the post again and return JSON that matches the schema exactly. "
        "Use only the field names and the allowed enum values from the schema, "
        "and nothing else. Do not invent a value to fill a field that was "
        "rejected: if the post does not state it, the answer is null, or an "
        "empty list."
    )
