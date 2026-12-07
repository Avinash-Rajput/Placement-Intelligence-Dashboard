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

from core.aliases import known_companies, known_skills, known_topics, patterns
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


# --------------------------------------------------------------------------
# Question tagging (pipeline/tag_questions.py)
#
# A second, much cheaper pass over the records extraction already produced.
# It exists because `Round.topics` belongs to the round: a record can say a
# round covered Arrays and Two Pointers without saying which question was the
# two-pointer array problem, and the company page wants to drill down
# Arrays (42) -> Two Pointers (11) -> the questions.
#
# Three things are different from the extraction prompt above, and all three
# follow from what this pass is given:
#
# **The model sees question strings, not posts.** By the time a question
# reaches here it is already a one-line summary an earlier call wrote, so
# there is no post to re-read and no context to appeal to. That is the whole
# reason the null rules below are stricter than the extraction prompt's: a
# question whose text does not say what it is about cannot be rescued by
# reading around it, so the honest answer is null rather than the label a
# question of that shape usually has.
#
# **Questions are batched.** Forty per call, which turns 3,700 questions into
# under a hundred requests - the difference between a run that fits in a free
# tier's daily quota and one that does not. The cost is that the answer has to
# carry the index it refers to, because a model that drops or reorders a line
# would otherwise shift every label after it onto the wrong question. The
# envelope that does that lives in `pipeline/tag_questions.py`; the schema is
# how this prompt gets away with saying nothing about it.
#
# **Both label lists are closed.** The point of the exercise is counting, so a
# label the frontend cannot group by is worth less than no label: the tagger
# drops anything outside these lists to null (`pipeline/tag_questions.py`).
# The lists are rendered from `config/topics.yaml` through `core/aliases.py`,
# the same file the counts are grouped by, so the two can never drift.
# --------------------------------------------------------------------------

#: How many questions go in one call. Forty is a compromise between the number
#: of requests (fewer is better: free tiers are rationed per minute and per
#: day) and the chance of the model losing its place in a long list, which is
#: what the per-answer index is there to catch. Forty one-line questions is
#: roughly 1.5k characters of input, far inside any context window.
TAG_BATCH_SIZE: int = 40

#: The tagging instructions, with both closed lists filled in from `config/`.
#: Built once at import for the same reasons `SYSTEM_PROMPT` is.
TAG_SYSTEM_PROMPT: str = f"""\
You label interview questions. Each question below is a one-line summary of \
something a student was asked in a job interview. For each one you return a \
topic and a pattern, chosen from the two lists at the bottom.

Students use these labels to decide what to revise, so a label you guessed is \
worse for them than a label left out.

WHAT THE TWO LABELS MEAN
1. topic is what the question is about. It may be any name on the Topics \
list - a data structure, a core CS subject, an aptitude subject, an HR \
subject - whichever one the question is about.
2. pattern is the technique the question is meant to be solved with, and it \
may only be a name from the Patterns list. "Find a pair with a given sum in \
a sorted array" is topic Arrays, pattern Two Pointers: the array is what the \
question is about, the two-pointer sweep is how it is meant to be solved.
3. The two are independent. A question can have a topic and no pattern. No \
question has a pattern and no topic.
4. A question that names more than one subject gets the first one it names. \
"Paging and ACID properties" is topic Memory Management; "OOPS and operating \
system questions" is topic OOP. Pick one, do not merge them, and do not \
answer null because there were two.
5. A language named only to say what to write the answer in is not the \
subject. "Java: print duplicate numbers in an array" is topic Arrays, not \
Java, because the question is about the array; "Python: difference between \
mutable and immutable objects" *is* topic Python, because the question is \
about the language itself.

WHEN THE ANSWER IS NULL
6. null means "the question's text does not make this clear". It is a \
correct, common answer, and it is the answer whenever you would have to \
guess. You are shown one line per question and nothing else: there is no post \
to read around it, so a question that does not say what it is about is null, \
however familiar its shape.
7. Vague text gives a topic and no pattern. "They asked an array question" is \
topic Arrays, pattern null. "A DP problem" is topic Dynamic Programming, \
pattern null - the post named the subject, it did not describe a problem you \
can see the technique in. "Two medium LeetCode questions", "the usual DSA \
round" and "some coding questions" give topic null and pattern null.
8. HR, behavioural, aptitude and core CS questions have pattern null, \
always. "What are your strengths and weaknesses?" is topic Strengths and \
Weaknesses, pattern null. "Explain normalisation" is topic Normalisation, \
pattern null. A pattern is a way of solving a coding problem, and these are \
not coding problems.
9. Never use a name that is not on the list below. If the right answer is \
not on a list, that label is null. Do not substitute the nearest name, and do \
not invent a label.
10. Do not label a question by the company that asked it, by the round it was \
in, or by what questions of its kind are usually about. Only by what this \
question's own text says.
11. confidence is how well the question's text supports what you returned: \
high for a fully described problem, low for a one-word mention.

ANSWERING
12. Return one answer per question, each carrying the index the question was \
given. Answer every index, including the ones where both labels are null. Do \
not merge, split, reorder or skip questions, and do not add an index that was \
not asked about.

Topics: {_as_list(known_topics())}

Patterns: {_as_list(patterns())}

Return only the JSON. No explanation, no markdown fence, no field that is not \
in the schema."""


def build_tag_prompt(questions: Iterable[str]) -> str:
    """Render a batch of question strings as the user message to label.

    Numbered from zero so the index in the prompt is the index in the batch
    and no arithmetic happens between the model's answer and the row written
    (see `pipeline/tag_questions.py`). Newlines inside a question are folded
    to spaces: a question is one line here by construction, and a stray one
    would make the numbering ambiguous to read.
    """
    lines = [
        f"{index}. {' '.join(question.split())}"
        for index, question in enumerate(questions)
    ]
    return "QUESTIONS:\n" + "\n".join(lines)


def build_tag_repair_prompt(questions: Iterable[str], error: str) -> str:
    """Render a second attempt at a batch, after the first answer was rejected.

    Worth one retry here for a reason that does not apply to extraction: a
    batch is forty questions, and the shape of its answer is rejected as a
    whole, so a model that writes `"confidence": "high"` once costs forty
    questions rather than one. Without this retry that failure would also be
    permanent - the same forty would be re-sent and rejected identically by
    every later run, since nothing about the request would have changed.

    The questions are sent again rather than the model being asked to patch
    its own answer, and `error` is an `LLMResponseError` message - field paths
    and error types, never values (see the module docstring, and
    `core/llm/base.py` on why those messages are built that way).
    """
    return (
        f"{build_tag_prompt(questions)}\n\n"
        "YOUR PREVIOUS ANSWER WAS REJECTED\n"
        f"{error}\n\n"
        "Answer again, matching the schema exactly: one entry per question, "
        "each with the index it refers to, and nothing but the field names "
        "the schema allows. Do not invent a label to fill a field that was "
        "rejected: if the question's text does not make it clear, the answer "
        "is null."
    )
