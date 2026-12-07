# Labelling guide: the 50-post answer key

Every accuracy number this project reports about extraction is measured against
one file: `evaluation/labelled/real_gold_50.jsonl`, 50 posts labelled by hand.
If that file is sloppy, the evaluation is not a measurement, it is a mood. This
guide is the protocol for writing it, and it exists before any labelling starts
so the rules are not invented one post at a time to fit what we find.

Read this whole file once before labelling your first post.

---

## 0. The three rules everything else follows from

1. **Label what the post says, not what is true.** You may know Amazon runs an
   OA before the phone screen. If this post does not mention it, it is not in
   the label. Same for topics, difficulty and pay.
2. **Unstated is `null`, never a default.** A post that never gives an
   experience level has `experience_level: null`, not `"fresher"`. Empty list
   for lists. The one exception is `outcome`, where "the post does not say" has
   its own name, `"unknown"`.
3. **Never derive one field from another.** Do not read a round's `difficulty`
   off how hard its questions look. Do not average round difficulties into
   `overall_difficulty`. Do not turn a question into a topic (section 5.2).

These are the same three rules the extraction prompt gives the model
(`pipeline/prompts.py`, rules 1-3). That is deliberate: a key labelled by a
different standard than the extractor is asked to meet measures the gap between
two instructions, not the model's accuracy.

### Do not look at the model's output

Not `data/extracted/records.jsonl`, not `data/samples/extracted_sample.jsonl`,
not a notebook where you printed some. A label written next to the model's
answer drifts towards it - that is what the word *anchoring* describes, and
knowing about the effect does not protect you from it. Finish all 50, commit
them, and look afterwards.

If you have already seen the extraction for a post, say so in that post's
`notes` field. One honest note beats a key that is quietly contaminated.

---

## 1. What the labeller sees, and what the model sees

Label from the **title and body only**, exactly what the model is sent
(`build_user_prompt` in `pipeline/prompts.py`).

Consequences that matter while labelling:

- **The publication date is withheld from the model.** So `year` means *the year
  the post states*, in the title or the text. A post published in 2024 that
  never says when the interview happened has `year: null`, even though
  `published_at` is sitting right there in your worksheet line. Inferring a year
  from the post date is a separate step done in code and tagged
  `year_source: "post_date"`; doing it here would make the key punish the model
  for not knowing something it was never told.
- **`[NAME]`, `[EMAIL]`, `[PHONE]` and `[URL]` are placeholders.** The
  anonymiser replaced personal details with them. Treat a placeholder as
  information you do not have. A post whose title is
  `"[URL] / Josh Technology Group - ..."` does not state a company in that first
  position.
- **Nothing is truncated in this sample.** The model only sees the first 24,000
  characters of a body; the longest post in these 50 is 13,501, so you and the
  model are reading the same text throughout.
- Ignore `url` and `company_stratum` when deciding `company`. The URL often
  names the company and the model never sees it; `company_stratum` is a sampling
  artefact (section 7), not evidence.

---

## 2. Setup

```bash
# the 50 posts to label, with their bodies, into a gitignored folder
python -m evaluation.sample_for_labelling \
    --in data/clean/posts_anon.jsonl \
    --out evaluation/labelled/label_template.jsonl \
    --texts data/clean/label_worksheet.jsonl

# start the answer key from the committed template
cp evaluation/labelled/label_template.jsonl evaluation/labelled/real_gold_50.jsonl
```

- `label_template.jsonl` (committed) - 50 lines, provenance plus an empty label.
- `data/clean/label_worksheet.jsonl` (**gitignored, never commit**) - the same 50
  posts *with* the post text, in the same order, for reading while you label.
  Post bodies stay out of the repository: the site itself only ever shows a
  200-character snippet and a link (CLAUDE.md rule 7), and the answer key is no
  reason to keep a second copy of scraped text.
- Edit `real_gold_50.jsonl`, one line per post. Keep the order; the posts are
  grouped by company so that your reading of "Round 2" stays consistent within a
  company.

A line looks like this (`label` is the part you fill in):

```json
{"post_id": "27eab38304476b45",
 "url": "https://www.geeksforgeeks.org/interview-experiences/...",
 "title": "Odoo Interview Experience for Software Engineer",
 "published_at": "2024-05-10",
 "company_stratum": "other",
 "notes": null,
 "label": {"is_interview_experience": null, "company": null, "role": null,
           "year": null, "experience_level": null, "rounds": [],
           "overall_difficulty": null, "outcome": null,
           "skills_mentioned": [], "ctc_lpa": null, "ctc_text": null,
           "location": null, "confidence": null}}
```

Do not add, remove or rename keys. `label` must match `ExtractionResult` in
`core/schema.py` exactly - `--check` (section 8) rejects anything else, which is
how a typo'd enum gets caught now instead of reading as a permanent
disagreement in every future score.

---

## 3. How to label one post

1. **Read the whole post first.** No typing. Many posts give the outcome or the
   CTC in the last line, and a label built as you scroll ends up describing the
   first half.
2. **Decide `is_interview_experience`** (section 4.1). If it is `false`, leave
   every other field empty or null, set `confidence`, and move on.
3. **Walk the rounds in the order the post presents them** (section 5).
4. **Fill the post-level fields** - company, role, year, experience level,
   overall difficulty, outcome, skills, pay, location.
5. **Set `confidence`** (section 4.12).
6. **Write a `notes` line whenever you hesitated.** Which reading you chose and
   why. These notes are the record of how the key was built, and when the
   extractor later "fails" one of these posts, the note is what tells you
   whether the model was wrong or the key was.
7. Do not go back and quietly re-interpret earlier posts to match a rule you
   have just invented. Write the rule down in this guide as a pull request,
   then apply it to all 50 in one pass (section 10).

---

## 4. Field by field

### 4.1 `is_interview_experience` (bool, required)

`true` only for a **first-hand account of an interview or hiring process** -
someone describing what happened to them (or, occasionally, a round they sat).
The marker is first-person reporting of events: *I applied, they asked, I was
told*.

`false` for everything else. The three patterns you will meet in this sample:

| Pattern | What it reads like | Clue |
|---|---|---|
| Resource index | "Here you can find all the technical resources ... Popular Articles ..." then a list of problems | No events, no interviewer, just links and problem names |
| Company recruitment overview | "Zoho's recruitment process generally consists of 4-6 rounds ... Eligibility criteria ..." | Third person, *generally*, *usually*, written about the company rather than about a day |
| Personal story that is not an interview | A college-admission or course-choice narrative | First person, but nothing is being hired for |

Also `false`: syllabi, preparation guides, topic lists, job adverts, company
profiles.

Judgement calls:

- **A process description with no "I"** is `false` even when it is detailed and
  round-by-round. A post that only tells you what the rounds *generally* are is
  the thing the site must not present as somebody's experience.
- **One round only** ("Nagarro | React Frontend Technical Round 2") is still
  `true`: it is first-hand, it is just short. Label the one round.
- **An OA-only account**, no interview, is `true` - the field says *interview or
  hiring process*, and an online assessment is part of hiring.
- **Advice wrapped around an experience** ("...and here's how you should
  prepare") is `true` if a real account is in there. Label the account, ignore
  the advice.
- When it is a genuine coin flip, pick the reading the post's *majority* is, set
  `confidence` low, and say so in `notes`.

When `false`, the other fields stay empty - *including* `company`, even if the
title names one. The whole record is "this is not an experience", and a company
attached to a non-experience is a row that could leak onto a company page.
`outcome` stays `"unknown"`, lists stay `[]`, `confidence` is still required.

### 4.2 `company` (string or null)

The company that interviewed, **as the post means it**. Prefer the canonical
spelling from `config/companies.yaml` when the post clearly means that company,
whatever wording it uses ("Tata Consultancy Services", "TCS Ninja" -> `TCS`),
because the model is given that same list and asked to do the same.

- Not on the list? Copy the post's own wording ("Odoo", "Calsoft"). Never
  substitute the nearest name on the list - "Infosys BPM" answered as "Infosys"
  is a wrong fact, not a tidier one.
- A **subsidiary or unit** the post names ("Oracle Financial Services",
  "Deloitte USI", "Samsung R&D") - keep the post's wording if it is specific; the
  alias config decides later whether that folds into a parent.
- A **campus-drive post covering several companies**: label the company the
  described rounds belong to. If the rounds genuinely span several employers,
  `company: null` and a `notes` line - the schema holds one company, and
  choosing one of three would be invention.
- Title names a company, body never does: that still counts as stated, the model
  is sent the title too.
- **A college or institute is not the company.** "ICFAI Hyderabad Interview
  Experience" names the venue; the employer is whoever the body says it is, or
  `null`.

### 4.3 `role` (string or null)

The role interviewed for, as written: `"SDE Intern"`, `"System Engineer"`,
`"Analyst Trainee"`. Keep the post's own words, including a programme name
("GenC Elevate", "Ninja"). Strip surrounding noise ("Interview Experience for
**SDE-1**"). Several roles for one process: take the one actually interviewed
for. No role stated: `null` - not "Software Engineer" because it obviously was.

### 4.4 `year` (int or null)

Four digits, the year **the post says** the interview happened. From the title
(`"Accenture Interview Experience (On-Campus) 2023"`) or the body (`"Interview
Date: September 14, 2026"`, `"placement season of 2022"`).

- Never from `published_at`. See section 1.
- Two digits in the post ("drive of '23") -> write `2023`; that is reading, not
  guessing.
- A year that is clearly **not** the interview's ("2027 batch", "graduated in
  2021") is not the answer. A batch year is the batch, and only the batch - if
  that is all the post gives, `year: null`.
- Two different years for one process (OA in December, interview in January):
  take the year of the interview rounds, and note it.

### 4.5 `experience_level` (enum or null)

One of `intern`, `fresher`, `1-3`, `3-7`, `7+`.

- `intern` - the role is an internship (summer intern, SDE Intern), whatever the
  candidate's year of study.
- `fresher` - stated fresher, final-year campus hire, GET/trainee programme, "0
  YOE".
- The bands - from stated experience: "2 years exp" -> `1-3`, "5 YOE" -> `3-7`,
  "8 years" -> `7+`. On a boundary, the band the number falls in; `3` is `1-3`,
  `7` is `3-7`.
- Nothing said: `null`. Not `fresher`. An on-campus post *usually* means fresher,
  and "usually" is exactly what rule 1 forbids. If the post says "on-campus
  placement", that is a stated campus hire and `fresher` is fair; if it says
  nothing at all, `null`.

### 4.6 `rounds` (list) - see section 5.

### 4.7 `overall_difficulty` (enum or null)

`easy` / `medium` / `hard`, **only when the post characterises the process as a
whole**: "overall it was moderate", "the process was tough". Never an average of
the rounds, never your own impression of the questions. Usually `null`.

Map the post's wording: "moderate", "medium", "doable" -> `medium`; "easy",
"straightforward", "basic" -> `easy`; "tough", "difficult", "brutal" -> `hard`.
A phrase that spans two ("easy to moderate") takes the **harder** of the two, so
a student is not under-warned; note it.

### 4.8 `outcome` (enum, required: `selected` / `rejected` / `unknown`)

- `selected` - an offer, "I got selected", "verdict: selected", a joining date.
- `rejected` - not selected, or eliminated at any round ("I didn't clear round
  2", "no call after the HR round" where the post treats that as the end).
- `unknown` - the post does not say, or says it is still waiting. This is the
  common case and it is a real answer, not a gap.

"Cleared all rounds, result awaited" is `unknown`. Being told "we'll get back to
you" is `unknown`. An offer letter mentioned anywhere is `selected`.

### 4.9 `skills_mentioned` (list of strings)

Technologies, languages, tools and frameworks the post names, **anywhere in
it** - including in the candidate's own project or resume talk, not only in
questions. `"Java"`, `"SQL"`, `"React"`, `"Spring Boot"`, `"Docker"`.

- Prefer the canonical spelling from `config/skills.yaml` ("reactjs" ->
  `React`); copy the post's wording when it is not on the list.
- **Skills are not topics.** `Java` is a skill; `OOP`, `DBMS` and `Dynamic
  Programming` are topics and belong on a round. A few names are genuinely both
  (SQL as a language, DBMS as a subject) - put the technology on
  `skills_mentioned` and the subject matter on the round.
- Do not add a skill because the role implies it. "Frontend Development Role"
  with no technology named adds nothing.
- Order as the post introduces them; duplicates are dropped by the schema
  anyway.

### 4.10 `ctc_lpa` (number or null) and `ctc_text` (string or null)

- `ctc_text` - **whatever the post says about pay, verbatim**: `"6-8 LPA"`,
  `"4.5 LPA + 25,000 joining bonus"`, `"stipend 25,000/month"`,
  `"CTC not disclosed"`. Null only when the post mentions no pay at all.
- `ctc_lpa` - a number in lakhs per annum, and only when the post states
  **annual** pay. Range -> the lower bound (`"6-8 LPA"` -> `6`). Plain annual
  rupees -> lakhs (`600000` -> `6.0`).
- **A monthly stipend is never `ctc_lpa`.** Do not multiply it out. An internship
  paying 25,000/month has `ctc_lpa: null` and the stipend in `ctc_text`. This is
  the single most common labelling mistake available here, and the extractor is
  explicitly told the same rule (prompt rule 16), so getting it wrong in the key
  turns a model success into a recorded failure.
- Base vs total: if the post distinguishes them, take the CTC/total it calls the
  CTC for `ctc_lpa`, and let `ctc_text` carry the breakdown.
- Outside 0.5-200 LPA the schema nulls `ctc_lpa` anyway; write `null` and keep
  the oddity in `ctc_text`.

### 4.11 `location` (string or null)

Where the job or the interview was based, as written: `"Hyderabad"`,
`"Bengaluru"`, `"Noida"`. Not the college's city unless that is where the job or
the interview was. Not `"remote"` as a location - that is a mode; if the post
only says the interview was virtual, `location` is `null` unless a job location
is stated too. Several offices: the post's primary one, else `null`.

### 4.12 `confidence` (number 0.0-1.0, required)

In the model's output this means "how well the post supports what I returned".
In the key it means the same thing, read by you: **how well the post supports
the label you just wrote** - not how sure you are of yourself in general.

A workable scale:

| Value | When |
|---|---|
| `0.9-1.0` | Clear round-by-round account; nearly every field is stated outright |
| `0.7-0.8` | Solid account, one or two fields needed a judgement call |
| `0.4-0.6` | Vague or rambling post; rounds had to be inferred from prose |
| `0.1-0.3` | You could barely tell what happened, or `is_interview_experience` itself was a coin flip |

Expect the scorer to treat `confidence` differently from the other fields: it is
a self-report, not a fact about the post, so comparing the model's number to
yours measures calibration at best. It is required, so fill it honestly; say so
in `notes` when a post sits between two bands.

---

## 5. Rounds, topics, questions, difficulty

This is where most of the value of the key is, and where two labellers disagree
most, so the rules are stricter here.

### 5.1 What counts as a round

A round is **a distinct stage of the hiring process that the post presents as
one**. The post's own structure decides: a heading, a numbered list item, "then
I had a...", a line in an overview.

Count as a round:

- An online assessment / aptitude test, including an OA that was the only stage.
- Each technical interview the post separates, even back-to-back on one day.
- An HR or managerial round.
- A group discussion, machine-coding round or take-home assignment (`type:
  other`).
- A **resume shortlisting or eligibility screen the post describes as a stage**
  ("Initial Screening", "profile shortlisting"). If it is mentioned only as "I
  applied and got a mail", that is not a round.

Do not count as a round:

- "There were 3 rounds" with nothing about any of them -> no rounds, empty list.
  A count is not a description, and inventing three empty rounds to match the
  number would fabricate structure.
- A rescheduled or repeated sitting of the same stage, unless the post treats it
  as a separate round (then follow the post).
- Pre-placement talks, document verification, medical tests - not interview
  rounds.

**Splitting and merging.** Follow the post's own division even when it is odd.
If the post says "Round 2 (technical + managerial)" as one unit, that is **one**
round with both subjects in `topics`. If it describes "Technical Round 1" and
"Technical Round 2" separately, that is two, even if both covered DSA. You are
recording the post's account, not tidying it.

`name`: as the post labels it - `"Online Assessment"`, `"Round 2: DSA"`,
`"Technical Round"`, `"HR Interview"`. Never null. No label at all? `"Round 1"`,
`"Round 2"`, in order.

Copy the label, do not improve it. If the post's heading is "Round 3 - The
Final Boss", that whole string is the name; if the heading is decorated but the
post calls the round something plainer in the text ("in the third round..."),
either is defensible - pick the heading and stop deliberating. The name is the
field the scorer compares most leniently; the type, topics and questions are
where the accuracy lives.

`type`: one of `aptitude`, `coding`, `technical`, `hr`, `other`.

| Type | Use for |
|---|---|
| `aptitude` | Quantitative, logical reasoning, verbal, psychometric; the classic test-centre round |
| `coding` | Writing code with a machine and a judge: online coding assessment, DSA round on a platform |
| `technical` | A person asking technical questions - DSA on a call or board, CS fundamentals, system design, project deep-dive |
| `hr` | Fit, motivation, salary, relocation, behavioural |
| `other` | Group discussion, machine coding, take-home, essay, aptitude+coding mixes that fit nothing above |

Mixed rounds, which are common: pick by **what the post spends the round on**.
An "OA" with an aptitude section and two coding questions is `coding` if the
post's account is mostly the coding problems, `aptitude` if it is mostly the
aptitude sections, `other` if it genuinely sits between. A technical round that
ends with "why this company" is still `technical`. A managerial round is `hr`
unless it is mostly technical questions. Note the call when you make it.

### 5.2 What counts as a topic

A topic is **subject matter the post says that round covered** - however the
post words it: a list ("Focus: OOPs, DBMS, SQL"), a sentence ("we discussed my
project and some DBMS"), or an account of what was talked about.

- Prefer the canonical name from `config/topics.yaml`: "OOPS concepts" -> `OOP`,
  "DP" -> `Dynamic Programming`, "dbms" -> `DBMS`.
- Not on the list -> the post's own wording.
- Unpacking the post's own sentence **is** reporting: "an aptitude test on
  puzzles, reasoning, math and verbal skills" gives `Puzzles`,
  `Logical Reasoning`, `Quantitative Aptitude`, `Verbal Ability`. "Asked about
  class and object concepts, polymorphism and inheritance" gives `OOP`.

**The hard rule: do not classify questions into topics.** A round whose only
content is "find the longest increasing subsequence" has `topics: []` unless the
post names the subject. You know it is DP; the post did not say DP; `topics`
stays empty and the question goes in `questions`. This is the single most
important convention in the key, because it is the line between what the site
can show as reported and what it would be making up. Likewise never add a topic
because a company usually asks it.

Granularity: one label per subject, as coarse as the post is. "Arrays and
strings" is two topics (`Arrays`, `Strings`). "Core CS" stays one vague topic if
that is all the post says - do not expand it into OS, DBMS and CN.

Topics live on the round that covered them. A subject mentioned with no round
attached ("they also asked some HR questions" in a post with no HR round) - put
it on the round the post attaches it to, or leave it out and note it.

### 5.3 What counts as a question

One entry per question actually asked, **one line each, as a short summary of
what was asked**: no numbering, no answer, no commentary, no retelling.

- `"Reverse a linked list in groups of k"` - good.
- `"He asked me to reverse a linked list in groups of k and I first gave an
  O(n^2) approach, then he hinted..."` - that is a story; summarise to the
  question.
- Keep the question's own technical terms: `"Difference between DELETE,
  TRUNCATE and DROP in SQL"`, not "a SQL question".

Rules:

- **A reported question is still a question.** "They asked about my strengths
  and weaknesses" -> `"What are your strengths and weaknesses?"`. "Asked to
  explain my project" -> `"Explain your project"`.
- **A named problem is a question.** "Trapping Rain Water" -> keep the name.
- **A count is not a question.** "There were 4 coding questions" with none
  described gives **zero** entries, not four placeholders. "4 coding questions,
  one on sliding window" gives **one** entry.
- **Split a multi-part question** only when the post presents parts separately.
  "Difference between list and tuple, and explain mutability" as one sentence is
  one entry if the post asked it as one, two if it lists them as two.
- **Puzzles, SQL queries, design prompts, behavioural questions** all count.
- **Do not deduplicate across rounds.** If "tell me about yourself" was asked in
  two rounds, it appears on both.
- A round the post says asked nothing specific -> `questions: []`. Never write a
  question the post does not contain, not even an obvious one.

Questions belong to the round they were asked in. A list of questions with no
round attached, in a post that describes rounds, goes on the round the post
associates them with; if there is genuinely no association, put them on the
round the text sits in and note it.

### 5.4 What counts as a difficulty

`difficulty` on a round, like `overall_difficulty`, is **only what the post says
about that round**: "the OA was easy", "round 2 was brutal", "Focus: ... marked
Easy, Medium, Hard" for the questions it lists.

- The post's own words map as in section 4.7.
- **Never from the questions.** Four hard-looking DP problems with no comment
  from the author -> `difficulty: null`.
- A per-question difficulty list ("Q1 easy, Q2 medium, Q3 hard, Q4 extreme") is
  *not* a statement about the round. Leave `difficulty: null` and let the
  questions carry it; note the call.
- Difficulty said about the process as a whole goes in `overall_difficulty`, not
  copied onto every round.

### 5.5 A round, fully labelled

Synthetic example - these are not quotes from any post in the sample, they are
made up to show the shape:

```json
{"name": "Online Assessment",
 "type": "coding",
 "topics": ["Quantitative Aptitude", "Arrays", "Strings"],
 "questions": ["Remove duplicate characters from a string keeping order",
               "Maximum sum subarray of size k"],
 "difficulty": "medium"}
```

That label is justified only if the post said the OA covered aptitude, arrays
and strings; described those two problems; and called the round moderate. If the
post never called it moderate, `difficulty` is `null` - with everything else
unchanged.

---

## 6. Worked example of a whole line

Synthetic post, invented for this guide:

> **Acme Corp Interview Experience for SDE Intern 2024**
> I applied through my college portal in August 2024. There were 2 rounds.
> **Round 1 (Online Test, 90 min):** aptitude and two coding questions. The
> aptitude part was easy. Coding: find the missing number in an array, and
> check if a string is a palindrome.
> **Round 2 (Technical):** they asked me about OOPs and my project, which used
> React and Node.js. Also asked to write a SQL query to find the second highest
> salary. Stipend was 30,000/month for 6 months.
> Still waiting for the result.

```json
{"post_id": "...", "url": "...", "title": "Acme Corp Interview Experience for SDE Intern 2024",
 "published_at": "2024-09-01", "company_stratum": "other",
 "notes": "Round 1 typed coding: post's account is mostly the two coding problems, aptitude only gets one clause.",
 "label": {
   "is_interview_experience": true,
   "company": "Acme Corp",
   "role": "SDE Intern",
   "year": 2024,
   "experience_level": "intern",
   "rounds": [
     {"name": "Round 1 (Online Test)", "type": "coding",
      "topics": ["Quantitative Aptitude"],
      "questions": ["Find the missing number in an array",
                    "Check if a string is a palindrome"],
      "difficulty": null},
     {"name": "Round 2 (Technical)", "type": "technical",
      "topics": ["OOP"],
      "questions": ["Explain your project",
                    "Write a SQL query to find the second highest salary"],
      "difficulty": null}
   ],
   "overall_difficulty": null,
   "outcome": "unknown",
   "skills_mentioned": ["React", "Node.js", "SQL"],
   "ctc_lpa": null,
   "ctc_text": "Stipend was 30,000/month for 6 months",
   "location": null,
   "confidence": 0.9}}
```

Why each of the awkward ones went that way:

- `year: 2024` - stated in the title and the body, not taken from
  `published_at`.
- `topics` of round 1 holds `Quantitative Aptitude` only. The two coding
  problems are arrays and strings to you and me; the post never says so, so
  the hard rule in section 5.2 keeps them out.
- `difficulty: null` on round 1 even though "the aptitude part was easy" - that
  is a statement about a *section*, not the round. A note would be fair here.
- `overall_difficulty: null` - nothing said about the process as a whole.
- `outcome: "unknown"` - "still waiting".
- `ctc_lpa: null` with the stipend verbatim in `ctc_text` - section 4.10.
- `skills_mentioned` carries React, Node.js and SQL; `OOP` is a topic, not a
  skill.

---

## 7. What this key is, and is not

Written down so no one over-claims from it later:

- **50 posts, drawn by `evaluation/sample_for_labelling.py` with seed 14**,
  stratified across companies by square-root allocation: 7 from the long-tail
  `other` bucket, 2 each from the three largest companies, 1 each from 37 more -
  41 strata in total. Re-running the script reproduces exactly this set.
- **The strata come from post titles**, via `core/aliases.normalise_company`,
  because no company field exists before extraction. A post whose title names no
  company in `config/companies.yaml` is in `other`. So `other` mixes "long-tail
  employer" with "title names no company", and the stratum is a sampling device,
  never evidence for the `company` label.
- **It is not a random sample of the corpus.** Rare companies are
  over-represented by design. A per-field accuracy computed on it is an estimate
  for "a post from some company", not for "the next post the pipeline sees"; a
  corpus-weighted figure would need the stratum weights applied.
- **50 posts is a small sample.** A field that is right 45 times out of 50 has a
  95% interval of roughly 79-96%. Report the interval, not just the point.
  Differences of a few points between two extractors are not differences.
- **One labeller, no second opinion.** There is no inter-annotator agreement
  figure for this key, so "95% accurate" means "95% agreement with one person's
  reading of these rules". The `notes` field is the only record of where that
  reading was debatable. If a second labeller ever does a subset, report the
  agreement; until then, do not describe the key as objective.
- **Some fields will be almost all null or almost all one value**
  (`overall_difficulty`, `experience_level`, `outcome`). Accuracy on a field
  that is `null` 45 times is mostly a measure of restraint, and a baseline that
  answers `null` always will score well on it. Report those fields with their
  value distribution beside the score, or the number flatters everyone.

---

## 8. Finish and verify

```bash
python -m evaluation.sample_for_labelling \
    --in data/clean/posts_anon.jsonl \
    --check evaluation/labelled/real_gold_50.jsonl
```

It exits non-zero until all of the following hold:

- the key's `post_id`s are exactly the 50 the sampler draws for this seed - no
  post swapped out for an easier one, none quietly dropped;
- `url` and `title` on each line still match the corpus, so no label is attached
  to the wrong post;
- every `label` validates as `ExtractionResult` - enums spelled right, no extra
  fields, required fields present;
- no line is still at template state.

It prints counts taken from the key itself (posts labelled, how many are
interview experiences, rounds and questions labelled). None of that is an
accuracy figure: this script never sees a prediction.

Then commit, and only then open the extraction output.

---

## 9. History of this key

**2026-12-07, schema conformance pass.** The 50 labels were first written
against a slightly different shape than `core/schema.py` and none of the 50
validated. The labelling itself was kept; only the shape was changed:

| Change | Rounds / posts |
|---|---|
| `year_source` removed from the label | 50 posts |
| `round_number` removed from rounds | 134 rounds |
| `duration_minutes` removed from rounds (44 held a value) | 134 rounds |
| `outcome` `null` or `"pending"` -> `"unknown"` (section 4.8) | 23 posts |
| `confidence` `"high"` -> `0.9` | 50 posts |
| `rounds[].type` mapped into the five-value enum | 67 rounds |

`year_source` is not part of `ExtractionResult` - it belongs to
`ExperienceRecord` and is derived in code - and all 20 non-null values were
`"stated"`, consistent with the `year` beside them, so nothing was lost.
`round_number` duplicated the list position. `duration_minutes` is real
information with no field to hold it; the schema is not changed by an
evaluation issue (CLAUDE.md rule 4), so those 44 values were dropped.

The 67 round types came in as `online_assessment` (41), `managerial` (9),
`combined` (8), `communication` (4), `behavioral` (3), `screening` (1) and
`group_discussion` (1). Each was decided individually by section 5.1's rule -
what the post spends the round on - using the topics and questions already
recorded for that round:

- **`online_assessment`** -> `coding` (23) when writing code dominates, and
  CS-fundamental MCQs alongside the code do not change that; `aptitude` (9) when
  the round is only quantitative, reasoning, verbal or psychometric, including
  MCQ-only papers; `other` (9) when a substantial aptitude section and a
  substantial coding section sit side by side, or the post says too little to
  type the round at all (1 of those 9).
- **`managerial`** -> `hr` (8), and `technical` (1) for the one round whose
  recorded questions are mostly technical - the exception section 5.1 names.
- **`combined`** -> `hr` (3) where the recorded questions are mostly fit and
  motivation, `other` (5) where the technical and HR halves are within one
  question of each other or the post itself hedges ("HR or TR Interview").
- **`behavioral`** -> `hr` (3). **`communication`** -> `aptitude` (3) for verbal
  ability and spoken English tests, `other` (1) for the essay round, which
  section 5.1 names outright. **`screening`** -> `other` (1).
  **`group_discussion`** -> `other` (1), also named outright.

Two consequences to carry into `docs/evaluation.md`:

- `confidence` is `0.9` on all 50 posts. It therefore carries no information:
  it cannot show where labelling was hard, and comparing the extractor's
  confidence against it only shows whether the extractor is also uniformly
  confident. Do not report a correlation from it.
- 67 of 134 round types were decided in this pass rather than at labelling
  time, from the round's own topics and questions rather than from a fresh
  reading of each post. `type` is therefore the least independent field in the
  key. If the extractor's `type` accuracy ends up materially better or worse
  than its accuracy on `name`, `topics` and `questions`, suspect this pass
  before believing the number.

Unchanged by the pass: every `post_id`, `url` and `title`; all 427 questions,
387 topics and 134 round names; every `company`, `role`, `year`,
`experience_level`, `difficulty`, `overall_difficulty`, `skills_mentioned`,
`ctc_lpa`, `ctc_text`, `location` and `notes`.

---

## 10. Changing this guide

The conventions above will meet a case they do not cover. When that happens:

1. Write the new rule into this guide, in the section it belongs to, with the
   case that forced it.
2. Re-read the posts already labelled that the rule touches, and fix them in the
   same pass - a key labelled by two different conventions is worse than one
   labelled by a convention you disagree with.
3. Note in the pull request which rule changed and how many labels moved. A
   score is not comparable across a convention change, and that fact has to be
   visible in `docs/evaluation.md`.

Do not change a convention to make the extractor look better. If a rule here is
wrong, it is wrong for the baseline too - and if the only reason to change it is
a disagreement you have just seen in the model's output, that is anchoring, not
a correction.
