# Evaluation

What this project measures, against what, and what the numbers came out as. Every figure below
was produced by a command printed beside it, over data in this repository, and is reported as it
came out — including where it misses the target we set.

One file is the answer key for everything about extraction:
`evaluation/labelled/real_gold_50.jsonl`, 50 posts labelled by hand before anyone looked at the
extractor's output. How it was drawn and what each field means is `docs/labelling-guide.md`; read
its sections 7 and 9 before quoting any number from here, because they say what this key is not.

---

## 1. Extraction

### 1.1 The question

Extraction is the one step of this pipeline that spends money and needs a network. The reason
given for it is that the structure inside an interview write-up — which rounds there were, what
each covered, what was asked — cannot be read off the text with keywords. That is a claim, and
this section tests it by writing the keyword version and scoring both against the same key.

Three extractors are compared:

| Name | What it is |
|---|---|
| **rule baseline** | `evaluation/rule_baseline.py`: round headings by regex, topics and skills by whole-word scan of `config/*.yaml`, round type by weighted keyword vote, questions by sentence shape, year/pay/outcome/level by regex. No AI. |
| **null floor** | The same module with `--mode null`: `is_interview_experience` false, `outcome` `unknown`, no rounds, every other field empty. It answers nothing at all. |
| **LLM (gemini)** | `pipeline/extract.py` with `gemini-3.5-flash-lite`, the production path, prompt as in `pipeline/prompts.py`. |

The null floor is in the table because most fields in the key are `null` or one value most of the
time (labelling guide, section 7), and an extractor that always answers `null` scores respectably
on them. Without that column, `ctc_lpa` at 100% and `overall_difficulty` at 94% read as skill
rather than as restraint.

All three read exactly what the model is sent: title and body, truncated at
`MAX_POST_CHARS`. None of them is shown `published_at` or the post's url.

### 1.2 How to reproduce

```bash
# the 50 labelled posts, in the key's order, as a pipeline input
python - <<'PY'
import json
order = {json.loads(l)["post_id"]: i
         for i, l in enumerate(open("evaluation/labelled/real_gold_50.jsonl"))}
rows = [r for l in open("data/clean/posts_anon.jsonl")
        if (r := json.loads(l))["post_id"] in order]
rows.sort(key=lambda r: order[r["post_id"]])
with open("data/clean/gold50_posts.jsonl", "w", encoding="utf-8") as fh:
    for r in rows:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
PY

# the LLM column (50 calls; resumes if interrupted)
python -m pipeline.extract \
    --in data/clean/gold50_posts.jsonl \
    --out data/extracted/gold50_records.jsonl \
    --failures data/extracted/gold50_failures.jsonl

# the two baselines
python -m evaluation.rule_baseline --in data/clean/posts_anon.jsonl \
    --out data/extracted/gold50_rule_baseline.jsonl \
    --only evaluation/labelled/real_gold_50.jsonl
python -m evaluation.rule_baseline --in data/clean/posts_anon.jsonl \
    --out data/extracted/gold50_null_baseline.jsonl \
    --only evaluation/labelled/real_gold_50.jsonl --mode null

# the table below, plus the errors quoted in 1.5 and 1.6
python -m evaluation.score_extraction \
    --gold evaluation/labelled/real_gold_50.jsonl \
    --pred "rule baseline=data/extracted/gold50_rule_baseline.jsonl" \
    --pred "null floor=data/extracted/gold50_null_baseline.jsonl" \
    --pred "LLM (gemini)=data/extracted/gold50_records.jsonl" \
    --markdown --errors 5
```

The baselines are deterministic, so their columns reproduce exactly. The LLM column does not: it
is one sampled run per post. Re-running it will move the numbers by a point or two, and nothing
in 1.7 rests on a difference that small.

Run of **2026-12-07**: all 50 posts extracted, no failures
(`data/extracted/gold50_failures.jsonl` is empty), 29 of the 50 records carry a year inferred from
the publication date (see 1.4).

### 1.3 Results

What the key holds, for scale: 50 posts, 45 of them first-hand interview accounts, 134 rounds,
387 topic labels, 427 questions, 63 skill mentions.

| Field | Metric | n | Gold values | rule baseline | null floor | LLM (gemini) |
|---|---|---|---|---|---|---|
| `is_interview_experience` | accuracy | 50 | true 45, false 5 | 92% (81-97) | 10% (4-21) | 96% (87-99) |
| `company` | accuracy | 50 | null 5, Accenture 2, Amazon 2, +40 more | 88% (76-94) | 10% (4-21) | 98% (90-100) |
| `role` | accuracy | 50 | null 9, Software Engineer 6, Summer Intern 5, +27 more | 48% (35-61) | 18% (10-31) | 82% (69-90) |
| `year` | accuracy | 50 | null 30, 2022 7, 2023 6, +3 more | 94% (84-98) | 60% (46-72) | 98% (90-100) |
| `experience_level` | accuracy | 50 | fresher 16, null 16, intern 14, +2 more | 72% (58-83) | 32% (21-46) | 70% (56-81) |
| `overall_difficulty` | accuracy | 50 | null 46, hard 2, easy 1, +1 more | 74% (60-84) | 92% (81-97) | 94% (84-98) |
| `outcome` | accuracy | 50 | unknown 23, selected 21, rejected 6 | 72% (58-83) | 46% (33-60) | 90% (79-96) |
| `ctc_lpa` | accuracy | 50 | null 48, 20.0 1, 7.02 1 | 100% (93-100) | 96% (87-99) | 100% (93-100) |
| `ctc_text` | accuracy | 50 | null 47, 7.02LPA 1, INR 40,000 per month (stipend) 1, +1 more | 80% (67-89) | 94% (84-98) | 94% (84-98) |
| `location` | accuracy | 50 | null 46, Hyderabad 1, Kolkata 1, +2 more | 92% (81-97) | 92% (81-97) | 96% (87-99) |
| `rounds (count)` | accuracy | 50 | 3 22, 2 10, 4 9, +3 more | 52% (39-65) | 10% (4-21) | 86% (74-93) |
| `round type (aligned)` | accuracy | varies | technical 47, hr 21, coding 19, +2 more | 54% (45-63) (n=114) | 0% (n=0) | 72% (64-79) (n=134) |
| `round name (aligned)` | accuracy | varies | Technical Interview 10, Online Assessment 6, HR Interview 5, +79 more | 72% (63-79) (n=114) | 0% (n=0) | 85% (78-90) (n=134) |
| `topics` | P/R/F1 | 387 labelled | — | F1 37%<br>P 36% R 38% | F1 0%<br>P n/a R 0% | F1 38%<br>P 45% R 33% |
| `questions` | P/R/F1 | 427 labelled | — | F1 30%<br>P 52% R 21% | F1 0%<br>P n/a R 0% | F1 54%<br>P 59% R 49% |
| `skills_mentioned` | P/R/F1 | 63 labelled | — | F1 75%<br>P 65% R 90% | F1 0%<br>P n/a R 0% | F1 79%<br>P 74% R 86% |
| `questions (strict)` | P/R/F1, not in the score | 427 labelled | — | F1 22%<br>P 38% R 15% | F1 0%<br>P n/a R 0% | F1 37%<br>P 40% R 33% |
| `topics (lenient)` | P/R/F1, not in the score | 387 labelled | — | F1 39%<br>P 38% R 39% | F1 0%<br>P n/a R 0% | F1 41%<br>P 49% R 36% |
| **field-level score** | mean of the 16 scored rows | | | **71%** | **35%** | **83%** |

Figures in brackets are 95% Wilson intervals, as the labelling guide asks (section 7). On 50
posts they are wide: `role` at 82% means "somewhere between 69% and 90%".

### 1.4 How to read the table

- **The field-level score is the unweighted mean of the 16 rows above it** — ten post-level
  fields, three round numbers, three list F1s. Unweighted because there is no principled
  weighting available (what is a topic worth against an outcome?). All sixteen rows are printed,
  so anyone who disagrees can re-weight them.
- **`confidence` is not scored.** The key holds 0.9 on all 50 posts, so it carries no
  information (labelling guide, section 9). Scoring it would reward uniform confidence.
- **`year` is scored as the extractor answered it.** `pipeline/extract.py` fills an empty year
  from the post's publication date and marks it `year_source="post_date"`; the model is never
  shown that date. Those 29 records are therefore scored as the `null` the model actually
  returned. Without that correction the LLM would be marked wrong for a value the pipeline, not
  the model, supplied.
- **`topics` and `skills_mentioned` match exactly after alias normalisation**, because both sides
  draw on the same closed vocabulary. **`questions` match on token F1 ≥ 0.5**, because the key
  holds a human's one-line summary and any extractor writes its own; exact equality would score
  everyone near zero and measure paraphrase. The two unscored rows are the same fields read the
  other way — questions at a strict 0.8, topics leniently — and are reported so no conclusion
  rests on one threshold.
- **Rounds are aligned by position.** Both the labeller and the model list rounds in the order
  the post presents them, and position is all that can be matched without a second heuristic. One
  inserted or dropped round therefore shifts everything after it, which is why `round type` and
  `round name` are the lowest of the per-field numbers for both extractors and why
  `rounds (count)` is reported beside them.
- **The `null floor` column is not an extractor.** It answers nothing, so its `n=0` on the round
  rows is honest: with no rounds reported, nothing aligns, and every labelled round is a miss.

### 1.5 Three example errors: LLM

**1. A post that is not a hiring interview, read as one — and the error spreads.**
`48b881db8f26b4eb` ("LTIMindtree Ignite Interview Experience") is a post-offer training programme
with internal assessments; the key rules `is_interview_experience: false` and leaves the rest
empty (the labeller's note calls the call ambiguous). The model answered `true` and then filled in
`company: LTIMindtree`, `role: Software Engineer`, `experience_level: fresher`,
`outcome: selected`, 11 skills, three rounds and a `ctc_text` of `"10000 and 20000 rupees
total"` — seven of the eleven post-level fields wrong, plus three rounds and eleven skills the key
does not have, all from one judgement. Both of the model's `is_interview_experience` errors are
this direction (gold `false`, predicted `true`), and those two posts alone hold 10 of its 48
post-level field errors.

**2. Topics left empty where the key unpacks the post's own sentence.**
`27eab38304476b45` (Odoo) says of its first round: *"Array manipulation, algorithmic prowess, and
database design — all were put to the test"*. The key reads that as `Data Structures`,
`Algorithms`, `DBMS`; the model returned `topics: []` for every round of that post. This is the
single biggest cause of the 33% topic recall: **on 61 of the 133 aligned rounds where the key
lists topics, the model listed none**. The prompt's rule 12 ("do not classify a question into a
subject the post never names") appears to be outrunning its rule 11 ("unpacking the post's own
words is reporting"). Whether to call that a model error or a key that unpacks prose generously is
a fair question — it is the field where the two disagree most, and section 1.8 treats it as a
prompt problem rather than a scoring one.

**3. One invented round costs the two real ones.**
`c1a1ad34e4abeb96` (Jindal Steel & Power) begins with CGPA-based resume shortlisting, which the
key explicitly does not count as a round ("mentioned only as 'I applied and got a mail'" is not a
stage — guide 5.1, and the labeller's note says so). The model reported it as round 1, so its
`Online Assessment` and `Interview` land in positions 2 and 3 against the key's 1 and 2: both
aligned pairs score as the wrong name and the wrong type, from one extra round, on a post where
every post-level field including the stipend was right. The model's `rounds (count)` is wrong on 7
of 50 posts, and in all seven it reported more rounds than the key, never fewer.

### 1.6 Three example errors: rule baseline

**1. A company name taken from the title of a post about a college.**
`609db99dd7260e7b` ("Pace Institute of Technology Campus Experience") is a student's account of
choosing a degree. The baseline's title rule — the words before "Interview"/"Campus" are the
employer — returned `Pace Institute of Technology` where the key has `null`. It made the same
mistake on `65c82f8476623831` ("ICFAI Hyderabad"), a university admission interview. Five of its
six `company` errors are on the five posts that are not hiring interviews at all; the sixth is
`Jindal Steel & Power Ltd.` against the key's `Jindal Steel & Power Limited`, which the scorer
counts as a miss because it does not rewrite words.

**2. A difficulty word anywhere in a paragraph becomes the round's difficulty.**
The key records `overall_difficulty` on 4 of 50 posts; the baseline reports one on 13 and is wrong
on 13 fields — 11 posts where the key says nothing and it answered anyway, plus 2 of the 4 the key
does record, which it missed. The mechanism is visible in `609db99dd7260e7b`, where "medium" comes
out of prose about a college course, and in `c1a1ad34e4abeb96`, where "easy" is lifted from a
sentence about three sections of a test. The labelling guide (5.4) forbids reading difficulty off
anything but the post's own verdict on that round, and no regex can tell "the round was tough" from
"the second question was tough". On this field the null floor (92%) beats the baseline (74%) by
refusing to answer.

**3. A round the key drops is kept, and everything after it shifts; a sentence becomes pay.**
`5cf1651e14cf8614` (NTT Data) lists "Round 2:- GD" and then says *"This did not happen in our
case"*, so the key omits it. The baseline keeps the heading, and from there its round 2 is
compared against the key's round 3 and so on: its `Technical Interview` and
`Managerial and HR Combined` both score as wrong names and wrong types — on a post where its
vocabulary scan matched 15 of the key's 19 topic labels. Separately, on `e3e2fa4d1e952da3` its
`ctc_text` is the whole sentence
*"Next, I faced a managerial round which was basically a salary discussion and working
location."* — the fallback that takes a pay-mentioning sentence when no figure parses, firing on a
post that states no pay. The baseline is wrong on `ctc_text` 10 times; the null floor is wrong 3
times.

### 1.7 Does the LLM earn its place?

Yes, on this key, with two honest qualifications.

The LLM leads the rule baseline by **12 points of field-level score (83% against 71%)** and the
null floor by 48. The lead is not spread evenly, and where it comes from is the useful part:

| Field | rule baseline | LLM | Difference |
|---|---|---|---|
| `role` | 48% | 82% | +34 |
| `rounds (count)` | 52% | 86% | +34 |
| `questions` (F1) | 30% | 54% | +24 |
| `overall_difficulty` | 74% | 94% | +20 |
| `outcome` | 72% | 90% | +18 |
| `round type (aligned)` | 54% | 72% | +18 |
| `round name (aligned)` | 72% | 85% | +13 |
| `company` | 88% | 98% | +10 |
| `experience_level` | 72% | 70% | **−2** |
| `topics` (F1) | 37% | 38% | +1 |

Every field where the gap is large is a field that needs the post to be *read*: how many stages
there were and where each began, what was actually asked, whether the author got the job, and
whether the post's talk of difficulty was a verdict or a mood. The two fields where the baseline
holds its own are the ones a keyword can do honestly — a vocabulary scan finds topic and skill
words about as well as a model does (`topics` F1 37% against 38%, `skills_mentioned` 75% against
79%) — and `experience_level`, where the baseline is two points *ahead*, well inside the interval
and not a real difference, but see 1.8 for why it is not an accident either.

The qualifications:

- **Most of these gaps are not statistically resolved on 50 posts.** Only three fields have
  non-overlapping 95% intervals: `role` (35-61 against 69-90), `rounds (count)` (39-65 against
  74-93) and `round type` (45-63 against 64-79). The intervals overlap on `company`, `outcome`,
  `overall_difficulty` and `round name`, so each of those on its own is suggestive rather than
  settled, and the F1 rows carry no interval at all. What is not in doubt is the direction: the
  LLM is ahead or level on 15 of the 16 rows, and that pattern across fields is the result, not
  any single row.
- **The comparison is of one LLM run against a deterministic baseline.** A second run would
  differ by a point or two per field.

### 1.8 The target: 85% field-level

**The target was ≥ 85% field-level for the LLM. It came out at 83%, so the target is missed by
two points.** The interval on the individual rows is wide enough that the true value could be
either side of 85%, and we are not claiming it is: the number is 83%.

What is holding it down is specific, and three of the four are addressable without touching the
model:

1. **`topics` F1 38%** — the largest single drag on the mean. 61 of 133 aligned rounds got no
   topics at all (1.5, example 2). Separately, **167 of the key's 387 topic labels (43%) are names
   `config/topics.yaml` does not contain** — `Algorithms` (42), `HR` (31), `Coding` (28),
   `Behavioral` (24), `Language Fundamentals` (20) and seven more — so the key and the prompt are
   partly working from different vocabularies. Reading topics leniently only moves the figure from
   38% to 41%, so the vocabulary gap is the smaller half of the problem and under-reporting is the
   larger.
2. **`experience_level` 70%** — 13 of the 15 misses are the key saying `fresher` where the model
   says `null`. The labelling guide (4.5) treats a stated on-campus placement or final-year hire
   as `fresher`; the prompt never tells the model that, and it correctly refuses to infer. This is
   a convention that exists in one document and not the other, which is exactly the failure mode
   the guide warns about in its section 0.
3. **`role` 82%** — of the 9 misses, four differ only in wording (`Frontend Development` vs
   `Frontend Development Role`, `Summer Intern` vs `summer internship`, `Software Engineering
   Intern` vs `Software Engineering Internship`), which the scorer counts as wrong because it
   compares text and does not rewrite words. A lenient reading of this field would raise it, and
   we have not adopted one, because "SDE" and "Software Development Engineer" being the same role
   is a judgement the scorer should not be making silently.
4. **`round type` 72%** — read this one against the labelling guide's own caveat (section 9): 67
   of the key's 134 round types were assigned in a later schema-conformance pass rather than at
   labelling time, which makes `type` the least independent field in the key. Both extractors
   score worse on `type` than on `name`, and the guide says to suspect that pass before believing
   the number.

So the honest reading is: the LLM clears the target on the fields the site shows as facts about a
company (`company` 98%, `year` 98%, `outcome` 90%, `rounds (count)` 86%, `overall_difficulty` 94%,
`ctc_lpa` 100%), and the 83% average is pulled down mainly by `topics`, plus one documented
convention gap and one strict text comparison. The next prompt change should address point 1 and
point 2; the key's own section 9 caveat covers point 4.

### 1.9 What this measurement is not

Beyond the limits the labelling guide already records for the key itself (50 posts, one labeller,
no inter-annotator agreement, a stratified rather than random sample), the scoring adds its own:

- **The question threshold is a choice.** `questions` F1 is 54% at token F1 ≥ 0.5 and 37% at
  ≥ 0.8. The ordering of extractors is the same at both, which is the only property we rely on.
- **Position alignment of rounds penalises a split twice.** A post the extractor divided
  differently loses on `rounds (count)` and then on `type` and `name` for every round after the
  divergence. `topics` and `questions` are pooled per post precisely to keep that from happening a
  third time.
- **The sample is not corpus-weighted.** Rare companies are over-represented by the sampler's
  square-root allocation, so these are estimates for "a post from some company", not for the next
  post the pipeline sees.
- **Nothing here measures the extractor on posts it failed on**, because on these 50 there were
  none. Failure rates belong to a full run over `data/clean/posts_anon.jsonl`, not to this key.
- **No corpus-level claim follows from this section.** It says how well 50 labelled posts were
  read, by three extractors, on one day, with one model.

---

## 2. Question tagging

### 2.1 The question

The extracted records hold a round's topics on the round, so they can say an Amazon round covered
Arrays and Two Pointers without saying *which* question was the two-pointer array problem. The
company page wants the drill-down — Arrays (42) → Two Pointers (11) → the questions — and
`pipeline/tag_questions.py` is a second, cheap pass that produces one label pair per question:
`topic` (any name in `config/topics.yaml`) and `pattern` (only a pattern-kind topic, i.e. a
solution technique). Both vocabularies are closed, and anything the model answers outside them is
dropped to `null`.

Two things are being measured, and only the second is in doubt:

- **topic** — can a one-line question summary be sorted into the project's topic vocabulary?
- **pattern** — can the *intended technique* be read off that same one line? This is the claim the
  drill-down rests on, and it is the one that could easily be false: by the time a question
  reaches this step it is already a summary somebody else wrote, and there is no post to read
  around it.

The reference labels are `evaluation/labelled/question_tags_gold_100.jsonl`: 100 of the 427
questions in `real_gold_50.jsonl`, drawn with `random.Random(51)`.

**These are reference labels made by Claude, not hand-labelled.** The issue asks for a hand-made
key and this is not one: the 100 label pairs were produced by Claude (Opus 5) reading the question
text, under the rules below, and committed before the tagger had been run even once (commit
`4167f3f`) so they are at least not anchored on its output. They are not an answer key, and §1's
`real_gold_50.jsonl` — which *was* labelled by a person — should not be read as having the same
standing as this file.

What follows from that is the whole frame of this section, so it is stated once here and repeated
in the tables: **the numbers below are agreement between two models, not accuracy.** Two systems
of the same kind, asked the same question, agreeing is weak evidence that either is right — they
share the habits that produce a wrong answer, and nothing here can tell agreement caused by both
being correct from agreement caused by both reading a line the same mistaken way. Where they
disagree, §2.4 and §2.5 say which of the two this author would side with, and that judgement is
also Claude's. A person labelling these 100 questions is the work that would turn this section
into a measurement; §2.6 says so again.

Two labelling conventions were needed that §1's extraction key did not need, and both are in the
tagging prompt as well as in the reference labels — the §1.8 point 2 mistake, not repeated:

- **A question naming several subjects takes the first one.** "Paging and ACID properties" is
  `Memory Management`. The alternative — `null`, or a set of acceptable answers — would either
  throw away a question the text answers plainly or stop the field being single-valued.
- **A language named only to say what to write the answer in is not the subject.** "Java: print
  duplicate numbers in an array" is `Arrays`; "Python: difference between mutable and immutable
  objects" is `Python`.

### 2.2 How to reproduce

```bash
# the key's own questions, in record shape, so round/question indices line up with the key
python - <<'PY'
import json
rows = [json.loads(l) for l in open("evaluation/labelled/real_gold_50.jsonl")]
out = [{"post_id": r["post_id"], "source": "geeksforgeeks",
        "rounds": [{"questions": rd.get("questions") or []}
                   for rd in (r["label"].get("rounds") or [])]}
       for r in rows if any(rd.get("questions") for rd in (r["label"].get("rounds") or []))]
with open("data/extracted/gold100_questions.jsonl", "w", encoding="utf-8") as fh:
    for row in out:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
PY

# tag them (11 calls; resumes if interrupted)
python -m pipeline.tag_questions \
    --in data/extracted/gold100_questions.jsonl \
    --out data/extracted/gold100_question_tags.jsonl \
    --failures data/extracted/gold100_question_tag_failures.jsonl

# score the 100 labelled ones
python - <<'PY'
import json
from evaluation.score_extraction import wilson_interval

def rows(path, key=lambda r: (r["post_id"], r["round_index"], r["question_index"])):
    return {key(r): r for r in map(json.loads, open(path))}

gold = rows("evaluation/labelled/question_tags_gold_100.jsonl")
pred = rows("data/extracted/gold100_question_tags.jsonl")
for field in ("topic", "pattern"):
    hits = sum(g["label"][field] == pred.get(k, {}).get(field) for k, g in gold.items())
    floor = sum(g["label"][field] is None for g in gold.values())
    lo, hi = wilson_interval(hits, len(gold))
    print(f"{field:8} {hits}/{len(gold)} = {hits/len(gold):.0%} ({lo:.0%}-{hi:.0%})"
          f"   always-null floor {floor/len(gold):.0%}")
    for k, g in gold.items():
        want, got = g["label"][field], pred.get(k, {}).get(field)
        if want != got:
            print(f"    {want!r:26} vs {got!r:26} | {g['question'][:56]}")
PY
```

Run of **2026-12-07**, `gemini-3.5-flash-lite`: 427 questions, 11 calls, no failures
(`data/extracted/gold100_question_tag_failures.jsonl` is empty); 8 questions were answered from
the text cache rather than sent, being repeats of another.

### 2.3 Results

100 questions. Every figure is **agreement with Claude's reference labels**, not accuracy: see
§2.1. `null` is scored as its own class in both rows, so the "always-null" column is a real
competitor and not a formality.

| Field | n | Claude's reference labels | always-null floor | agreement with Claude's labels (gemini) |
|---|---|---|---|---|
| `topic` | 100 | 33 distinct topics; `null` 7 | 7% (3-14) | **84% (76-90)** |
| `pattern` | 100 | `null` 90, Math 3, Two Pointers 2, Dynamic Programming 2, +3 more | 90% (83-94) | **90% (83-94)** |

Figures in brackets are 95% Wilson intervals, as the labelling guide asks. They describe sampling
error on 100 questions only, and say nothing about whether the labels being agreed with are
right.

### 2.4 Where the two labellings differ on `topic`

16 disagreements — not errors, since neither side is an answer key (§2.1). The direction they are
*not* in is the first thing to say: **the tagger never answered `null` where the reference labels
have a topic.** That is the opposite of its behaviour on round
`topics` in §1.5 (61 of 133 aligned rounds got no topics at all), and it is what the drill-down
needs — a question with no topic is a question the student cannot find.

Sorted by what would fix them:

| What happened | n | Examples |
|---|---|---|
| The first-named tie-break, where the tagger answered with a later subject | 5 | "Puzzles and logical reasoning" → `Logical Reasoning`; "Searching and sorting time complexities" → `Time and Space Complexity` |
| "resume" read as `Projects Discussion` | 2 | "Extracurricular activities on the resume", "Best thing on your resume" |
| The reference label is `null`, and the tagger supplied the missing context | 4 | "volatile keyword and use case example" → `Java`; "@SpringBootApplication annotation" → `Java` |
| Structure vs technique as the *topic* | 1 | "House Robber 1 and House Robber 2" → `Dynamic Programming`, where the reference label is `Arrays` with DP as the pattern |
| Two defensible readings | 4 | "Database design challenges" `DBMS`/`System Design`; "What would you do if teammates were not cooperating?" `Teamwork`/`Situational Questions` |

Only the second and fourth groups look like something to change, and both are specific: the
`Projects Discussion` alias list in `config/topics.yaml` contains "resume projects", which invites
a question about a résumé to land there; and the prompt never says that when a question is known
by its technique the *topic* should still be the structure it operates on. The first group is a
tie-break the model is told about and loses anyway, and on two of those five ("Searching and
sorting time complexities") the model's answer is arguably the better reading of the question.

### 2.5 The pattern field does not beat refusing to answer

**`pattern` agrees 90% of the time, and so does answering `null` every time. The two are the same
number, with the same interval.** The figure is carried entirely by the 90 questions where the
reference label has no pattern, and against these labels the field is not distinguishable from
silence.

What is actually underneath it, on the 10 questions that carry information:

- the model found 5 of the key's 10 patterns (Two Pointers ×2, DFS, BFS, Binary Search);
- it missed 5, answering `null` — gcd → `Math`, "product of all elements except itself" →
  `Prefix Sum`, "divisible by 3 over 10^9 characters" → `Math`, "sum of digits of all numbers"
  → `Math`, "print duplicate numbers in an array" → `Hashing`. **Four of the five misses are
  arithmetic or hashing**, the two patterns whose technique is least likely to be named in a
  problem statement;
- it answered a pattern on 4 questions where the key has none ("Circular shift of an array without
  extra space" → `Two Pointers`, "maximum depth of a binary tree" → `DFS`, "BFS question" →
  `BFS`, "maximum profit for a shop owner" → `Greedy`);
- and it disagreed once where both answered: Kadane's algorithm as `Prefix Sum` rather than
  `Dynamic Programming`.

So the honest reading is: `topic` works and is ready for the drill-down's first level;
`pattern` is 5 right, 5 missed, 4 over-answered on a 100-question sample, which measures as a tie
with silence. **The second level of the drill-down should not be presented to a student as a
count of techniques on this evidence.** Two of those groups are the reference labels' conventions
rather than anything the tagger got wrong ("BFS question" is a vague mention by rule 7, and whether a sweep
"without extra space" *is* Two Pointers is a fair argument), which is exactly why the raw
disagreement list is printed above rather than summarised into a verdict.

What the issue's "Unspecified" bucket is for is now a measured quantity rather than a guess: most
questions have no pattern, and the ones that do are mostly the ones whose text names it.

### 2.6 What this measurement is not

- **It is not accuracy, and the labels are not independent of what they score.** The reference
  labels were made by Claude and the tagger is Gemini — two different providers, but two systems
  of the same kind, so their errors are correlated in ways a person's would not be. Agreement of
  84% is consistent with both being right 84% of the time and with both being wrong together on a
  share of the rest, and nothing in this section separates those. **Replacing these 100 labels
  with a person's is the single change that would make §2 a measurement.** Until then, read it as
  a consistency check that caught real problems (§2.5's tie with silence, §2.7's thin counts)
  rather than as a score.
- **100 questions, one labeller, no inter-annotator agreement** — the same limits §1.9 records for
  the extraction key, and the intervals are wide: `topic` at 84% means "somewhere between 76% and
  90%".
- **The reference labels' questions are the human labeller's summaries, not the tagger's.** This
  section scores the tagger on `real_gold_50.jsonl`'s question text; the corpus run tags the
  question text `pipeline/extract.py` wrote, which is a different (and on §1.3's evidence, often
  rougher) sentence. The agreement here is therefore an upper bound on the corpus, not a
  measurement of it.
- **`confidence` is not scored.** The reference labels do not carry one.
- **Nothing here measures the two labels *together*.** A question needs the right topic *and* the
  right pattern to be found by the drill-down, and the joint figure is not reported because on
  10 informative pattern rows it would be an exercise in rounding.

### 2.7 The corpus run

```bash
python -m pipeline.tag_questions \
    --in data/extracted/records.jsonl \
    --out data/extracted/question_tags.jsonl
```

Run of **2026-12-07**, `gemini-3.5-flash-lite`: **3,732 questions from 332 posts, all tagged**, in
87 calls. Those 3,732 rows carry only **3,581 distinct `(post_id, round_index, question_index)`
keys**: `data/extracted/records.jsonl` itself holds 24 posts twice (434 rows, 410 distinct
`post_id`s, the repeats in one contiguous band - two `pipeline/extract.py` processes appending at
once, since its cache is read at startup), and 21 of those 24 pairs are different samplings of the
same post rather than copies. So 151 keys are duplicated across 20 posts and 5 of them carry
different labels in their two rows. **Issue #16's loader must not key `round_questions` on those
three columns until `records.jsonl` is de-duplicated**; the counts in this section are over rows,
and are within 4% of the distinct-key counts either way — 86 in the first pass plus one re-run that picked up 7 questions the model had skipped
an index for (`missing_answer`). 294 questions were answered from the text cache as repeats of
another, and `data/extracted/question_tag_failures.jsonl` is now empty. A third run sends nothing
and writes nothing, which is what idempotence means for a step whose output is its cache.

| | count | share |
|---|---|---|
| questions tagged | 3,732 | — |
| with a `topic` | 3,338 | 89% |
| with a `pattern` | 263 | 7% of all questions |
| with a `pattern`, counting only questions whose topic is a DSA topic | 260 | **34% of 758** |

The last row is the one to read. A pattern is only meaningful for a coding problem, and 1,202 of
the corpus's questions are behavioural, 906 core CS, 93 aptitude — so "7% of questions have a
pattern" mostly measures what the corpus is made of. Among the 758 questions about a data
structure or algorithm, a third carry a technique, and all 16 patterns in `config/topics.yaml` are
used at least five times.

The drill-down the feature was built for does come out of this, at these sizes:

| | |
|---|---|
| Arrays → Two Pointers | 31 |
| Linked List → Two Pointers | 14 |
| Strings → Two Pointers / Sliding Window | 13 / 13 |
| Arrays → Sliding Window | 12 |
| Trees → BFS | 11 |

Which is the honest scale to design the company page against: corpus-wide, the largest
structure → pattern cell holds 31 questions, so **a single company's page will usually show one
or two questions per pattern, not the "Arrays (42) → Two Pointers (11)" of the issue's sketch**.
Read that together with §2.5: the counts are thin, and the measurement says the pattern label is
not yet distinguishable from silence. Grouping by `topic` is supported by both numbers; a
`pattern` level should be presented as a filter over named questions rather than as a statistic,
and the "Unspecified" bucket will be the largest one on the page.
