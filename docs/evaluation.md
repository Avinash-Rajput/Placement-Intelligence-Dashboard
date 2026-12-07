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
