# Placement Intelligence — Issue plan


# M1 Setup & data


---

## Set up monorepo structure, README, env and gitignore
Labels: setup

## Goal
Create the empty project skeleton exactly as described in CLAUDE.md so every later issue has a place to go.

**Depends on:** none

## Tasks
- [ ] Create folders core/, core/llm/, pipeline/, backend/app/routers/, backend/app/services/, evaluation/, config/, data/samples/, docs/, tests/ with `__init__.py` where Python
- [ ] Write README.md: problem, features, architecture diagram (ASCII), setup steps for backend, pipeline and frontend
- [ ] Write `.gitignore` (.venv, node_modules, .env, data/raw, data/clean, data/extracted, *.db, __pycache__, .next)
- [ ] Write `.env.example` with GEMINI_API_KEY, GROQ_API_KEY, DATABASE_PATH, NEXT_PUBLIC_API_URL (empty values)
- [ ] Write `backend/requirements.txt` (fastapi, uvicorn, pydantic, pyyaml, python-dotenv, pytest) with pinned versions
- [ ] Create `pyproject.toml` with pytest config (testpaths = tests)
- [ ] Copy CLAUDE.md to AGENTS.md (identical content)
- [ ] Do NOT scaffold the Next.js app here (separate issue)

## Files to touch
- `README.md`
- `.gitignore`
- `.env.example`
- `pyproject.toml`
- `backend/requirements.txt`
- `AGENTS.md`
- `all new empty folders + __init__.py`

## Do not touch
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`
- No application code in this issue, only structure and config

## Done when
- [ ] `pytest` runs (0 tests is fine) from a fresh clone
- [ ] README setup steps work on Ubuntu with a venv

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Set up monorepo structure, README, env and gitignore" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Create the empty project skeleton exactly as described in CLAUDE.md so every later issue has a place to go.

TASKS:
1. Create folders core/, core/llm/, pipeline/, backend/app/routers/, backend/app/services/, evaluation/, config/, data/samples/, docs/, tests/ with `__init__.py` where Python
2. Write README.md: problem, features, architecture diagram (ASCII), setup steps for backend, pipeline and frontend
3. Write `.gitignore` (.venv, node_modules, .env, data/raw, data/clean, data/extracted, *.db, __pycache__, .next)
4. Write `.env.example` with GEMINI_API_KEY, GROQ_API_KEY, DATABASE_PATH, NEXT_PUBLIC_API_URL (empty values)
5. Write `backend/requirements.txt` (fastapi, uvicorn, pydantic, pyyaml, python-dotenv, pytest) with pinned versions
6. Create `pyproject.toml` with pytest config (testpaths = tests)
7. Copy CLAUDE.md to AGENTS.md (identical content)
8. Do NOT scaffold the Next.js app here (separate issue)

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- README.md
- .gitignore
- .env.example
- pyproject.toml
- backend/requirements.txt
- AGENTS.md
- all new empty folders + __init__.py

DO NOT MODIFY:
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- No application code in this issue, only structure and config
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- `pytest` runs (0 tests is fine) from a fresh clone
- README setup steps work on Ubuntu with a venv

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## Add GitHub Actions CI for backend tests and frontend build
Labels: setup

## Goal
Every push runs tests automatically so broken code is caught early.

**Depends on:** “Set up monorepo structure”

## Tasks
- [ ] Create `.github/workflows/ci.yml` with two jobs: python (3.11, install backend/requirements.txt, run pytest) and frontend (Node 20, npm ci, npm run lint, npm run build) in frontend/
- [ ] Frontend job must skip cleanly if frontend/package.json does not exist yet
- [ ] Add a CI status badge to README.md

## Files to touch
- `.github/workflows/ci.yml`
- `README.md (badge line only)`

## Do not touch
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`
- No secrets needed in CI; tests must not call real APIs

## Done when
- [ ] Green check on a push to main
- [ ] Badge visible in README

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Add GitHub Actions CI for backend tests and frontend build" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Every push runs tests automatically so broken code is caught early.

TASKS:
1. Create `.github/workflows/ci.yml` with two jobs: python (3.11, install backend/requirements.txt, run pytest) and frontend (Node 20, npm ci, npm run lint, npm run build) in frontend/
2. Frontend job must skip cleanly if frontend/package.json does not exist yet
3. Add a CI status badge to README.md

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- .github/workflows/ci.yml
- README.md (badge line only)

DO NOT MODIFY:
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- No secrets needed in CI; tests must not call real APIs
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- Green check on a push to main
- Badge visible in README

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## Run interview-scraper to collect ~5000 GFG posts
Labels: data

## Goal
Get the raw dataset using the separate interview-scraper tool (manual task, no code in this repo).

**Depends on:** none

## Tasks
- [ ] In the interview-scraper folder: `python scrape_gfg.py --dry-run`, check titles/text look right
- [ ] Run `python scrape_gfg.py --target 5000` (resumable with Ctrl+C)
- [ ] Copy `data/gfg_posts.jsonl` into this repo at `data/raw/gfg_posts.jsonl` (git-ignored)
- [ ] Post stats in this issue: number of posts, date range, number in gfg_failed.jsonl
- [ ] Commit 20 anonymised example posts to `data/samples/gfg_posts_sample.jsonl` for tests

## Files to touch
- `data/raw/gfg_posts.jsonl (not committed)`
- `data/samples/gfg_posts_sample.jsonl`

## Do not touch
- `frontend/`
- `backend/`
- `.env`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`
- Do not increase scraper speed below a 1.5 s delay
- Do not commit the full raw dataset

## Done when
- [ ] ~5000 posts on disk
- [ ] Sample file committed
- [ ] Stats posted here

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Run interview-scraper to collect ~5000 GFG posts" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Get the raw dataset using the separate interview-scraper tool (manual task, no code in this repo).

TASKS:
1. In the interview-scraper folder: `python scrape_gfg.py --dry-run`, check titles/text look right
2. Run `python scrape_gfg.py --target 5000` (resumable with Ctrl+C)
3. Copy `data/gfg_posts.jsonl` into this repo at `data/raw/gfg_posts.jsonl` (git-ignored)
4. Post stats in this issue: number of posts, date range, number in gfg_failed.jsonl
5. Commit 20 anonymised example posts to `data/samples/gfg_posts_sample.jsonl` for tests

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- data/raw/gfg_posts.jsonl (not committed)
- data/samples/gfg_posts_sample.jsonl

DO NOT MODIFY:
- frontend/
- backend/
- .env
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- Do not increase scraper speed below a 1.5 s delay
- Do not commit the full raw dataset
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- ~5000 posts on disk
- Sample file committed
- Stats posted here

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## Document data collection and ethics
Labels: data, docs

## Goal
Evaluators will ask how and whether we were allowed to collect the data. Write it down once, clearly.

**Depends on:** none

## Tasks
- [ ] Write `docs/data-collection.md`: source URL, what robots.txt allows for User-agent *, delay and User-Agent used, what is stored and what is not
- [ ] Privacy: no author names, emails/phones/URLs masked by the scraper, names removed by NER later
- [ ] Display policy: site shows title, date, snippet and link, never full posts
- [ ] Add a short 'Data' section to README linking to the doc

## Files to touch
- `docs/data-collection.md`
- `README.md (Data section only)`

## Do not touch
- `frontend/`
- `backend/`
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`
- State only facts we checked; mark anything unverified as 'to confirm'

## Done when
- [ ] Doc reviewed and linked from README

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Document data collection and ethics" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Evaluators will ask how and whether we were allowed to collect the data. Write it down once, clearly.

TASKS:
1. Write `docs/data-collection.md`: source URL, what robots.txt allows for User-agent *, delay and User-Agent used, what is stored and what is not
2. Privacy: no author names, emails/phones/URLs masked by the scraper, names removed by NER later
3. Display policy: site shows title, date, snippet and link, never full posts
4. Add a short 'Data' section to README linking to the doc

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- docs/data-collection.md
- README.md (Data section only)

DO NOT MODIFY:
- frontend/
- backend/
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- State only facts we checked; mark anything unverified as 'to confirm'
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- Doc reviewed and linked from README

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## Pipeline: clean posts and drop non-interview content
Labels: data

## Goal
Turn raw scraped posts into clean text and remove posts that are not interview experiences.

**Depends on:** “Run interview-scraper”

## Tasks
- [ ] Create `pipeline/io.py` with read_jsonl / write_jsonl helpers
- [ ] Create `pipeline/clean.py` CLI: --in data/raw/gfg_posts.jsonl --out data/clean/posts.jsonl
- [ ] Normalise whitespace and unicode, remove leftover boilerplate lines (Comment, More info, Advertise with us, …)
- [ ] Drop posts under 120 words and posts whose title has none of: interview, experience, placement, internship, hiring (log each reason)
- [ ] Print a summary: kept, dropped by reason
- [ ] Tests in `tests/pipeline/test_clean.py` using data/samples

## Files to touch
- `pipeline/io.py`
- `pipeline/clean.py`
- `tests/pipeline/test_clean.py`

## Do not touch
- `frontend/`
- `backend/`
- `core/schema.py`
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`

## Done when
- [ ] CLI runs on the full raw file
- [ ] Summary printed
- [ ] Tests pass

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Pipeline: clean posts and drop non-interview content" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Turn raw scraped posts into clean text and remove posts that are not interview experiences.

TASKS:
1. Create `pipeline/io.py` with read_jsonl / write_jsonl helpers
2. Create `pipeline/clean.py` CLI: --in data/raw/gfg_posts.jsonl --out data/clean/posts.jsonl
3. Normalise whitespace and unicode, remove leftover boilerplate lines (Comment, More info, Advertise with us, …)
4. Drop posts under 120 words and posts whose title has none of: interview, experience, placement, internship, hiring (log each reason)
5. Print a summary: kept, dropped by reason
6. Tests in `tests/pipeline/test_clean.py` using data/samples

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- pipeline/io.py
- pipeline/clean.py
- tests/pipeline/test_clean.py

DO NOT MODIFY:
- frontend/
- backend/
- core/schema.py
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- (see CLAUDE.md)
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- CLI runs on the full raw file
- Summary printed
- Tests pass

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## Pipeline: deduplicate posts (exact and near-duplicate)
Labels: data

## Goal
Remove the same story posted twice so counts and charts are not inflated.

**Depends on:** “Pipeline: clean posts”

## Tasks
- [ ] Create `pipeline/dedup.py` CLI: --in data/clean/posts.jsonl --out data/clean/posts_dedup.jsonl
- [ ] Exact duplicates: hash of normalised text
- [ ] Near duplicates: TF-IDF cosine similarity > 0.9 within the same company hint (scikit-learn); keep the longer post
- [ ] Report how many of each kind were removed
- [ ] Tests with two near-identical posts and one different post

## Files to touch
- `pipeline/dedup.py`
- `tests/pipeline/test_dedup.py`
- `backend/requirements.txt (scikit-learn)`

## Do not touch
- `frontend/`
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`

## Done when
- [ ] Counts reported
- [ ] Tests pass

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Pipeline: deduplicate posts (exact and near-duplicate)" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Remove the same story posted twice so counts and charts are not inflated.

TASKS:
1. Create `pipeline/dedup.py` CLI: --in data/clean/posts.jsonl --out data/clean/posts_dedup.jsonl
2. Exact duplicates: hash of normalised text
3. Near duplicates: TF-IDF cosine similarity > 0.9 within the same company hint (scikit-learn); keep the longer post
4. Report how many of each kind were removed
5. Tests with two near-identical posts and one different post

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- pipeline/dedup.py
- tests/pipeline/test_dedup.py
- backend/requirements.txt (scikit-learn)

DO NOT MODIFY:
- frontend/
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- (see CLAUDE.md)
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- Counts reported
- Tests pass

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## Pipeline: anonymise person names with spaCy
Labels: data

## Goal
Posts sometimes mention interviewers or friends by name. Remove them before storage.

**Depends on:** “Pipeline: deduplicate”

## Tasks
- [ ] Create `core/pii.py` with `mask_text(text) -> str`: emails, phones, URLs (regex) and PERSON entities (spaCy en_core_web_sm) -> [EMAIL]/[PHONE]/[URL]/[NAME]
- [ ] Do NOT mask company names or technology names (check against config aliases if available)
- [ ] Create `pipeline/anonymise.py` CLI using core/pii.py: --in posts_dedup.jsonl --out data/clean/posts_anon.jsonl
- [ ] Tests: names masked, 'Amazon', 'Java', 'Spring Boot' not masked

## Files to touch
- `core/pii.py`
- `pipeline/anonymise.py`
- `tests/core/test_pii.py`
- `backend/requirements.txt (spacy)`

## Do not touch
- `frontend/`
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`
- core/pii.py will be reused for resumes: keep it a pure function with no file I/O

## Done when
- [ ] Spot check of 30 posts shows no person names
- [ ] Tests pass

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Pipeline: anonymise person names with spaCy" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Posts sometimes mention interviewers or friends by name. Remove them before storage.

TASKS:
1. Create `core/pii.py` with `mask_text(text) -> str`: emails, phones, URLs (regex) and PERSON entities (spaCy en_core_web_sm) -> [EMAIL]/[PHONE]/[URL]/[NAME]
2. Do NOT mask company names or technology names (check against config aliases if available)
3. Create `pipeline/anonymise.py` CLI using core/pii.py: --in posts_dedup.jsonl --out data/clean/posts_anon.jsonl
4. Tests: names masked, 'Amazon', 'Java', 'Spring Boot' not masked

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- core/pii.py
- pipeline/anonymise.py
- tests/core/test_pii.py
- backend/requirements.txt (spacy)

DO NOT MODIFY:
- frontend/
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- core/pii.py will be reused for resumes: keep it a pure function with no file I/O
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- Spot check of 30 posts shows no person names
- Tests pass

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## Google Form for seniors' interview experiences + importer
Labels: data

## Goal
Collect a small set of our own consented data, useful as Atria-specific examples and a scraping backup.

**Depends on:** none

## Tasks
- [ ] Create the Google Form (manual): company, role, year, rounds, questions, outcome, free text, consent checkbox
- [ ] Create `pipeline/form_import.py` CLI: --in form_export.csv --out data/raw/form_posts.jsonl, same fields as scraped posts, source='form'
- [ ] Skip rows without consent; never import the respondent's name or email
- [ ] Tests with a 3-row sample CSV

## Files to touch
- `pipeline/form_import.py`
- `tests/pipeline/test_form_import.py`
- `data/samples/form_sample.csv`

## Do not touch
- `frontend/`
- `backend/`
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`
- The form must say how the data is used and that it is anonymised

## Done when
- [ ] At least 10 real submissions imported
- [ ] Tests pass

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Google Form for seniors' interview experiences + importer" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Collect a small set of our own consented data, useful as Atria-specific examples and a scraping backup.

TASKS:
1. Create the Google Form (manual): company, role, year, rounds, questions, outcome, free text, consent checkbox
2. Create `pipeline/form_import.py` CLI: --in form_export.csv --out data/raw/form_posts.jsonl, same fields as scraped posts, source='form'
3. Skip rows without consent; never import the respondent's name or email
4. Tests with a 3-row sample CSV

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- pipeline/form_import.py
- tests/pipeline/test_form_import.py
- data/samples/form_sample.csv

DO NOT MODIFY:
- frontend/
- backend/
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- The form must say how the data is used and that it is anonymised
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- At least 10 real submissions imported
- Tests pass

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

# M2 AI extraction


---

## Pydantic extraction schema incl. questions, CTC and location
Labels: extraction

## Goal
Define the exact JSON shape the LLM must return. Everything downstream depends on it.

**Depends on:** none

## Tasks
- [ ] Create `core/schema.py`: Round(name, type enum aptitude|coding|technical|hr|other, topics[str], questions[str], difficulty enum|null)
- [ ] ExtractionResult(is_interview_experience bool, company, role, year int|null, experience_level enum intern|fresher|1-3|3-7|7+|null, rounds[Round], overall_difficulty, outcome selected|rejected|unknown, skills_mentioned[str], ctc_lpa float|null, location str|null, confidence 0-1)
- [ ] Post(post_id, source, url, title, text, published_at) and ExperienceRecord = ExtractionResult + post_id, source, year_source stated|post_date
- [ ] Validators: strip strings, empty string -> null, dedupe lists, ctc_lpa between 0.5 and 200 else null
- [ ] Export `model_json_schema()` helper for the LLM prompt
- [ ] Tests for valid, invalid and edge cases

## Files to touch
- `core/schema.py`
- `tests/core/test_schema.py`

## Do not touch
- `frontend/`
- `backend/`
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`
- Unknown -> null, never default to a guessed value
- This is the ONLY place models are defined

## Done when
- [ ] All tests pass
- [ ] JSON schema prints cleanly

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Pydantic extraction schema incl. questions, CTC and location" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Define the exact JSON shape the LLM must return. Everything downstream depends on it.

TASKS:
1. Create `core/schema.py`: Round(name, type enum aptitude|coding|technical|hr|other, topics[str], questions[str], difficulty enum|null)
2. ExtractionResult(is_interview_experience bool, company, role, year int|null, experience_level enum intern|fresher|1-3|3-7|7+|null, rounds[Round], overall_difficulty, outcome selected|rejected|unknown, skills_mentioned[str], ctc_lpa float|null, location str|null, confidence 0-1)
3. Post(post_id, source, url, title, text, published_at) and ExperienceRecord = ExtractionResult + post_id, source, year_source stated|post_date
4. Validators: strip strings, empty string -> null, dedupe lists, ctc_lpa between 0.5 and 200 else null
5. Export `model_json_schema()` helper for the LLM prompt
6. Tests for valid, invalid and edge cases

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- core/schema.py
- tests/core/test_schema.py

DO NOT MODIFY:
- frontend/
- backend/
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- Unknown -> null, never default to a guessed value
- This is the ONLY place models are defined
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- All tests pass
- JSON schema prints cleanly

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## Company, topic and skill alias maps (YAML)
Labels: extraction

## Goal
Map the many ways people write names (TCS, Tata Consultancy, DP, OOPS) to one canonical name.

**Depends on:** “Pydantic extraction schema”

## Tasks
- [ ] Create config/companies.yaml (start with 60 companies common in Indian placements, each with aliases)
- [ ] Create config/topics.yaml (canonical topic -> category dsa|core|aptitude|design|behavioural|language, aliases)
- [ ] Create config/skills.yaml (canonical skill -> aliases)
- [ ] Create `core/aliases.py`: load once, normalise_company/topic/skill(text) -> canonical or original, whole-word case-insensitive match
- [ ] Tests for aliases and for 'Java' not matching 'JavaScript'

## Files to touch
- `config/companies.yaml`
- `config/topics.yaml`
- `config/skills.yaml`
- `core/aliases.py`
- `tests/core/test_aliases.py`

## Do not touch
- `frontend/`
- `backend/`
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`

## Done when
- [ ] Tests pass
- [ ] Later: < 5% of topic mentions unmapped after extraction

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Company, topic and skill alias maps (YAML)" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Map the many ways people write names (TCS, Tata Consultancy, DP, OOPS) to one canonical name.

TASKS:
1. Create config/companies.yaml (start with 60 companies common in Indian placements, each with aliases)
2. Create config/topics.yaml (canonical topic -> category dsa|core|aptitude|design|behavioural|language, aliases)
3. Create config/skills.yaml (canonical skill -> aliases)
4. Create `core/aliases.py`: load once, normalise_company/topic/skill(text) -> canonical or original, whole-word case-insensitive match
5. Tests for aliases and for 'Java' not matching 'JavaScript'

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- config/companies.yaml
- config/topics.yaml
- config/skills.yaml
- core/aliases.py
- tests/core/test_aliases.py

DO NOT MODIFY:
- frontend/
- backend/
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- (see CLAUDE.md)
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- Tests pass
- Later: < 5% of topic mentions unmapped after extraction

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## LLM client interface + Gemini and Groq implementations
Labels: extraction

## Goal
One interface so the provider can be swapped without touching the rest of the code.

**Depends on:** none

## Tasks
- [ ] Create `core/llm/base.py`: LLMClient protocol with `complete_json(system, user, schema) -> dict`
- [ ] Create `core/llm/gemini.py` (JSON response mode) and `core/llm/groq.py` (JSON mode)
- [ ] Timeout 60 s, retries with exponential backoff on 429/5xx, simple rate limiter (requests per minute from env)
- [ ] Create `core/llm/__init__.py` with `get_client(provider)` reading GEMINI_API_KEY / GROQ_API_KEY
- [ ] Tests with mocked HTTP; one optional live test skipped unless RUN_LIVE=1

## Files to touch
- `core/llm/base.py`
- `core/llm/gemini.py`
- `core/llm/groq.py`
- `core/llm/__init__.py`
- `tests/core/test_llm.py`
- `backend/requirements.txt`
- `.env.example (rate-limit vars)`

## Do not touch
- `frontend/`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`
- Never log prompts that may contain resume text
- No keys in code or tests

## Done when
- [ ] Mocked tests pass
- [ ] One live call works locally

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "LLM client interface + Gemini and Groq implementations" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: One interface so the provider can be swapped without touching the rest of the code.

TASKS:
1. Create `core/llm/base.py`: LLMClient protocol with `complete_json(system, user, schema) -> dict`
2. Create `core/llm/gemini.py` (JSON response mode) and `core/llm/groq.py` (JSON mode)
3. Timeout 60 s, retries with exponential backoff on 429/5xx, simple rate limiter (requests per minute from env)
4. Create `core/llm/__init__.py` with `get_client(provider)` reading GEMINI_API_KEY / GROQ_API_KEY
5. Tests with mocked HTTP; one optional live test skipped unless RUN_LIVE=1

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- core/llm/base.py
- core/llm/gemini.py
- core/llm/groq.py
- core/llm/__init__.py
- tests/core/test_llm.py
- backend/requirements.txt
- .env.example (rate-limit vars)

DO NOT MODIFY:
- frontend/
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- Never log prompts that may contain resume text
- No keys in code or tests
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- Mocked tests pass
- One live call works locally

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## Extraction prompt + validation + retry on invalid JSON
Labels: extraction

## Goal
Turn one post into a validated ExperienceRecord reliably.

**Depends on:** “Pydantic extraction schema”, “Company, topic and skill alias maps”, “LLM client interface”

## Tasks
- [ ] Create `pipeline/prompts.py` with the system prompt: rules (unknown -> null, never guess, use canonical names list, questions as short summaries, ctc only if stated)
- [ ] Create `pipeline/extract.py` function `extract_one(post, client) -> ExperienceRecord | None`
- [ ] Validate with core.schema; on validation error retry once with the error message; then log to failures
- [ ] Normalise names with core.aliases after the LLM call
- [ ] year: if null, use published_at year and set year_source='post_date'
- [ ] Run on 20 sample posts and save outputs to data/samples/extracted_sample.jsonl

## Files to touch
- `pipeline/prompts.py`
- `pipeline/extract.py`
- `tests/pipeline/test_extract.py`
- `data/samples/extracted_sample.jsonl`

## Do not touch
- `frontend/`
- `backend/`
- `core/schema.py (open a separate issue if a field is missing)`
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`

## Done when
- [ ] 20 sample posts extract to valid records
- [ ] Tests (mocked LLM) pass

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Extraction prompt + validation + retry on invalid JSON" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Turn one post into a validated ExperienceRecord reliably.

TASKS:
1. Create `pipeline/prompts.py` with the system prompt: rules (unknown -> null, never guess, use canonical names list, questions as short summaries, ctc only if stated)
2. Create `pipeline/extract.py` function `extract_one(post, client) -> ExperienceRecord | None`
3. Validate with core.schema; on validation error retry once with the error message; then log to failures
4. Normalise names with core.aliases after the LLM call
5. year: if null, use published_at year and set year_source='post_date'
6. Run on 20 sample posts and save outputs to data/samples/extracted_sample.jsonl

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- pipeline/prompts.py
- pipeline/extract.py
- tests/pipeline/test_extract.py
- data/samples/extracted_sample.jsonl

DO NOT MODIFY:
- frontend/
- backend/
- core/schema.py (open a separate issue if a field is missing)
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- (see CLAUDE.md)
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- 20 sample posts extract to valid records
- Tests (mocked LLM) pass

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## Batch extraction with cache and failure log
Labels: extraction

## Goal
Process all ~5000 posts within free-tier limits without paying twice for the same post.

**Depends on:** “Extraction prompt + validation”

## Tasks
- [ ] Add CLI to `pipeline/extract.py`: --in data/clean/posts_anon.jsonl --out data/extracted/records.jsonl
- [ ] Cache: skip post_ids already in the output file (resume after a stop)
- [ ] Failures to data/extracted/failures.jsonl with reason
- [ ] Progress log every 50 posts with ETA; respect rate limits
- [ ] Final summary: success rate, % not interview experience

## Files to touch
- `pipeline/extract.py`
- `tests/pipeline/test_extract_batch.py`

## Do not touch
- `frontend/`
- `backend/`
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`

## Done when
- [ ] All clean posts processed
- [ ] Success rate posted in this issue

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Batch extraction with cache and failure log" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Process all ~5000 posts within free-tier limits without paying twice for the same post.

TASKS:
1. Add CLI to `pipeline/extract.py`: --in data/clean/posts_anon.jsonl --out data/extracted/records.jsonl
2. Cache: skip post_ids already in the output file (resume after a stop)
3. Failures to data/extracted/failures.jsonl with reason
4. Progress log every 50 posts with ETA; respect rate limits
5. Final summary: success rate, % not interview experience

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- pipeline/extract.py
- tests/pipeline/test_extract_batch.py

DO NOT MODIFY:
- frontend/
- backend/
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- (see CLAUDE.md)
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- All clean posts processed
- Success rate posted in this issue

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## Hand-label 50 real posts (before seeing LLM output)
Labels: evaluation

## Goal
Create the answer key that measures extraction accuracy honestly.

**Depends on:** “Pipeline: anonymise”

## Tasks
- [ ] Create `evaluation/sample_for_labelling.py`: randomly pick 50 post_ids (fixed seed), stratified across companies
- [ ] Write `evaluation/labelled/label_template.jsonl` with empty ExtractionResult per post
- [ ] Label manually following docs/labelling-guide.md (write the guide first: what counts as a topic, question, difficulty)
- [ ] Save as `evaluation/labelled/real_gold_50.jsonl`

## Files to touch
- `evaluation/sample_for_labelling.py`
- `evaluation/labelled/`
- `docs/labelling-guide.md`

## Do not touch
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`
- Do not open the LLM output for these posts until labelling is finished

## Done when
- [ ] 50 labelled posts committed
- [ ] Guide committed

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Hand-label 50 real posts (before seeing LLM output)" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Create the answer key that measures extraction accuracy honestly.

TASKS:
1. Create `evaluation/sample_for_labelling.py`: randomly pick 50 post_ids (fixed seed), stratified across companies
2. Write `evaluation/labelled/label_template.jsonl` with empty ExtractionResult per post
3. Label manually following docs/labelling-guide.md (write the guide first: what counts as a topic, question, difficulty)
4. Save as `evaluation/labelled/real_gold_50.jsonl`

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- evaluation/sample_for_labelling.py
- evaluation/labelled/
- docs/labelling-guide.md

DO NOT MODIFY:
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- Do not open the LLM output for these posts until labelling is finished
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- 50 labelled posts committed
- Guide committed

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## Evaluate extraction: rule baseline vs LLM, per field
Labels: evaluation

## Goal
Prove that the LLM is needed, with numbers.

**Depends on:** “Hand-label 50 real posts”, “Batch extraction”

## Tasks
- [ ] Create `evaluation/rule_baseline.py` (keyword + regex extraction, no AI)
- [ ] Create `evaluation/score_extraction.py`: per-field accuracy, topic/skill/question precision-recall-F1, overall field-level score
- [ ] Run both on real_gold_50 and write `docs/evaluation.md` section 'Extraction' with a table and 3 example errors each
- [ ] Tests for the scorer

## Files to touch
- `evaluation/rule_baseline.py`
- `evaluation/score_extraction.py`
- `tests/evaluation/test_score.py`
- `docs/evaluation.md`

## Do not touch
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`
- Report the real numbers even if they miss the target

## Done when
- [ ] Table in docs/evaluation.md
- [ ] LLM target >= 85% field-level (report honestly if lower)

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Evaluate extraction: rule baseline vs LLM, per field" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Prove that the LLM is needed, with numbers.

TASKS:
1. Create `evaluation/rule_baseline.py` (keyword + regex extraction, no AI)
2. Create `evaluation/score_extraction.py`: per-field accuracy, topic/skill/question precision-recall-F1, overall field-level score
3. Run both on real_gold_50 and write `docs/evaluation.md` section 'Extraction' with a table and 3 example errors each
4. Tests for the scorer

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- evaluation/rule_baseline.py
- evaluation/score_extraction.py
- tests/evaluation/test_score.py
- docs/evaluation.md

DO NOT MODIFY:
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- Report the real numbers even if they miss the target
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- Table in docs/evaluation.md
- LLM target >= 85% field-level (report honestly if lower)

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

# M3 Backend API


---

## Database schema + loader for posts, rounds, topics, questions
Labels: backend

## Goal
Store extracted records in SQLite in a shape that makes dashboard queries simple.

**Depends on:** “Batch extraction”

## Tasks
- [ ] Create `core/db.py`: tables posts, experiences, rounds, round_topics, round_questions, skills, company_profiles; indexes on company, year, experience_level
- [ ] Create `pipeline/load_db.py` CLI: --in data/extracted/records.jsonl --db data/placement.db (rebuild from scratch each run)
- [ ] Store only snippet (first 200 chars) + url + title + date for posts, not full text
- [ ] Create `pipeline/profiles.py`: per company topic frequencies, avg rounds, difficulty, CTC median, top locations; only companies with >= 8 posts are 'visible'
- [ ] Tests with the extracted sample

## Files to touch
- `core/db.py`
- `pipeline/load_db.py`
- `pipeline/profiles.py`
- `tests/pipeline/test_load_db.py`

## Do not touch
- `frontend/`
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`

## Done when
- [ ] DB builds from records.jsonl
- [ ] Profiles exist for visible companies
- [ ] Tests pass

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Database schema + loader for posts, rounds, topics, questions" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Store extracted records in SQLite in a shape that makes dashboard queries simple.

TASKS:
1. Create `core/db.py`: tables posts, experiences, rounds, round_topics, round_questions, skills, company_profiles; indexes on company, year, experience_level
2. Create `pipeline/load_db.py` CLI: --in data/extracted/records.jsonl --db data/placement.db (rebuild from scratch each run)
3. Store only snippet (first 200 chars) + url + title + date for posts, not full text
4. Create `pipeline/profiles.py`: per company topic frequencies, avg rounds, difficulty, CTC median, top locations; only companies with >= 8 posts are 'visible'
5. Tests with the extracted sample

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- core/db.py
- pipeline/load_db.py
- pipeline/profiles.py
- tests/pipeline/test_load_db.py

DO NOT MODIFY:
- frontend/
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- (see CLAUDE.md)
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- DB builds from records.jsonl
- Profiles exist for visible companies
- Tests pass

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## API: GET /companies and GET /stats/overview
Labels: backend

## Goal
Endpoints for the Explore page.

**Depends on:** “Database schema + loader”

## Tasks
- [ ] Create `backend/app/main.py` (FastAPI app, CORS for NEXT_PUBLIC site URL, /health)
- [ ] Create `backend/app/routers/companies.py`: GET /companies?q= -> [{id, name, posts}] (visible only)
- [ ] Create `backend/app/routers/stats.py`: GET /stats/overview -> totals, date range, top companies, top topics, DSA vs core split
- [ ] Response models in the router files (import data models from core.schema where possible)
- [ ] Tests with FastAPI TestClient on a small test DB

## Files to touch
- `backend/app/main.py`
- `backend/app/routers/companies.py`
- `backend/app/routers/stats.py`
- `backend/app/deps.py`
- `tests/backend/test_companies.py`

## Do not touch
- `frontend/`
- `pipeline/`
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`
- Read-only DB access
- No full post text in any response

## Done when
- [ ] /docs lists endpoints
- [ ] Tests pass

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "API: GET /companies and GET /stats/overview" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Endpoints for the Explore page.

TASKS:
1. Create `backend/app/main.py` (FastAPI app, CORS for NEXT_PUBLIC site URL, /health)
2. Create `backend/app/routers/companies.py`: GET /companies?q= -> [{id, name, posts}] (visible only)
3. Create `backend/app/routers/stats.py`: GET /stats/overview -> totals, date range, top companies, top topics, DSA vs core split
4. Response models in the router files (import data models from core.schema where possible)
5. Tests with FastAPI TestClient on a small test DB

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- backend/app/main.py
- backend/app/routers/companies.py
- backend/app/routers/stats.py
- backend/app/deps.py
- tests/backend/test_companies.py

DO NOT MODIFY:
- frontend/
- pipeline/
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- Read-only DB access
- No full post text in any response
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- /docs lists endpoints
- Tests pass

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## API: GET /companies/{id} with filters
Labels: backend

## Goal
Everything the Company page needs in one call.

**Depends on:** “API: GET /companies and GET /stats/overview”

## Tasks
- [ ] Add GET /companies/{id}?level=&year=&role= to routers/companies.py
- [ ] Return: summary (posts, avg rounds, usual difficulty, selection rate, CTC range, top locations), round pattern + share, topics with share, questions grouped by topic (top 10 topics, max 8 questions each, de-duplicated), trend by year, posts list (title, date, level, ctc, outcome, snippet, url) paginated
- [ ] 404 for unknown or not-visible companies
- [ ] Tests for 3 companies and each filter

## Files to touch
- `backend/app/routers/companies.py`
- `backend/app/services/company_queries.py`
- `tests/backend/test_company_detail.py`

## Do not touch
- `frontend/`
- `pipeline/`
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`
- Selection rate response includes a bias note field

## Done when
- [ ] Tested for 3 companies
- [ ] Response < 300 ms on the full DB

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "API: GET /companies/{id} with filters" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Everything the Company page needs in one call.

TASKS:
1. Add GET /companies/{id}?level=&year=&role= to routers/companies.py
2. Return: summary (posts, avg rounds, usual difficulty, selection rate, CTC range, top locations), round pattern + share, topics with share, questions grouped by topic (top 10 topics, max 8 questions each, de-duplicated), trend by year, posts list (title, date, level, ctc, outcome, snippet, url) paginated
3. 404 for unknown or not-visible companies
4. Tests for 3 companies and each filter

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- backend/app/routers/companies.py
- backend/app/services/company_queries.py
- tests/backend/test_company_detail.py

DO NOT MODIFY:
- frontend/
- pipeline/
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- Selection rate response includes a bias note field
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- Tested for 3 companies
- Response < 300 ms on the full DB

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

# M4 Website: explore


---

## Next.js app shell + design tokens
Labels: frontend

## Goal
Set up the website with the agreed professional look so every page shares it.

**Depends on:** “Set up monorepo structure”

## Tasks
- [ ] Scaffold Next.js (App Router, TypeScript strict, Tailwind, ESLint) in frontend/
- [ ] Tailwind theme: colours, IBM Plex Sans/Mono via next/font, radius 8px (see CLAUDE.md design rules)
- [ ] Components in frontend/components/ui: Button, Chip, Card, Table, Select, StatRow, PageHeader
- [ ] Header nav: Explore, Companies, Resume Analyzer, Resume Tailor, About
- [ ] `frontend/lib/api.ts`: typed fetch helpers using NEXT_PUBLIC_API_URL
- [ ] Match the mockup canvas look

## Files to touch
- `frontend/ (new app)`

## Do not touch
- `core/`
- `pipeline/`
- `backend/`
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`
- No component libraries with their own theme (no MUI/Chakra); plain Tailwind
- No dark mode, gradients or emoji

## Done when
- [ ] `npm run build` passes
- [ ] Shell visually matches the mockups

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Next.js app shell + design tokens" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Set up the website with the agreed professional look so every page shares it.

TASKS:
1. Scaffold Next.js (App Router, TypeScript strict, Tailwind, ESLint) in frontend/
2. Tailwind theme: colours, IBM Plex Sans/Mono via next/font, radius 8px (see CLAUDE.md design rules)
3. Components in frontend/components/ui: Button, Chip, Card, Table, Select, StatRow, PageHeader
4. Header nav: Explore, Companies, Resume Analyzer, Resume Tailor, About
5. `frontend/lib/api.ts`: typed fetch helpers using NEXT_PUBLIC_API_URL
6. Match the mockup canvas look

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- frontend/ (new app)

DO NOT MODIFY:
- core/
- pipeline/
- backend/
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- No component libraries with their own theme (no MUI/Chakra); plain Tailwind
- No dark mode, gradients or emoji
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- `npm run build` passes
- Shell visually matches the mockups

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## Explore page: company search + overview charts
Labels: frontend

## Goal
The home page: find a company fast and see the big picture.

**Depends on:** “Next.js app shell”, “API: GET /companies and GET /stats/overview”

## Tasks
- [ ] `frontend/app/page.tsx`: headline numbers, company search with autocomplete (GET /companies?q=)
- [ ] Charts with Recharts: top companies (bar), top topics (bar), DSA vs core (stacked bar); single-hue, direct labels
- [ ] Filters: experience level, year
- [ ] Loading and empty states

## Files to touch
- `frontend/app/page.tsx`
- `frontend/components/explore/*`
- `frontend/lib/api.ts (add functions only)`

## Do not touch
- `core/`
- `pipeline/`
- `backend/`
- `frontend/components/ui/* (use, do not restyle)`
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`

## Done when
- [ ] Search navigates to the company page
- [ ] Works on a phone width

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Explore page: company search + overview charts" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: The home page: find a company fast and see the big picture.

TASKS:
1. `frontend/app/page.tsx`: headline numbers, company search with autocomplete (GET /companies?q=)
2. Charts with Recharts: top companies (bar), top topics (bar), DSA vs core (stacked bar); single-hue, direct labels
3. Filters: experience level, year
4. Loading and empty states

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- frontend/app/page.tsx
- frontend/components/explore/*
- frontend/lib/api.ts (add functions only)

DO NOT MODIFY:
- core/
- pipeline/
- backend/
- frontend/components/ui/* (use, do not restyle)
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- (see CLAUDE.md)
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- Search navigates to the company page
- Works on a phone width

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## Company page (per mockup)
Labels: frontend

## Goal
The main page of the product.

**Depends on:** “Next.js app shell”, “API: GET /companies/{id}”

## Tasks
- [ ] `frontend/app/companies/[id]/page.tsx` following the Company page mockup
- [ ] Filters (level pills, year, role) update the URL query and refetch
- [ ] Stats row, round-pattern flow, topic bars, questions grouped by topic (expandable), posts table with 'Read on GFG' (opens source in new tab)
- [ ] Bias note under outcome numbers; 'Check my resume for <company>' button -> /analyzer?company=<id>

## Files to touch
- `frontend/app/companies/[id]/page.tsx`
- `frontend/components/company/*`
- `frontend/lib/api.ts (add functions only)`

## Do not touch
- `core/`
- `pipeline/`
- `backend/`
- `frontend/components/ui/*`
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`
- Show only snippet + link, never full post text

## Done when
- [ ] Works for any visible company
- [ ] Matches mockup
- [ ] Phone width OK

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Company page (per mockup)" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: The main page of the product.

TASKS:
1. `frontend/app/companies/[id]/page.tsx` following the Company page mockup
2. Filters (level pills, year, role) update the URL query and refetch
3. Stats row, round-pattern flow, topic bars, questions grouped by topic (expandable), posts table with 'Read on GFG' (opens source in new tab)
4. Bias note under outcome numbers; 'Check my resume for <company>' button -> /analyzer?company=<id>

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- frontend/app/companies/[id]/page.tsx
- frontend/components/company/*
- frontend/lib/api.ts (add functions only)

DO NOT MODIFY:
- core/
- pipeline/
- backend/
- frontend/components/ui/*
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- Show only snippet + link, never full post text
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- Works for any visible company
- Matches mockup
- Phone width OK

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## About / Methodology page
Labels: frontend, docs

## Goal
Explain data, AI, accuracy, limitations and privacy in plain language.

**Depends on:** “Next.js app shell”

## Tasks
- [ ] `frontend/app/about/page.tsx` with sections: Data source, How AI is used, Accuracy (numbers from docs/evaluation.md), Limitations, Privacy
- [ ] Numbers are copied from docs/evaluation.md; leave [TBD] where not measured yet

## Files to touch
- `frontend/app/about/page.tsx`

## Do not touch
- `core/`
- `pipeline/`
- `backend/`
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`
- No invented numbers

## Done when
- [ ] Page live with real numbers

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "About / Methodology page" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Explain data, AI, accuracy, limitations and privacy in plain language.

TASKS:
1. `frontend/app/about/page.tsx` with sections: Data source, How AI is used, Accuracy (numbers from docs/evaluation.md), Limitations, Privacy
2. Numbers are copied from docs/evaluation.md; leave [TBD] where not measured yet

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- frontend/app/about/page.tsx

DO NOT MODIFY:
- core/
- pipeline/
- backend/
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- No invented numbers
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- Page live with real numbers

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

# M5 Resume analyzer


---

## Resume parsing (PDF/DOCX) into sections
Labels: matching

## Goal
Read an uploaded resume into structured sections.

**Depends on:** none

## Tasks
- [ ] Create `backend/app/services/resume_parser.py`: parse(bytes, filename) -> ResumeDoc(contact, summary, skills[], experience[], projects[], education[], raw_text)
- [ ] PDF via pdfplumber, DOCX via python-docx; heading detection for common section names
- [ ] Scanned PDF (no text) raises a clear error
- [ ] Tests with 3 sample resumes in tests/fixtures (fake people)

## Files to touch
- `backend/app/services/resume_parser.py`
- `tests/backend/test_resume_parser.py`
- `tests/fixtures/`
- `backend/requirements.txt`

## Do not touch
- `frontend/ (unless listed)`
- `pipeline/`
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`
- Work on bytes in memory; never save the upload to disk

## Done when
- [ ] Sample resumes parse correctly
- [ ] Tests pass

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Resume parsing (PDF/DOCX) into sections" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Read an uploaded resume into structured sections.

TASKS:
1. Create `backend/app/services/resume_parser.py`: parse(bytes, filename) -> ResumeDoc(contact, summary, skills[], experience[], projects[], education[], raw_text)
2. PDF via pdfplumber, DOCX via python-docx; heading detection for common section names
3. Scanned PDF (no text) raises a clear error
4. Tests with 3 sample resumes in tests/fixtures (fake people)

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- backend/app/services/resume_parser.py
- tests/backend/test_resume_parser.py
- tests/fixtures/
- backend/requirements.txt

DO NOT MODIFY:
- frontend/ (unless listed)
- pipeline/
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- Work on bytes in memory; never save the upload to disk
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- Sample resumes parse correctly
- Tests pass

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## Remove personal details before LLM calls; keep resumes in memory only
Labels: matching

## Goal
Privacy guarantee for every resume feature.

**Depends on:** “Resume parsing”, “Pipeline: anonymise”

## Tasks
- [ ] Add `redact_resume(doc) -> (redacted_doc, mapping)` in backend/app/services/privacy.py using core/pii.py
- [ ] Add `restore(text, mapping)` to put contact details back after the AI step (used by export)
- [ ] Middleware/logging filter so request bodies of /resume/* and /tailor/* are never logged
- [ ] Tests: redacted text has no name/email/phone/links; nothing written to disk (tmp_path stays empty)

## Files to touch
- `backend/app/services/privacy.py`
- `backend/app/main.py (logging filter only)`
- `tests/backend/test_privacy.py`

## Do not touch
- `frontend/ (unless listed)`
- `pipeline/`
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`

## Done when
- [ ] Tests pass

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Remove personal details before LLM calls; keep resumes in memory only" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Privacy guarantee for every resume feature.

TASKS:
1. Add `redact_resume(doc) -> (redacted_doc, mapping)` in backend/app/services/privacy.py using core/pii.py
2. Add `restore(text, mapping)` to put contact details back after the AI step (used by export)
3. Middleware/logging filter so request bodies of /resume/* and /tailor/* are never logged
4. Tests: redacted text has no name/email/phone/links; nothing written to disk (tmp_path stays empty)

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- backend/app/services/privacy.py
- backend/app/main.py (logging filter only)
- tests/backend/test_privacy.py

DO NOT MODIFY:
- frontend/ (unless listed)
- pipeline/
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- (see CLAUDE.md)
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- Tests pass

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## Embeddings + precomputed company vectors
Labels: matching

## Goal
Semantic matching so 'built REST APIs' matches 'backend development'.

**Depends on:** “Database schema + loader”

## Tasks
- [ ] Create `backend/app/services/embeddings.py`: load all-MiniLM-L6-v2 once (sentence-transformers), embed(list[str]) -> np.ndarray
- [ ] Add `pipeline/profiles.py` step to save company skill/topic vectors to data/company_vectors.npz
- [ ] Fallback hashing embedder when the model is unavailable (tests use this)

## Files to touch
- `backend/app/services/embeddings.py`
- `pipeline/profiles.py`
- `tests/backend/test_embeddings.py`
- `backend/requirements.txt`

## Do not touch
- `frontend/ (unless listed)`
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`

## Done when
- [ ] Resume embeds in < 2 s on CPU
- [ ] Tests pass offline

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Embeddings + precomputed company vectors" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Semantic matching so 'built REST APIs' matches 'backend development'.

TASKS:
1. Create `backend/app/services/embeddings.py`: load all-MiniLM-L6-v2 once (sentence-transformers), embed(list[str]) -> np.ndarray
2. Add `pipeline/profiles.py` step to save company skill/topic vectors to data/company_vectors.npz
3. Fallback hashing embedder when the model is unavailable (tests use this)

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- backend/app/services/embeddings.py
- pipeline/profiles.py
- tests/backend/test_embeddings.py
- backend/requirements.txt

DO NOT MODIFY:
- frontend/ (unless listed)
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- (see CLAUDE.md)
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- Resume embeds in < 2 s on CPU
- Tests pass offline

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## Resume-fit and interview-readiness scores (explainable)
Labels: matching

## Goal
Turn matching into numbers a student can understand.

**Depends on:** “Embeddings”, “Remove personal details”

## Tasks
- [ ] Create `backend/app/services/scoring.py`
- [ ] Fit = 0.6 x normalised cosine (min-max over companies) + 0.4 x weighted skill coverage; return matched and missing with weights
- [ ] Readiness = sum(topic weight x self_rating/5) over company core topics
- [ ] Keyword baseline function for evaluation (same output shape)
- [ ] Router `backend/app/routers/resume.py`: POST /resume/analyze (multipart file + company_id + level + optional posting + ratings)
- [ ] Tests with fixtures

## Files to touch
- `backend/app/services/scoring.py`
- `backend/app/routers/resume.py`
- `tests/backend/test_scoring.py`

## Do not touch
- `frontend/ (unless listed)`
- `pipeline/`
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`
- Weights live in one constants block and are documented in docs/decisions.md

## Done when
- [ ] API returns both scores with explanation lists
- [ ] Tests pass

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Resume-fit and interview-readiness scores (explainable)" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Turn matching into numbers a student can understand.

TASKS:
1. Create `backend/app/services/scoring.py`
2. Fit = 0.6 x normalised cosine (min-max over companies) + 0.4 x weighted skill coverage; return matched and missing with weights
3. Readiness = sum(topic weight x self_rating/5) over company core topics
4. Keyword baseline function for evaluation (same output shape)
5. Router `backend/app/routers/resume.py`: POST /resume/analyze (multipart file + company_id + level + optional posting + ratings)
6. Tests with fixtures

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- backend/app/services/scoring.py
- backend/app/routers/resume.py
- tests/backend/test_scoring.py

DO NOT MODIFY:
- frontend/ (unless listed)
- pipeline/
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- Weights live in one constants block and are documented in docs/decisions.md
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- API returns both scores with explanation lists
- Tests pass

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## Week-wise prep plan
Labels: matching

## Goal
A concrete plan ordered by what matters most for the chosen company.

**Depends on:** “Resume-fit and interview-readiness scores”

## Tasks
- [ ] Create `backend/app/services/prep_plan.py`: priority = topic frequency x (5 - self_rating); group into weeks (default 4)
- [ ] Each week: topics, 3-5 sample questions from that company's questions, suggested hours
- [ ] Add to /resume/analyze response; add GET-able text/markdown download

## Files to touch
- `backend/app/services/prep_plan.py`
- `backend/app/routers/resume.py`
- `tests/backend/test_prep_plan.py`

## Do not touch
- `frontend/ (unless listed)`
- `pipeline/`
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`
- Questions only from our data, never generated

## Done when
- [ ] Plan generated for 3 test cases

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Week-wise prep plan" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: A concrete plan ordered by what matters most for the chosen company.

TASKS:
1. Create `backend/app/services/prep_plan.py`: priority = topic frequency x (5 - self_rating); group into weeks (default 4)
2. Each week: topics, 3-5 sample questions from that company's questions, suggested hours
3. Add to /resume/analyze response; add GET-able text/markdown download

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- backend/app/services/prep_plan.py
- backend/app/routers/resume.py
- tests/backend/test_prep_plan.py

DO NOT MODIFY:
- frontend/ (unless listed)
- pipeline/
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- Questions only from our data, never generated
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- Plan generated for 3 test cases

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## Resume Analyzer page
Labels: frontend

## Goal
UI for uploading a resume and seeing scores, gaps and the plan.

**Depends on:** “Resume-fit and interview-readiness scores”, “Next.js app shell”

## Tasks
- [ ] `frontend/app/analyzer/page.tsx`: upload, company select (prefilled from ?company=), level, optional posting, 1-5 rating sliders for core topics
- [ ] Results: two scores with 'why' lists, matched/missing, prep plan with download
- [ ] Button 'Tailor to a job posting' -> /tailor (carry posting text in state, not the URL)
- [ ] Notice: 'Your resume is processed in memory and not stored'

## Files to touch
- `frontend/app/analyzer/page.tsx`
- `frontend/components/analyzer/*`
- `frontend/lib/api.ts (add functions only)`

## Do not touch
- `core/`
- `pipeline/`
- `backend/`
- `frontend/components/ui/*`
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`
- Never store the resume in localStorage

## Done when
- [ ] End-to-end flow works

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Resume Analyzer page" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: UI for uploading a resume and seeing scores, gaps and the plan.

TASKS:
1. `frontend/app/analyzer/page.tsx`: upload, company select (prefilled from ?company=), level, optional posting, 1-5 rating sliders for core topics
2. Results: two scores with 'why' lists, matched/missing, prep plan with download
3. Button 'Tailor to a job posting' -> /tailor (carry posting text in state, not the URL)
4. Notice: 'Your resume is processed in memory and not stored'

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- frontend/app/analyzer/page.tsx
- frontend/components/analyzer/*
- frontend/lib/api.ts (add functions only)

DO NOT MODIFY:
- core/
- pipeline/
- backend/
- frontend/components/ui/*
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- Never store the resume in localStorage
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- End-to-end flow works

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## Evaluate matching: keyword vs embedding
Labels: evaluation

## Goal
Show with numbers that embeddings beat keywords.

**Depends on:** “Resume-fit and interview-readiness scores”

## Tasks
- [ ] Create `evaluation/matching_pairs.jsonl`: ~100 (resume phrase, requirement, match yes/no) pairs, labelled by hand
- [ ] Create `evaluation/eval_matching.py`: precision/recall/F1 for keyword baseline and embeddings at the chosen threshold
- [ ] Add 'Matching' section to docs/evaluation.md

## Files to touch
- `evaluation/matching_pairs.jsonl`
- `evaluation/eval_matching.py`
- `docs/evaluation.md`

## Do not touch
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`

## Done when
- [ ] Table in docs/evaluation.md

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Evaluate matching: keyword vs embedding" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Show with numbers that embeddings beat keywords.

TASKS:
1. Create `evaluation/matching_pairs.jsonl`: ~100 (resume phrase, requirement, match yes/no) pairs, labelled by hand
2. Create `evaluation/eval_matching.py`: precision/recall/F1 for keyword baseline and embeddings at the chosen threshold
3. Add 'Matching' section to docs/evaluation.md

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- evaluation/matching_pairs.jsonl
- evaluation/eval_matching.py
- docs/evaluation.md

DO NOT MODIFY:
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- (see CLAUDE.md)
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- Table in docs/evaluation.md

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

# M6 Resume tailor (ATS)


---

## Job-posting keyword extraction
Labels: tailoring

## Goal
Understand what the job posting asks for.

**Depends on:** “LLM client interface”, “Resume parsing”

## Tasks
- [ ] Create `backend/app/services/jd_keywords.py`: extract(posting_text) -> {must_have[], nice_to_have[], tools[], responsibilities[]}
- [ ] LLM (Groq) with JSON output + core.aliases normalisation; keyword fallback if the LLM fails
- [ ] Compare with resume: each keyword marked present (exact or synonym) or missing

## Files to touch
- `backend/app/services/jd_keywords.py`
- `tests/backend/test_jd_keywords.py`

## Do not touch
- `frontend/ (unless listed)`
- `pipeline/`
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`

## Done when
- [ ] Correct categories on 5 sample postings (tests/fixtures/postings/)

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Job-posting keyword extraction" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Understand what the job posting asks for.

TASKS:
1. Create `backend/app/services/jd_keywords.py`: extract(posting_text) -> {must_have[], nice_to_have[], tools[], responsibilities[]}
2. LLM (Groq) with JSON output + core.aliases normalisation; keyword fallback if the LLM fails
3. Compare with resume: each keyword marked present (exact or synonym) or missing

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- backend/app/services/jd_keywords.py
- tests/backend/test_jd_keywords.py

DO NOT MODIFY:
- frontend/ (unless listed)
- pipeline/
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- (see CLAUDE.md)
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- Correct categories on 5 sample postings (tests/fixtures/postings/)

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## ATS format checks + estimated ATS score
Labels: tailoring

## Goal
Tell the student what in their resume trips up ATS software.

**Depends on:** “Job-posting keyword extraction”

## Tasks
- [ ] Create `backend/app/services/ats_checks.py`: single column, standard headings, no tables/images, selectable text, contact present, action verbs at bullet start, % bullets with numbers, length
- [ ] Score = 0.7 x keyword coverage + 0.3 x checks passed (documented in docs/decisions.md)
- [ ] Return each check with pass/fix and a one-line tip

## Files to touch
- `backend/app/services/ats_checks.py`
- `tests/backend/test_ats_checks.py`
- `docs/decisions.md`

## Do not touch
- `frontend/ (unless listed)`
- `pipeline/`
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`
- Label the score as our estimate everywhere

## Done when
- [ ] Before/after score computed for fixtures

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "ATS format checks + estimated ATS score" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Tell the student what in their resume trips up ATS software.

TASKS:
1. Create `backend/app/services/ats_checks.py`: single column, standard headings, no tables/images, selectable text, contact present, action verbs at bullet start, % bullets with numbers, length
2. Score = 0.7 x keyword coverage + 0.3 x checks passed (documented in docs/decisions.md)
3. Return each check with pass/fix and a one-line tip

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- backend/app/services/ats_checks.py
- tests/backend/test_ats_checks.py
- docs/decisions.md

DO NOT MODIFY:
- frontend/ (unless listed)
- pipeline/
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- Label the score as our estimate everywhere
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- Before/after score computed for fixtures

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## Tailored rewrite with Groq (reword/reorder only)
Labels: tailoring

## Goal
Rewrite summary, skills order and bullets using the posting's wording, truthfully.

**Depends on:** “Job-posting keyword extraction”, “Remove personal details”

## Tasks
- [ ] Create `backend/app/services/rewrite.py`: input redacted resume + posting keywords + confirmed_extra_keywords; output list of changes {section, before, after, keywords_used}
- [ ] Prompt rules: only reword/reorder; no new skills, tools, employers, projects, dates or numbers; keep each bullet's meaning
- [ ] Every change passes through the guardrail (next issue) before returning
- [ ] Router `backend/app/routers/tailor.py`: POST /tailor/analyze and POST /tailor/rewrite

## Files to touch
- `backend/app/services/rewrite.py`
- `backend/app/routers/tailor.py`
- `tests/backend/test_rewrite.py`

## Do not touch
- `frontend/ (unless listed)`
- `pipeline/`
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`

## Done when
- [ ] Per-change before/after returned for fixtures

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Tailored rewrite with Groq (reword/reorder only)" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Rewrite summary, skills order and bullets using the posting's wording, truthfully.

TASKS:
1. Create `backend/app/services/rewrite.py`: input redacted resume + posting keywords + confirmed_extra_keywords; output list of changes {section, before, after, keywords_used}
2. Prompt rules: only reword/reorder; no new skills, tools, employers, projects, dates or numbers; keep each bullet's meaning
3. Every change passes through the guardrail (next issue) before returning
4. Router `backend/app/routers/tailor.py`: POST /tailor/analyze and POST /tailor/rewrite

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- backend/app/services/rewrite.py
- backend/app/routers/tailor.py
- tests/backend/test_rewrite.py

DO NOT MODIFY:
- frontend/ (unless listed)
- pipeline/
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- (see CLAUDE.md)
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- Per-change before/after returned for fixtures

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## Guardrail: no invented skills, tools, numbers or experience
Labels: tailoring

## Goal
The safety net that makes the tailor feature honest.

**Depends on:** “Tailored rewrite with Groq”

## Tasks
- [ ] Create `backend/app/services/guardrail.py`: check(before, after, resume_text, confirmed_extra) -> ok | flagged(reasons)
- [ ] Flag: any skill/tool (from skills.yaml or posting keywords) in after but not in resume or confirmed_extra; any number in after not in before; new company/project names (capitalised phrases not in resume)
- [ ] Flagged changes are dropped or shown with a warning (configurable)
- [ ] Tests: invented skill flagged, invented number flagged, pure reword passes

## Files to touch
- `backend/app/services/guardrail.py`
- `tests/backend/test_guardrail.py`

## Do not touch
- `frontend/ (unless listed)`
- `pipeline/`
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`
- When unsure, flag; never let an unverified addition through

## Done when
- [ ] All guardrail tests pass

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Guardrail: no invented skills, tools, numbers or experience" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: The safety net that makes the tailor feature honest.

TASKS:
1. Create `backend/app/services/guardrail.py`: check(before, after, resume_text, confirmed_extra) -> ok | flagged(reasons)
2. Flag: any skill/tool (from skills.yaml or posting keywords) in after but not in resume or confirmed_extra; any number in after not in before; new company/project names (capitalised phrases not in resume)
3. Flagged changes are dropped or shown with a warning (configurable)
4. Tests: invented skill flagged, invented number flagged, pure reword passes

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- backend/app/services/guardrail.py
- tests/backend/test_guardrail.py

DO NOT MODIFY:
- frontend/ (unless listed)
- pipeline/
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- When unsure, flag; never let an unverified addition through
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- All guardrail tests pass

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## Export ATS-friendly DOCX and PDF
Labels: tailoring

## Goal
Give the student a clean file to upload to job portals.

**Depends on:** “Guardrail”

## Tasks
- [ ] Create `backend/app/services/export.py`: build single-column DOCX (python-docx) with standard headings; PDF via WeasyPrint from simple HTML
- [ ] Restore personal details with privacy.restore before building
- [ ] Router: POST /tailor/export?format=docx|pdf returns the file as a stream (never saved)
- [ ] Run our own ATS checks on the output in tests

## Files to touch
- `backend/app/services/export.py`
- `backend/app/routers/tailor.py`
- `tests/backend/test_export.py`
- `backend/requirements.txt`

## Do not touch
- `frontend/ (unless listed)`
- `pipeline/`
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`

## Done when
- [ ] Downloaded file opens and passes our ATS checks

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Export ATS-friendly DOCX and PDF" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Give the student a clean file to upload to job portals.

TASKS:
1. Create `backend/app/services/export.py`: build single-column DOCX (python-docx) with standard headings; PDF via WeasyPrint from simple HTML
2. Restore personal details with privacy.restore before building
3. Router: POST /tailor/export?format=docx|pdf returns the file as a stream (never saved)
4. Run our own ATS checks on the output in tests

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- backend/app/services/export.py
- backend/app/routers/tailor.py
- tests/backend/test_export.py
- backend/requirements.txt

DO NOT MODIFY:
- frontend/ (unless listed)
- pipeline/
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- (see CLAUDE.md)
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- Downloaded file opens and passes our ATS checks

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## Resume Tailor page (per mockup)
Labels: frontend

## Goal
UI for the full tailor flow.

**Depends on:** “Export ATS-friendly DOCX and PDF”, “Next.js app shell”

## Tasks
- [ ] `frontend/app/tailor/page.tsx` following the Resume Tailor mockup
- [ ] Steps: paste posting -> review keywords + 'Add only if true' checklist -> review changes (accept/reject each) -> download
- [ ] Before/after ATS score with 'our estimate' note; format checks list
- [ ] Flagged changes shown with a warning and not pre-accepted

## Files to touch
- `frontend/app/tailor/page.tsx`
- `frontend/components/tailor/*`
- `frontend/lib/api.ts (add functions only)`

## Do not touch
- `core/`
- `pipeline/`
- `backend/`
- `frontend/components/ui/*`
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`
- Unticked missing keywords are never sent to the rewrite API

## Done when
- [ ] Full flow works end to end
- [ ] Phone width OK

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Resume Tailor page (per mockup)" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: UI for the full tailor flow.

TASKS:
1. `frontend/app/tailor/page.tsx` following the Resume Tailor mockup
2. Steps: paste posting -> review keywords + 'Add only if true' checklist -> review changes (accept/reject each) -> download
3. Before/after ATS score with 'our estimate' note; format checks list
4. Flagged changes shown with a warning and not pre-accepted

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- frontend/app/tailor/page.tsx
- frontend/components/tailor/*
- frontend/lib/api.ts (add functions only)

DO NOT MODIFY:
- core/
- pipeline/
- backend/
- frontend/components/ui/*
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- Unticked missing keywords are never sent to the rewrite API
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- Full flow works end to end
- Phone width OK

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

# M7 Ship & evaluate


---

## Deploy frontend (Vercel) and backend (Render)
Labels: deploy

## Goal
Put the project online for the demo.

**Depends on:** none

## Tasks
- [ ] Check current free-tier memory limits; if the embedding model does not fit, use the precomputed vectors + a smaller model and note it in docs/decisions.md
- [ ] Backend: Dockerfile or render.yaml, DB file shipped read-only, env vars set in the dashboard
- [ ] Frontend: Vercel project with NEXT_PUBLIC_API_URL
- [ ] Add live URLs to README

## Files to touch
- `backend/Dockerfile or render.yaml`
- `README.md (links)`
- `docs/decisions.md`

## Do not touch
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`
- Keys only in hosting dashboards

## Done when
- [ ] Public URL works end to end

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Deploy frontend (Vercel) and backend (Render)" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Put the project online for the demo.

TASKS:
1. Check current free-tier memory limits; if the embedding model does not fit, use the precomputed vectors + a smaller model and note it in docs/decisions.md
2. Backend: Dockerfile or render.yaml, DB file shipped read-only, env vars set in the dashboard
3. Frontend: Vercel project with NEXT_PUBLIC_API_URL
4. Add live URLs to README

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- backend/Dockerfile or render.yaml
- README.md (links)
- docs/decisions.md

DO NOT MODIFY:
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- Keys only in hosting dashboards
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- Public URL works end to end

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## User test: 10-15 real resumes with consent
Labels: evaluation

## Goal
Real feedback on usefulness.

**Depends on:** none

## Tasks
- [ ] Consent form + short feedback form (usefulness 1-5 for scores, gaps, plan, tailoring)
- [ ] Run sessions; record only ratings and comments, never resumes
- [ ] Add 'User study' section to docs/evaluation.md

## Files to touch
- `docs/evaluation.md`
- `docs/user-study.md`

## Do not touch
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`
- Do not keep any participant's resume

## Done when
- [ ] Ratings summarised

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "User test: 10-15 real resumes with consent" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Real feedback on usefulness.

TASKS:
1. Consent form + short feedback form (usefulness 1-5 for scores, gaps, plan, tailoring)
2. Run sessions; record only ratings and comments, never resumes
3. Add 'User study' section to docs/evaluation.md

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- docs/evaluation.md
- docs/user-study.md

DO NOT MODIFY:
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- Do not keep any participant's resume
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- Ratings summarised

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```

---

## Final report, README polish and presentation
Labels: docs

## Goal
Package everything for the final evaluation.

**Depends on:** none

## Tasks
- [ ] docs/architecture.md with the final diagram
- [ ] Report: problem, objectives, requirements, feasibility, risks, evaluation results, limitations
- [ ] README: screenshots, live link, setup
- [ ] Final presentation slides

## Files to touch
- `docs/`
- `README.md`

## Do not touch
- `.env`
- `data/raw/`
- `CLAUDE.md / AGENTS.md`

## Guardrails
- Follow every rule in `CLAUDE.md` / `AGENTS.md`

## Done when
- [ ] Docs complete and consistent with the code

## Prompt for Claude Code / Antigravity
Copy everything inside the block:

```text
You are working on the GitHub issue "Final report, README polish and presentation" in the placement-intel repository.
First read CLAUDE.md (or AGENTS.md) fully and follow all of its rules.

GOAL: Package everything for the final evaluation.

TASKS:
1. docs/architecture.md with the final diagram
2. Report: problem, objectives, requirements, feasibility, risks, evaluation results, limitations
3. README: screenshots, live link, setup
4. Final presentation slides

YOU MAY CREATE OR MODIFY ONLY THESE FILES:
- docs/
- README.md

DO NOT MODIFY:
- .env
- data/raw/
- CLAUDE.md / AGENTS.md

GUARDRAILS:
- (see CLAUDE.md)
- If you need to change a file outside the allowed list, stop and explain why first.
- Do not invent data, statistics or features that are not asked for.

DONE WHEN:
- Docs complete and consistent with the code

HOW TO WORK:
1. Before writing code, reply with your plan (3-6 bullets) and any assumptions; ask me if anything is ambiguous.
2. Implement the tasks with type hints, comments that explain why, and tests.
3. Run the tests (pytest; for frontend: npm run lint && npm run build) and fix failures.
4. Finish with: files changed, how to run and verify, and anything left undone.
```