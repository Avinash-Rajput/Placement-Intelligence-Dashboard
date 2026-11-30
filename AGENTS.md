# Rules for AI coding agents (Claude Code, Antigravity) and humans

Read this file fully before working on any issue. The issue text adds task-specific rules on top.

## Project in one paragraph
Placement Intelligence: interview-experience posts scraped from GeeksforGeeks (by a SEPARATE tool,
`interview-scraper`, not in this repo) are cleaned, structured by an LLM into JSON, stored in SQLite and
shown on a website (company pages with rounds, topics, questions, CTC). Students upload a resume to get a
fit score, skill gaps and a prep plan, and can tailor the resume to a pasted job posting (ATS-friendly)
without inventing anything.

## Repository layout (do not add new top-level folders)
```
core/          shared Python used by pipeline and backend
  schema.py      Pydantic models (single source of truth for the data shape)
  aliases.py     loads config/*.yaml, normalises company/topic/skill names
  db.py          SQLite connection + table definitions
  pii.py         removes names/emails/phones/links from text
  llm/           base.py (interface), gemini.py, groq.py
pipeline/      offline batch steps: clean.py, dedup.py, anonymise.py, form_import.py, extract.py, load_db.py, profiles.py
backend/app/   FastAPI: main.py, routers/, services/
frontend/      Next.js (App Router) + TypeScript + Tailwind
evaluation/    baselines, scorers, labelled data, reports
config/        companies.yaml, topics.yaml, skills.yaml
data/          raw/ clean/ extracted/ are git-ignored; samples/ is committed (small, anonymised)
docs/          architecture.md, data-collection.md, evaluation.md, decisions.md
tests/         pytest tests, mirroring the Python folders
```

## Global guardrails
1. Only create or modify the files listed under "Files to touch" in the issue. If another file must change, STOP and explain why before changing it.
2. Never edit `.env`, never print or commit API keys. Read keys from environment variables only; add new ones to `.env.example`.
3. Never modify files in `data/raw/`. Pipeline steps read from one folder and write to the next.
4. `core/schema.py` changes only in issues that say so. Every other module imports models from it.
5. Never invent data. Unknown values are `null`. No made-up statistics in code, UI or docs.
6. Resumes are processed in memory only: never write them to disk, logs or the database. Strip personal details before any LLM call.
7. The website never shows full scraped posts: title, date, short snippet (max 200 chars) and a link to the source.
8. Resume rewriting may only reword or reorder content already in the resume. No new skills, tools, employers, projects or numbers.
9. Do not add a dependency without adding it to `backend/requirements.txt` / `pipeline` section or `frontend/package.json` with a pinned version and a one-line reason in the PR.
10. Do not refactor, rename or reformat code outside the issue's scope.

## Code standards
- Python 3.11+, type hints everywhere, `logging` (not print) except in CLI output, docstrings that explain *why*.
- Every pipeline step is a CLI: `python -m pipeline.<step> --in <path> --out <path>`; re-running is safe (idempotent).
- Tests with pytest in `tests/`; no network in tests (mock LLM and HTTP calls).
- Frontend: TypeScript strict, server components by default, API calls only through `frontend/lib/api.ts`.
- Commits: small, message starts with the issue number, e.g. `#12 add extraction prompt`.

## Design rules (frontend)
Light theme only. White background, #F7F7F5 bands, text #1F2328, muted #5B6470, borders #E4E4E0,
one accent #0B6E4F (tint #E8F3EE). Font IBM Plex Sans (IBM Plex Mono for numbers). 8px radius, 1px borders.
No gradients, glows, glassmorphism, emoji, sparkle icons, pie charts or dark/neon themes. Real tables.
Must work at phone width. Follow the mockups: Company page and Resume Tailor page.

## How to work on an issue
1. Read this file and the whole issue.
2. Before coding, reply with your plan (3-6 bullets) and any assumptions. Ask if something is ambiguous.
3. Implement only the tasks listed. Write or update tests.
4. Run `pytest` (and `npm run lint && npm run build` for frontend work). Fix failures.
5. Finish with: files changed, how to run/verify, anything left undone.
