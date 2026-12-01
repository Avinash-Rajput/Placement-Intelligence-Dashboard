# Placement Intelligence Dashboard

[![CI](https://github.com/Avinash-Rajput/Placement-Intelligence-Dashboard/actions/workflows/ci.yml/badge.svg)](https://github.com/Avinash-Rajput/Placement-Intelligence-Dashboard/actions/workflows/ci.yml)

Interview experiences from GeeksforGeeks, structured with an LLM into company-wise insights
(rounds, topics, questions asked, CTC), plus a resume analyzer and an honest ATS resume tailor.

- Work is tracked in GitHub Issues (milestones M1–M7). Full plan: [docs/ISSUES.md](docs/ISSUES.md)
- Rules for contributors and AI coding agents: [CLAUDE.md](CLAUDE.md) / [AGENTS.md](AGENTS.md)
- Data is collected by a separate tool (`interview-scraper`), not in this repo.

## The problem

Students preparing for campus placements read dozens of interview-experience blog posts one by one.
The useful parts — how many rounds a company runs, what topics come up, which questions get asked,
what the package looks like — are buried in long prose and never line up across posts.

This project turns those posts into structured, comparable data per company, and then uses it to tell
a student where their own resume stands against a target role.

## Features

- **Company pages** — rounds, topics, frequently asked questions and CTC, aggregated from many posts.
- **Snippets, not reposts** — each source post appears as title, date, a snippet (max 200 chars) and a link.
- **Resume fit score** — upload a resume, get a score against a company or role, plus skill gaps.
- **Prep plan** — the gaps turned into an ordered study list based on what that company actually asks.
- **ATS resume tailor** — rewords and reorders what is already in the resume against a pasted job
  posting. It never adds a skill, tool, employer, project or number that is not already there.
- **Anonymised by design** — names, emails, phone numbers and links are stripped before any LLM call,
  and resumes are processed in memory only (never written to disk, logs or the database).

## Data

Interview-experience posts from the
[GeeksforGeeks interview-experiences category](https://www.geeksforgeeks.org/category/experiences/interview-experiences/),
collected by a separate tool (`interview-scraper`, not in this repo). The current dataset is
**5000 posts** published between 2022-08-12 and 2026-11-18.

Collection follows the site's `robots.txt` (checked before every request; neither `/category/` nor
`/interview-experiences/` is disallowed for `User-agent: *`), with a ~2 s delay and an identifying
User-Agent. No author names are stored, and emails, phone numbers and links are masked at
collection time.

Three things to know before trusting any number from this data:

- **Year skew** — 88% of posts are from 2023–2024 because GFG lists by *recently updated*. Trend
  charts must be normalised, limited to 2023–2024, or labelled as collection coverage.
- **Snippets only** — the site shows a post's title, date, a snippet of at most 200 characters and
  a link to the original. It never reproduces a full post.
- **Selection bias** — people who got selected write more posts, so the data over-represents
  successful outcomes and must never be read as a selection rate.

Full details — robots.txt, crawl settings, what is and is not stored, the privacy chain, the
display policy and all known limitations — are in
**[docs/data-collection.md](docs/data-collection.md)**.

## Architecture

```
  GeeksforGeeks posts
          |
          |  (separate tool: interview-scraper, not in this repo)
          v
  data/raw/  ----------> data/clean/ ----------> data/extracted/ ---------> SQLite
          clean.py          dedup.py                extract.py            load_db.py
          strip HTML     drop duplicates          LLM -> JSON             + profiles.py
                            |                    (core/schema.py)
                            v
                      anonymise.py  (core/pii.py removes names, emails, phones, links)
                      form_import.py (optional: experiences submitted via a form)

  SQLite  ->  backend/app (FastAPI)  ->  frontend (Next.js)
                    routers/   HTTP shape          company pages
                    services/  logic               resume analyser
                                                   resume tailor
                       ^
                       |  resume upload (in memory only, never stored)
                       |
  core/      schema.py  aliases.py  db.py  pii.py  llm/{gemini,groq}.py
  config/    companies.yaml  topics.yaml  skills.yaml   (name normalisation)
  evaluation/  baselines and scorers that measure extraction quality
```

Each pipeline step is a CLI that reads one folder and writes the next, and re-running a step is safe:

```
python -m pipeline.<step> --in <path> --out <path>
```

## Repository layout

```
core/          shared Python used by pipeline and backend
pipeline/      offline batch steps (clean, dedup, anonymise, form_import, extract, load_db, profiles)
backend/app/   FastAPI: main.py, routers/, services/
frontend/      Next.js (App Router) + TypeScript + Tailwind  -- not scaffolded yet
evaluation/    baselines, scorers, labelled data, reports
config/        companies.yaml, topics.yaml, skills.yaml
data/          raw/ clean/ extracted/ are git-ignored; samples/ is committed
docs/          architecture.md, data-collection.md, evaluation.md, decisions.md
tests/         pytest tests, mirroring the Python folders
```

## Setup

Tested on Ubuntu with Python 3.12. Clone the repo, then:

```bash
cp .env.example .env     # fill in the keys you have; .env is git-ignored
```

### Backend

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r backend/requirements.txt

uvicorn backend.app.main:app --reload --port 8000
```

The API then answers on `http://localhost:8000` (docs at `/docs`).
Run `uvicorn` from the repo root so that `core` and `backend` are importable.

### Pipeline

The pipeline uses the same virtualenv and the same `backend/requirements.txt`:

```bash
source .venv/bin/activate
python -m pipeline.clean   --in data/raw     --out data/clean
python -m pipeline.extract --in data/clean   --out data/extracted
python -m pipeline.load_db --in data/extracted --out "$DATABASE_PATH"
```

Put scraped posts in `data/raw/` (git-ignored, written only by `interview-scraper`).
Committed examples live in `data/samples/`. Extraction needs `GEMINI_API_KEY` or `GROQ_API_KEY`.

### Frontend

Not scaffolded yet — it arrives in its own issue. Once it exists:

```bash
cd frontend
npm install
npm run dev        # http://localhost:3000, reads NEXT_PUBLIC_API_URL
```

### Tests

```bash
source .venv/bin/activate
pytest
```

Tests never touch the network: LLM and HTTP calls are mocked.
