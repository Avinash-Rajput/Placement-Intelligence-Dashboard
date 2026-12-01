# Data collection and ethics

How the interview-experience posts behind this project were collected, what is stored, what is
removed, and what the website is allowed to show. Written so that an evaluator can check our
claims without reading the scraper.

Collection is done by a **separate tool**, `interview-scraper` (`scrape_gfg.py`), which is not part
of this repository. This repo only consumes its output. Every statement below about the crawler was
read off that script; statements we could not verify are marked **(to confirm)**.

---

## 1. Source

| | |
|---|---|
| Site | GeeksforGeeks |
| Category | https://www.geeksforgeeks.org/category/experiences/interview-experiences/ |
| Listing pages | `/category/experiences/interview-experiences/page/{n}/?type=recent` |
| Article URLs | `/interview-experiences/<slug>/` |
| Catalogue size | ~14.7K posts across 978 listing pages, per the scraper's own note, checked Nov 2026 (to confirm — not re-counted since) |
| Collected | 5000 posts |

Posts are written by students and professionals describing their own interview rounds. We collect
the article text only — not comments, not author profiles.

## 2. What robots.txt allows

`https://www.geeksforgeeks.org/robots.txt` fetched and read on **2026-12-01** (33 lines). The
`User-agent: *` group is:

```
User-agent: *
Disallow: /wp-admin/
Disallow: /community/
Disallow: /search/
Disallow: /wp-content/plugins/
Disallow: /connect/
Disallow: /content-override.php
```

What follows from this:

- **Neither `/category/` nor `/interview-experiences/` is disallowed for `User-agent: *`.** Both
  paths we crawl are permitted.
- There is **no `Crawl-delay`** anywhere in the file. Our 2-second delay is a self-imposed courtesy,
  not a published requirement.
- `Disallow: /category/` does appear in the file, but only inside the **`User-agent: Applebot`**
  group. We are not Applebot, so it does not apply to us.
- Several crawlers are blocked outright (`CCBot`, `anthropic-ai`, `cohere-ai`, `Bytespider`). Our
  User-Agent matches none of those groups, so the `*` group governs us.
- The file advertises a sitemap: `https://www.geeksforgeeks.org/sitemap_index_new.xml`.

The scraper does not take this on trust: it loads `robots.txt` through `urllib.robotparser` and
calls `can_fetch()` **before every single request**, skipping any URL that comes back disallowed.

**(To confirm)** We have not reviewed the GeeksforGeeks Terms of Use or the licence on user-submitted
posts. `robots.txt` governs crawling; it is not a content licence. This should be checked before any
public deployment.

## 3. How politely we crawl

| Setting | Value |
|---|---|
| Delay between requests | `--delay`, default **2.0 s**, with a hard floor of 1.5 s |
| Jitter | plus a random 0–1 s, so ~2–3 s per request |
| User-Agent | `PlacementIntel-AcademicProject/1.0 (B.E. CSE minor project, Atria Institute of Technology; non-commercial; polite crawler)` |
| `Accept-Language` | `en-IN,en;q=0.9` |
| Request timeout | 30 s |
| On 429 / 500 / 502 / 503 / 504 | back off 30 s × attempt, up to 5 attempts |
| On a network error | wait 10 s × attempt, up to 5 attempts |
| On 403 | **stop the whole run** and tell the operator to wait hours and retry with a larger delay |
| On 404 | skip the URL |
| Login / captcha / proxies | none — no account, no captcha solving, no IP rotation |
| Resumable | yes; Ctrl+C and re-run continues from the saved progress |

The User-Agent names the project, says it is a non-commercial student project, and identifies the
institution, so the site operator can tell who we are.

Observed in the real run (`scrape.log`): the final segment visited 3255 articles in roughly 2.5
hours, i.e. about **2.7 s per request** on average — consistent with the configured delay.

## 4. What is stored, and what is not

One JSON object per post in `data/raw/gfg_posts.jsonl` (git-ignored, never committed):

| Field | Content |
|---|---|
| `post_id` | first 16 hex characters of the SHA-256 of the URL |
| `source` | always `geeksforgeeks` |
| `url` | the article URL |
| `title` | the article `<h1>` |
| `text` | the main article text, after masking (section 5) |
| `published_at` | from the page's JSON-LD / meta tags |
| `updated_at` | the "Last Updated" date from the listing page |
| `scraped_at` | when we fetched it |

**Not stored at all:** author names, author profile links or handles, avatars, and reader comments.
The scraper never looks for a byline. Before it picks out the article body it deletes every
`script`, `style`, `nav`, `aside`, `footer`, `header`, `form`, `noscript`, `iframe`, `svg` and
`button` element, then keeps the block with the most paragraph text.

Pages under **120 words** are rejected as not-real write-ups and logged to `gfg_failed.jsonl`.

## 5. Privacy

Personal data is removed in two stages.

**Stage 1 — the scraper, at collection time.** Inside the post text:

| Pattern | Replaced with |
|---|---|
| Email addresses | `[EMAIL]` |
| Phone numbers (Indian mobile format, optional `+91`) | `[PHONE]` |
| `http://` / `https://` links in the body | `[URL]` |

Together with storing no author name, this means a raw post carries no contact details.

**Stage 2 — this repo, before anything is published or sent to an LLM.** The scraper's regexes
cannot catch a person's *name* written in prose ("my friend Rahul also got shortlisted"). Those are
removed by a spaCy NER pass in `pipeline/anonymise.py` / `core/pii.py` — issue #7.

An estimated **~1.8% of posts contain the author's own name** in the body. **(To confirm** — this
figure comes from the issue #3 analysis; the measurement method is not reproduced here.**)**

**(To confirm)** The scraper's masking is applied to the `text` field **only, not to `title`**. In
practice titles are generic ("Amazon Interview Experience"), but a name in a title would survive
collection. Issue #7 should be checked to confirm its NER pass covers `title` as well as `text`.

Separately, and for the same reason: **uploaded resumes are processed in memory only.** They are
never written to disk, to logs or to the database, and personal details are stripped before any LLM
call (issue #24).

## 6. Display policy

The website **never reproduces a full scraped post.** For each source post it shows only:

- the title,
- the date,
- a snippet of **at most 200 characters**,
- a link to the original article on GeeksforGeeks.

Everything else a company page shows — rounds, topics, questions, CTC — is *structured* data
extracted from the posts and aggregated across many of them, not the prose itself. This keeps the
site a pointer to the source rather than a mirror of it, and sends readers and ad revenue back to
GeeksforGeeks. The rule is enforced as guardrail 7 in `CLAUDE.md`.

## 7. What we actually collected

Measured on the 5000-post dataset (issue #3).

| | |
|---|---|
| Posts collected | 5000 |
| Failed or too short | 136 |
| Success rate | 97.4% |
| `published_at` present | 5000 / 5000 |
| Date range | 2022-08-12 → 2026-11-18 |
| Duplicate `post_id` or `url` | 0 |

Posts per publication year:

| Year | Posts | Share |
|---|---|---|
| 2022 | 1 | 0.0% |
| 2023 | 2003 | 40.1% |
| 2024 | 2395 | 47.9% |
| 2025 | 400 | 8.0% |
| 2026 | 201 | 4.0% |

Post length in words: min 120, median 395, mean 469, max 10466.

A 20-post anonymised sample is committed at `data/samples/gfg_posts_sample.jsonl` for tests. The
full dataset is not committed.

## 8. Known limitations of the dataset

These are properties of how the data was collected. They constrain what we may honestly claim.

**1. Year skew — 88% of posts are from 2023–2024.** This is a collection artefact, not a real trend.
GFG lists interview experiences by *recently updated*, so the crawl walked that ordering rather than
publication date; 74% of posts have `updated_at == published_at`, and `updated_at` is skewed the
same way. Any naive "posts per year" or "topic trend over time" chart on this data will show a false
2024 peak and a false 2025–2026 collapse. Trend views must therefore either normalise the per-year
counts, restrict themselves to 2023–2024, or be labelled explicitly as showing *collection
coverage* rather than hiring activity.

**2. Off-topic posts (~2.7%, about 133 posts).** Question-bank listicles ("Top 50 Database Interview
Questions"), competitive-exam stories (GATE, UPSC, SSC) and other non-job write-ups sit in the same
category. This is a **lower bound** — it was estimated from titles alone, and some listicles are
titled like a company experience. Removed in issue #5, which must judge the body shape, not just
the title.

**3. Repeated generic titles.** 187 titles repeat, accounting for 408 extra rows, e.g. many distinct
posts all called "Amazon Interview Experience". They are genuinely different posts at different
URLs. Deduplication in issue #6 must therefore compare **text**, never titles.

**4. Author names in the body (~1.8% of posts).** See section 5; removed by the spaCy NER pass in
issue #7.

**5. Selection bias — people who got selected write more posts.** Candidates who were rejected are
far less likely to publish a write-up, and those who do tend to write shorter ones. So the data
over-represents successful outcomes. Nothing in the pipeline can correct for this. It means the site
must never present its numbers as a selection rate, an acceptance probability, or a difficulty
score — they describe *what people wrote about*, not what happened to all candidates.
