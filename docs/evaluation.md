# Evaluation

## What is measured

The evaluation keeps four concerns apart, because a system can do well on one and
badly on another:

| # | Concern | Metric(s) | Needs an LLM? |
|---|---|---|---|
| 1 | **Retrieval relevance**: did the right documents come back? | Recall@k, Hit@k, MRR | no |
| 2 | **Citation referential correctness**: does each cited chunk exist, and do its document, source, path and line range match the database? | fraction of citations that match the DB | yes |
| 3 | **Citation support / grounding**: does the cited text actually contain the facts? | quote-verified rate; expected key facts found in the cited chunks; cites-an-expected-document rate | yes |
| 4 | **Answer quality (crude proxy)** | expected key facts found in the answer text; abstention accuracy | yes |

(2) is close to 100% by construction, since citation metadata is copied from retrieval
results. The evaluation still checks it against the database independently. (3) and (4)
are lexical proxies. They cannot judge paraphrases or catch an answer that contradicts
its own citation. A human review or an LLM-as-judge pass would be the next step, and
neither is implemented here.

### Definitions

Relevance is judged at the **document** level. A retrieved chunk is relevant if its
document is in the case's `expected_documents`.

- **Recall@k** = |expected documents ∩ distinct documents among the top-k chunks| / |expected documents|, averaged over answerable cases.
- **Hit@k** = fraction of answerable cases with at least one relevant chunk in the top k.
- **MRR** = mean over answerable cases of 1 / (rank of the first relevant chunk), or 0 if none appears in the top k.
- **Threshold abstention accuracy** = fraction of all cases where "top-1 cosine similarity ≥ `RETRIEVAL_MIN_SCORE`" matches whether the case is answerable. This is the retrieval-only abstention decision.
- **Fitted threshold** = the threshold that maximises balanced accuracy (mean of true-positive and true-negative rates) on this dataset. It is **fitted on the evaluation data itself, so its accuracy is optimistic.** Treat it as a calibration starting point. A held-out split would be needed for an unbiased estimate.
- **Abstention accuracy (answers)** = fraction of cases where the full pipeline answered answerable questions and abstained on unanswerable ones.
- **Citation referential correctness** = fraction of returned citations whose `chunk_id` exists and whose document, source, path and lines match the stored chunk.
- **Quote verified rate** = fraction of returned citations whose quote is an exact (whitespace-normalised) substring of the chunk.
- **Cites expected doc** = among answered answerable cases, the fraction where at least one citation is from an expected document.
- **Key facts in cited chunks / in answer** = average fraction of a case's `expected_key_facts` found (case-insensitive substring) in the cited chunk texts / in the answer text.

## Dataset

`evals/questions.jsonl` is version-controlled. The reference run used sha256 prefix
`365c23aa6c21`. It has **32 cases: 24 answerable and 8 unanswerable**, all written
against `seed_docs/` (a fictional job scheduler called Tessera).

| Category | Count | Purpose |
|---|---|---|
| `direct_fact` | 11 | Single fact stated in one place |
| `config_value` | 5 | Specific defaults and limits |
| `multi_chunk` | 5 | Fact repeated or split across several documents |
| `lexical_distractor` | 2 | Similar wording with a different meaning, e.g. 60 submissions/min vs 600 requests/min, Gateway upstream timeout vs job `timeout_seconds` |
| `prompt_injection_doc` | 1 | Answer lives in a document that also contains an injection attempt |
| `unanswerable` | 5 | Topic absent from the corpus |
| `lexical_distractor_unanswerable` | 3 | Shares words with the corpus (GPU, webhook, port) but the asked fact does not exist |

Each line holds `id`, `question`, `answerable`, `expected_documents` (as
`source-name:relative/path.md`, mapped to deterministic UUIDv5 document IDs),
`expected_key_facts`, `category` and `rationale`. A check that every key fact appears in
its expected documents passes for the current dataset.

## How to run

```bash
uv run groundediq index                                     # the corpus must be indexed
uv run groundediq eval                                      # semantic retrieval only, k=5
uv run groundediq eval --modes semantic,hybrid --k 5        # needs HYBRID_ENABLED=true
uv run groundediq eval --modes semantic --with-answers      # + LLM answer pipeline
```

Each run writes `evals/results/eval-<timestamp>.json` (per-case details) and `.md` (the
tables below, plus configuration and software versions).

### Calibrating `RETRIEVAL_MIN_SCORE`

Cosine similarities are model-specific. bge-small scores sit on a very different scale
from the hashing embedder. After switching models:

1. Index the corpus with the new model.
2. Run `uv run groundediq eval`.
3. Read `fitted threshold` and the mean top-1 similarity for answerable and unanswerable cases.
4. Set `RETRIEVAL_MIN_SCORE` in `.env` (rounding towards the conservative side if you prefer abstaining to guessing) and re-run with `--with-answers`.

## Results

### Reference run: hash embedder + mock LLM (measured 2026-10-10)

> **Read this first.** This run used `EMBEDDING_PROVIDER=hash`, a lexical
> feature-hashing embedder, and the mock LLM provider, a deterministic stub that cites the
> top chunk. It was the only configuration that could run in the build environment,
> because Hugging Face (for bge-small weights) and Ollama were not reachable there. The
> numbers show the pipeline and dataset work end to end. **They are not a measurement of
> neural semantic retrieval or of LLM answer quality.** The threshold (0.22) was itself
> chosen by looking at this dataset, so the abstention numbers are optimistic.

Configuration: k=5, chunk size 800 / overlap 120, `RETRIEVAL_MIN_SCORE=0.22`,
`hash-v1:384`, `mock-deterministic-v1`. Software: Python 3.12.13, PostgreSQL 16.15,
pgvector extension 0.6.0, mcp 2.3.0, SQLAlchemy 2.1.4, pgvector-python 0.5.1. Full output:
`evals/results/eval-20261010T045706Z.md`.

| mode | k | Recall@k | Hit@k | MRR | threshold abstention acc. | mean top-1 sim (answerable / unanswerable) | fitted threshold (optimistic bal. acc.) |
|---|---|---|---|---|---|---|---|
| semantic | 5 | 0.938 | 1.000 | 0.906 | 0.875 | 0.281 / 0.186 | 0.224 (0.938) |
| hybrid | 5 | 0.938 | 1.000 | 0.948 | 0.875 | 0.281 / 0.186 | 0.224 (0.938) |

A separate k=3 run gave Recall@3 0.903, Hit@3 0.958, and MRR 0.896 (semantic) / 0.938
(hybrid).

| mode | abstention acc. | answerable answered | unanswerable abstained | citations | citation ref. correct | quotes verified | cites expected doc | key facts in cited chunks | key facts in answer |
|---|---|---|---|---|---|---|---|---|---|
| semantic | 0.875 | 0.875 | 0.875 | 22 | 1.000 | 1.000 | 0.905 | 0.905 | 0.476 |
| hybrid | 0.875 | 0.875 | 0.875 | 22 | 1.000 | 1.000 | 0.905 | 0.905 | 0.476 |

**What the numbers say.**
- On this small, keyword-rich corpus even a lexical embedder finds a relevant document for every answerable question in the top 5.
- Hybrid improved MRR, placing the first relevant chunk higher (0.906 → 0.948), with identical recall. With 24 answerable questions that difference is about one rank position on a few questions. It is **not** evidence that hybrid is generally better.
- "Key facts in answer" is low (0.476) because the mock copies only the first line of the top chunk. That is expected and is exactly why mock output must never be read as answer quality.
- Four abstention errors (all retrieval-threshold decisions): three answerable questions fell below the threshold and were wrongly abstained on. These were q09 "sandbox runtimes" at 0.172, q13 "run events retained" at 0.096 (the corpus says "Run events older than 400 days", which a bag-of-words embedder matches poorly), and q18 "three roles" at 0.202. One unanswerable question, u02 "enterprise license price" at 0.224, scraped above it on shared words like "Tessera". This is the lexical-overlap failure mode a neural embedder is meant to reduce. It has to be re-measured, not assumed.

### Re-run after the versioned index (2026-10-14)

Same dataset (sha256 `365c23aa…`), same configuration as the reference run (hash
embedder, mock LLM, k=5, `RETRIEVAL_MIN_SCORE=0.22`, semantic and hybrid, with answers),
on PostgreSQL 16.15 with pgvector 0.8.6, after migrations 0002/0003 and a fresh index.

**Result: no metric changed.** All 32 per-case results (retrieved chunks, ranks,
similarities, answers, citations) are identical to `eval-20261010T045706Z` in both modes.
The only textual difference is precision: `mean_top1_similarity_answerable` is now printed
as 0.28095654 instead of 0.2809565. The versioned index, source filtering and iterative
scans did not change what unscoped retrieval returns.

### bge-small-en-v1.5 measured run

**Measured by you on 2026-10-10** (`evals/results/eval-20261010T095212Z.*`), retrieval
only, not re-run in the build environment. Configuration: `fastembed:BAAI/bge-small-en-v1.5:384`,
k=5, chunk size 800 / overlap 120, `RETRIEVAL_MIN_SCORE=0.55`, no LLM. Software: Python
3.12.14, PostgreSQL 17.11, pgvector 0.8.7, fastembed 0.9.0.

| mode | k | Recall@k | Hit@k | MRR | threshold abstention acc. (at 0.55) | mean top-1 sim (answerable / unanswerable) | fitted threshold (optimistic bal. acc.) |
|---|---|---|---|---|---|---|---|
| semantic | 5 | 0.917 | 0.958 | 0.958 | 0.781 | 0.808 / 0.703 | 0.783 (0.875) |

**What the numbers say.**
- Retrieval is strong. One answerable question (q22) found no relevant document in the
  top 5, two (q08, q20) found some but not all of their relevant documents, and every
  other hit ranked first.
- **The 0.55 threshold barely filters for bge-small.** Unanswerable questions score
  0.49–0.78 and answerable ones 0.69–0.93. 7 of 8 unanswerable questions clear 0.55 (only
  u03 at 0.488 is below it), so for them abstention falls to the LLM's own
  `insufficient_evidence` judgement and citation validation. That is where the 0.781
  comes from: 24 answerable + 1 unanswerable correct out of 32.
- **The fitted 0.783 has a real cost.** At that value all 8 unanswerable questions would
  abstain, but so would 6 of 24 answerable ones (q04 0.724, q07 0.763, q10 0.754,
  q20 0.686, q22 0.766, q24 0.726): 25% of answerable questions refused. The two ranges
  overlap heavily, the value was fitted on the same 32 cases, and u05 (0.782) sits just
  below it, so it would likely move on a different dataset.
- The threshold is still **0.55** in this release. Changing it trades refusals against
  unsupported answers and needs your decision. A middle value (for example ~0.72–0.75)
  or a held-out calibration split are options to evaluate, ideally with
  `--with-answers` so the LLM's own abstention is measured too.

### Ollama / Grok answer quality: NOT YET MEASURED

Run on your machine (a running Ollama is needed; Grok sends the dataset's questions and
evidence to xAI):

```bash
# .env: EMBEDDING_PROVIDER=fastembed, DEFAULT_LLM_PROVIDER=ollama, OLLAMA_MODEL=llama3.2:3b
uv run groundediq index
HYBRID_ENABLED=true uv run groundediq eval --modes semantic,hybrid --with-answers
```

Paste the generated tables here with the date, the model versions and the dataset hash.
Until then, no LLM-answer metric for this project has been measured.
