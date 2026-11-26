# Evaluation results

`groundediq eval` writes `eval-<timestamp>.json` (full per-case data) and `.md` (summary)
here. Results are git-ignored by default so that only deliberately chosen runs are
committed (`git add -f evals/results/<file>`).

`eval-20261010T045706Z.*` is the reference run described in `docs/evaluation.md`. It was
produced with the **hash** embedding provider and the **mock** LLM, so it measures the
pipeline and the dataset, not neural retrieval quality or LLM answer quality.

`eval-20261010T095212Z.*` (bge-small-en-v1.5, retrieval only) was run on the owner's
machine; its summary is recorded in `docs/evaluation.md`.
