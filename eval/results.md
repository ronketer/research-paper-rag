# Evaluation Results

_Generated on 2026-08-01 by running:_

```bash
uv run python eval/evaluate.py --ingest --chunker both
```

The command completed locally without Langfuse credentials, an answer-generation
model, or an LLM judge. It rebuilt the Chroma index independently for each
strategy and evaluated all 30 benchmark questions.

## Chunker Comparison

| Metric | Naive | Section-aware | Delta |
|---|---:|---:|---:|
| Source-page Hit@K | 0.700 | 0.633 | -0.067 |
| Source-page Recall@K | 0.517 | 0.456 | -0.061 |
| Source-page Precision@K | 0.223 | 0.193 | -0.030 |
| Source-page F1@K | 0.299 | 0.260 | -0.039 |
| Source-paper Recall | 1.000 | 1.000 | +0.000 |
| Citation Presence | 1.000 | 1.000 | +0.000 |
| Citation Validity | 1.000 | 1.000 | +0.000 |

Delta is section-aware minus naive. Scores are macro averages across the 30
items. Higher is better.

## Run Details

| Strategy | DPR chunks | RAG chunks | REALM chunks |
|---|---:|---:|---:|
| Naive | 73 | 93 | 65 |
| Section-aware | 75 | 93 | 72 |

The run used four retrieved chunks for single-paper questions and three per paper
for comparisons. Retrieval used the local
`sentence-transformers/all-MiniLM-L6-v2` embedding model.

## Interpretation

Naive chunking performed better on every annotated source-page retrieval metric
in this run. Its source-page F1 was 0.299 versus 0.260 for section-aware chunking,
a difference of 0.039. Filtering DPR's Markdown-like figure legend reduced its
section-aware index from 80 to 75 chunks, but did not improve the aggregate
section-aware retrieval scores in this benchmark.

Source-paper recall was perfect for both strategies, so both reached the required
papers even when page-level ranking differed. Citation presence and validity were
also perfect because these are deterministic provenance checks: the runner emits
a citation manifest directly from retrieved page metadata. They do not measure
answer correctness or semantic quality.

## Re-run on 2026-11-28 and CI baseline

Re-running the naive strategy on 2026-11-28 with the current lockfile:

```bash
uv run python eval/evaluate.py --ingest --chunker naive
```

| Metric | 2026-08-01 (above) | 2026-11-28 |
|---|---:|---:|
| Source-page Hit@K | 0.700 | 0.700 |
| Source-page Recall@K | 0.517 | 0.517 |
| Source-page Precision@K | 0.223 | 0.222 |
| Source-page F1@K | 0.299 | 0.298 |

Chunk counts were identical (73 / 93 / 65) and two consecutive runs gave the same
unrounded scores, so the run is deterministic on one machine. The 0.001 drift in
precision and F1 is not rounding (unrounded F1 is 0.2979). It most likely comes
from small changes in embeddings or library versions since August, which moved
one question's set of distinct retrieved pages. The table above is kept as
originally recorded. `eval/baseline.json` uses the 2026-11-28 values, and the
`retrieval-benchmark` CI job fails if any metric drops more than 0.01 below them.

## Reproduce

```bash
# Full benchmark:
uv run python eval/evaluate.py --ingest --chunker both

# Regression gate used by CI (exit code 1 on regression):
uv run python eval/evaluate.py --ingest --chunker naive \
    --json benchmark-results.json --baseline eval/baseline.json

# Metric-arithmetic smoke test:
uv run python eval/evaluate.py --smoke-test
```
