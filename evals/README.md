# Retrieval evaluation harness

Retrieval-only evaluation of the RAG pipeline: no LLM, no GROQ key, no Postgres, no running Qdrant. It indexes a small synthetic corpus through the real components and scores what the retrieval stack returns for each dataset question. Use it to tune `RETRIEVAL_SCORE_THRESHOLD`, `RERANK_*`, and the routing gate before changing production behaviour.

## Layout

```
evals/
  corpus/                  10 synthetic documents (md/txt), written for this repo, no third-party text
  datasets/retrieval_v1.jsonl   40 labelled questions
  metrics.py               pure metric functions (unit-tested in tests/test_eval_metrics.py)
  run_retrieval_eval.py    CLI runner
```

## How to run

From the repo root (Windows: use the `.deps` setup from `CLAUDE.md`):

```bash
python -m evals.run_retrieval_eval --k 5                  # reranking follows RERANK_ENABLED
python -m evals.run_retrieval_eval --k 5 --no-rerank --no-hybrid   # legacy dense-only collection
python -m evals.run_retrieval_eval --k 5 --no-rerank --hybrid        # dense + sparse, RRF fused
python -m evals.run_retrieval_eval --k 5 --no-rerank      # dense retrieval only
python -m evals.run_retrieval_eval --k 5 --rerank         # cross-encoder on (ms-marco-MiniLM-L-6-v2)
python -m evals.run_retrieval_eval --k 5 --threshold 0.40 --json-out /tmp/eval.json
python -m evals.run_retrieval_eval --k 5 --fail-under 0.80   # exit 1 for CI gating
```

The first run downloads the embedding model (`EMBEDDING_MODEL_NAME`, about 440 MB) and, with `--rerank`, the cross-encoder (about 90 MB) into the Hugging Face cache. Corpus ingestion and the Qdrant in-memory index take a few seconds.

Pipeline exercised per question (mirrors `RAGService.answer`, steps 5 to 7):

1. `EmbeddingService.embed_query` (BGE query instruction applied)
2. `VectorRepository.search` with `limit = k` (or `2k` when reranking) and `score_threshold`
3. Optional reranker (`IdentityReranker` or `CrossEncoderReranker`), keeping `k` results
4. `ContextCompressor.compress` (dedupe and character budget), so the scored list is what the LLM would actually see

Corpus side: `loader -> TextSplitterService -> EmbeddingService.embed_documents -> VectorRepository.upsert_chunks`, under a fixed synthetic `user_id`.

Before scoring, the runner checks that every expected snippet exists in some indexed chunk. If not, it prints the mismatch and exits with code 2, so a corpus edit cannot silently make questions unanswerable.

## Dataset format

One JSON object per line in `evals/datasets/*.jsonl`:

```json
{"id": "k01", "type": "keyword", "question": "What does error ERR-4021 mean?",
 "relevant": [{"doc": "api_spec.md", "contains": "ERR-4021"}]}
```

- `doc` is a corpus filename. `contains` is an exact substring that must appear in the chunk content.
- A chunk is relevant to a target if the filename matches and the substring is present. A question can have several targets.
- `relevant: []` marks a question that should return nothing above threshold (`unanswerable` or `smalltalk`).
- `type` is one of `factual`, `keyword`, `followup`, `unanswerable`, `smalltalk`.
  - `keyword`: exact identifiers (error codes, IDs, aliases, names). These expose dense-only weakness.
  - `followup`: context-dependent phrasing, evaluated without conversation history. Expect these to be hard.

To add questions: append lines, then run the CLI. Keep `contains` short and verbatim from the corpus, with single spaces. The corpus loader collapses whitespace and runs NFKC normalisation, so snippets with unusual characters or line breaks will fail the self-check.

## Metrics

Let `k` be the result count. Each retrieved chunk is "relevant" if it matches one or more targets.

| Metric | Definition | Read it as |
|---|---|---|
| recall@k | Distinct targets covered by the top-k chunks / number of targets | Did retrieval surface the evidence? Main gating metric. |
| precision@k | Relevant chunks in top-k / k | Noise in the context. Uses k as denominator, so a short result list lowers it. |
| MRR | 1 / rank of the first relevant chunk, averaged | How high the first good chunk sits. |
| nDCG@k | Binary-gain DCG over top-k, normalised by the ideal ranking for `min(targets, k)` hits; each target credited once | Ranking quality, with position weighting. |
| abstain | Share of `relevant: []` questions that return zero chunks above threshold | Does the system refuse when it should? Reported for unanswerable and smalltalk. |

Recall, precision, MRR and nDCG are averaged over answerable questions only. Abstention is averaged over the empty-relevance questions only. Cells show `-` when not applicable.

The table is per type plus an OVERALL row. The "Misses / false positives" section lists answerable questions with recall below 1 (with the top-3 chunks) and empty-relevance questions that returned something.

## Tuning guide

- **`RETRIEVAL_SCORE_THRESHOLD` (currently 0.46, tuned for bge-base-en-v1.5).** Sweep it with `--threshold`. Lowering it raises recall@k and the rate of false positives on unanswerable and smalltalk. Raising it gives the reverse. Pick the value where recall@k on answerable questions stops improving while abstain stays acceptable. Re-tune if the embedding model changes.
- **Reranking (`RERANK_ENABLED`, `RERANK_TOP_K`, `RERANK_CANDIDATES`).** Compare `--no-rerank` and `--rerank` on the keyword and factual rows. Reranking should lift MRR and nDCG. If it does not lift recall, the candidates are not reaching the reranker, so check the Qdrant threshold first. Note that the reranker scores candidates that already passed the cosine threshold.
- **Retrieve-always routing (proposal in `CLAUDE.md`).** Gate the LLM on retrieval results, not on keyword signals. Use the abstain column: a router that always retrieves is safe only if abstain stays high on unanswerable and smalltalk. Use recall on factual and followup to measure what the current keyword router misses. Compare the two modes before changing `query_router.py`.
- **Hybrid search (BM25 or sparse fusion).** Watch the `keyword` row. Low recall there with high recall elsewhere is the signature of a dense-only gap.

## Baseline (k=5, threshold 0.46, bge-base-en-v1.5, 40 questions)

| mode | type | n | recall@5 | prec@5 | MRR | nDCG@5 | abstain |
|---|---|---|---|---|---|---|---|
| dense | factual | 18 | 1.000 | 0.200 | 0.935 | 0.952 | - |
| dense | keyword | 8 | 0.875 | 0.200 | 0.729 | 0.766 | - |
| dense | followup | 4 | 0.750 | 0.200 | 0.750 | 0.750 | - |
| dense | unanswerable | 6 | - | - | - | - | 0.667 |
| dense | smalltalk | 4 | - | - | - | - | 1.000 |
| dense | OVERALL | 40 | 0.933 | 0.200 | 0.856 | 0.875 | 0.800 |
| hybrid | factual | 18 | 1.000 | 0.200 | 0.944 | 0.959 | - |
| hybrid | keyword | 8 | 0.875 | 0.200 | 0.875 | 0.875 | - |
| hybrid | followup | 4 | 1.000 | 0.200 | 0.875 | 0.908 | - |
| hybrid | unanswerable | 6 | - | - | - | - | 0.667 |
| hybrid | smalltalk | 4 | - | - | - | - | 1.000 |
| hybrid | OVERALL | 40 | 0.967 | 0.207 | 0.917 | 0.930 | 0.800 |
| hybrid+rerank | factual | 18 | 1.000 | 0.200 | 1.000 | 1.000 | - |
| hybrid+rerank | keyword | 8 | 0.875 | 0.200 | 0.875 | 0.875 | - |
| hybrid+rerank | followup | 4 | 1.000 | 0.200 | 1.000 | 1.000 | - |
| hybrid+rerank | unanswerable | 6 | - | - | - | - | 0.667 |
| hybrid+rerank | smalltalk | 4 | - | - | - | - | 1.000 |
| hybrid+rerank | OVERALL | 40 | 0.967 | 0.207 | 0.967 | 0.967 | 0.800 |

Hybrid adds lexical matching for identifiers. Keyword MRR and nDCG rise (0.729 to 0.875 for hybrid, to 0.875 with rerank as well), and followup recall rises from 0.750 to 1.000. With the chosen sparse-only floor (below), keyword recall@5 is 0.875 in both hybrid modes, the same as dense.

### Sparse-only floor (`HYBRID_SPARSE_ONLY_MIN_DENSE_SCORE`)

A fused hit whose dense cosine is below the threshold came from the sparse leg only. With no floor, these reach the LLM as grounding: the first hybrid run dropped unanswerable abstention from 0.667 to 0.333. The floor keeps such a hit only when its dense score is at least the configured value. Sweep (k=5, no rerank, hybrid):

| floor | keyword R@5 | followup R@5 | unanswerable abstain | OVERALL R@5 | OVERALL abstain |
|---|---|---|---|---|---|
| 0.00 (no floor) | 1.000 | 1.000 | 0.333 | 1.000 | 0.600 |
| 0.30 | 1.000 | 1.000 | 0.333 | 1.000 | 0.600 |
| 0.40 (chosen) | 0.875 | 1.000 | 0.667 | 0.967 | 0.800 |
| 0.44 | 0.875 | 1.000 | 0.667 | 0.967 | 0.800 |
| identifier-token gate, floor 0.00 | 0.875 | 0.750 | 0.500 | 0.933 | 0.700 |
| identifier-token gate, floor 0.30 | 0.875 | 0.750 | 0.500 | 0.933 | 0.700 |

Chosen: 0.40. It restores the dense-only abstention baseline (0.667 unanswerable, 0.800 overall) and keeps overall recall above dense (0.967 vs 0.933). The trade-off is keyword recall: the floor drops the one sparse-only keyword hit that scores between 0.30 and 0.40 dense, so keyword recall returns to the dense value (0.875). No tested value kept keyword recall at 1.000 while also restoring abstention. A dense floor separates the two groups, but the cut falls between them. The identifier-token gate, which requires a digit or hyphen in the query, lost followup recall without restoring abstention, so it was removed. More questions are needed before choosing a floor below 0.40 with confidence.

## Caveats

- 40 questions and 10 documents are a smoke-level baseline. Differences under about 0.05 are noise. Grow the dataset before drawing tuning conclusions.
- `--k` sets the final result count for both modes. Production with reranking returns `RERANK_TOP_K` (4 by default) after reranking, so recall@k at the same k may differ slightly from production behaviour.
- Results depend on the embedding and cross-encoder model versions and on `settings` (chunk size, compressor budget). Record the printed config line with any reported number.
