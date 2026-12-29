# Generation reliability update

This patch replaces rag_pipeline.py, src/generation/prompt_builder.py and
src/retrieval/adaptive_retriever.py. Back up those files before extraction.
It adds a scope guard, an end-to-end evaluation script and regression tests.
It does not rebuild the index or alter the evaluation dataset.

In configs/sources.yaml, preserve existing rag settings and add:

```yaml
rag:
  # keep your existing max_answer_words and other rag keys
  enable_query_rewrite: false
```

If the key is absent, the updated pipeline defaults to false.

Keep the calibrated relevance configuration unchanged:

```yaml
relevance:
  rejection_threshold: -9.6
  strong_threshold: 1.0
  min_chunk_score: -9.6
  max_context_chunks: 3
```

Run the following from your project root:

```powershell
uv run python -m unittest discover -s tests -p "test_generation_reliability.py"
uv run python -m unittest discover -s tests -p "test_adaptive_retrieval.py"
uv run python -m src.evaluation.evaluate_end_to_end --split calibration
```

The first two commands are mocked tests. The third runs the current local
retrieval and generation pipeline on 30 calibration questions. It writes
logs/reliable_rag_calibration_results.json and logs/reliable_rag_calibration_review.csv.
No held-out queries are run by these commands.

A deterministic docs-only guard catches high-confidence requests for actual
private account observations. It is not an all-purpose answerability
classifier; ambiguous requests fall through. The prompt remains responsible
for rejecting source-insufficient questions, and we need separate manual
correctness and faithfulness assessment. The guard does not connect to an
actual Snowflake account. The default no-rewrite policy preserves weak
contexts for one grounded generation attempt; rejection still avoids the
generation call. The revised generation schema allows at most two claims.

The test split requires an explicit --confirm-frozen flag. Do NOT use it until
the configuration, model and review protocol are finalized.
