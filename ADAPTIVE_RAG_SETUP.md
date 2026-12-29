# Adaptive Snowflake RAG

## Installation

The archive replaces `rag_pipeline.py` and `src/generation/prompt_builder.py` and adds the adaptive retriever, query rewriter, evaluation script and unit tests. It leaves your Ollama client, response schema, retriever implementations, data and configurations unchanged.

Back up the two files being replaced before extracting this archive into your project root. Verify the existing relevance section in configs/sources.yaml matches the calibrated candidate settings:

```yaml
relevance:
  rejection_threshold: -9.6
  strong_threshold: 1.0
  min_chunk_score: -9.6
  max_context_chunks: 3
```

## Run in order

```powershell
uv run python -m unittest discover -s tests -p test_adaptive_retrieval.py
uv run python -m src.evaluation.evaluate_query_rewriting
uv run python rag_pipeline.py
```

The first command runs ten mocked unit tests. The second replays the weak-query calibration selection and runs real retrieval and at most one local Ollama rewrite per question; it does not generate final answers. It writes logs/query_rewrite_calibration_results.json. The third runs a few development smoke inputs and writes logs/adaptive_rag_smoke_results.json.

## Policy decisions

- Strong context: generate once using the original question.
- Rejected or empty context: abstain immediately.
- Weak context: request at most one validated JSON query rewrite, retrieve a new hybrid candidate pool, deduplicate the union by chunk ID, and use the original query for cross-encoder rescoring.
- If no new candidates, an invalid rewrite, or an unsuccessful retry occurs, preserve the original usable context.
- If context remains weak after the bounded retry, perform one grounded generation attempt rather than automatically answering or silently discarding it. The structured prompt allows an insufficient_context response. This is a provisional policy that must be evaluated for answerability and faithfulness.
- Always retain original user intent, and distinguish technical examples from actual account-specific data.
- Cite selected chunk IDs using the existing structured-response schema. Dense similarity may be absent on sparse-only chunks; report RRF and reranker scores separately. Never present cross-encoder logits as cosine similarity.
- Retrieval quality is measured with provisional qrels. Citation ID validity does not establish factual support or faithfulness.

No new dependencies are required. All tests provided use fake model objects; live model behavior and held-out generalization are not verified by the unit tests.
