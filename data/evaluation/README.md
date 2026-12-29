# Snowflake RAG evaluation dataset v1

## Installation

Extract this archive into the root of your existing snowflake-ai-intelligence-assistant project, merging the data and src folders. It does not replace your current retriever or generation pipeline.

From the project root:

```powershell
uv run python src/evaluation/validate_dataset.py
```

This validates the exact SHA-256 of data/indexes/snowflake_metadata.jsonl and ensures every labeled chunk ID exists. If the index metadata was changed, stop and create new labels or restore the matching index. Do not simply change the manifest's checksum.

If you only have the original corpus export, you can also validate against it:

```powershell
uv run python src/evaluation/validate_dataset.py --corpus corpus_review.json
```

That fallback checks the checksum *reported* by the export, not the raw metadata bytes.

## Data format

- questions.jsonl: question ID, category, question, answerability, expected action, reference answer, and split. Unanswerable questions have a reason and a null reference answer.
- relevance_labels.jsonl: one row for each positively judged (question, chunk) pair. Chunk IDs are the original corpus IDs, not position indexes.
- dataset_manifest.json: source metadata checksum, category and split counts, and file checksums.

| Grade | Meaning |
| --- | --- |
| 2 | Directly supports all or part of the requested answer |
| 1 | Related background or incomplete support |
| 0 | No positive judgment; implied by omission |

These are manually constructed assistant judgments from the exported corpus, not labels generated from a retriever's results. Judgments are provisional and not exhaustive: an omitted pair can be genuinely irrelevant or a missed relevant chunk. The reference answers describe the supplied documentation snapshot, not the live state of Snowflake.

## Evaluation protocol

There are 30 calibration and 30 held-out test questions, each containing 20 answerable questions and 10 unanswerable questions. The new questions are distinct from the original nine development prompts, although some concepts overlap. The split is deterministic and category-stratified.

The calibration set is for tuning retrieval settings and relevance thresholds. Freeze those settings before evaluating the test set. Avoid tuning on the test set.

For answerable queries, compare dense, BM25, hybrid and hybrid + reranking at k = 1, 3, 5. Use the same candidate budget where appropriate. Treat grade 2 as binary relevance for precision, recall, MRR and hit rate; use grades 0/1/2 for nDCG. Recall is relative to the set of judged relevant chunks, not all possible supporting chunks. For multi-part questions, a positive hit does not prove both parts are supported.

For unanswerable queries, report whether the relevance filter rejects the context. Evaluate actual answer/abstention separately if generation is involved. Relevant-looking chunks may still be insufficient, especially for account-specific questions. A strong retrieval score does not prove answerability. Report in-domain and out-of-domain behavior separately.

No retrieval or generation results are included: the experiment must run against your local implementations.
