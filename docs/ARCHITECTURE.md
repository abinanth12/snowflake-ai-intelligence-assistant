# Architecture and design decisions

## System boundaries

The assistant is a documentation-only local RAG application. It does not access actual Snowflake account telemetry or execute database queries. The interface and API are separate from the retrieval/generation pipeline, so the serving and monitoring wrappers do not require changes to the evaluated RAG logic.

## Offline corpus pipeline

```mermaid
flowchart LR
    A[Configured URLs] --> B[Raw HTML]
    B --> C[Clean text and metadata]
    C --> D[Token-aware chunking]
    D --> E[Normalized 384-dim vectors]
    D --> F[Chunk metadata]
    E --> G[(FAISS IndexFlatIP)]
    F --> H[BM25 token index at startup]
    F --> I[Index manifest and checksums]
```

The historical run processed 6 source pages, approximately 18,243 words before chunking, and produced 189 chunks. Chunking targeted 180 body tokens with 30-token overlap; headings and metadata are included in the embedding input, producing a recorded maximum of 216 tokens. MiniLM's maximum sequence length was 256 in that run. The index and metadata are aligned by vector ID and chunk ID; checksums protect against mixing artifacts from different builds.

## Online request flow

```mermaid
flowchart TD
    A[POST /api/v1/ask] --> B[Request validation and single-inference lock]
    B --> C{Scope guard}
    C -->|Unavailable private data| Z[Insufficient context]
    C -->|In scope or uncertain| D[Original question]
    D --> E[Dense retrieval]
    D --> F[BM25 retrieval]
    E --> G[Reciprocal rank fusion]
    F --> G
    G --> H[Cross-encoder reranking]
    H --> I{Relevance filter}
    I -->|Rejected or empty| Z
    I -->|Weak or strong evidence| J[Up to 3 context chunks]
    J --> K[Ollama structured generation]
    K --> L{Schema, citation, length checks}
    L -->|Valid answer or abstention| M[Typed API response]
    L -->|Invalid response| N[HTTP 502]
    Z --> M
    M --> P[(SQLite metrics)]
    N --> P
    P --> Q[Monitoring page]
```

### Retrieval decisions

1. Encode the query and search exact inner product against normalized FAISS vectors.
2. Run BM25 over technical documentation to recover exact identifiers and vocabulary.
3. Fuse rankings with reciprocal rank fusion (RRF constant 60, dense and sparse weights 1.0 in the measured configuration).
4. Score fused candidates with `cross-encoder/ms-marco-MiniLM-L6-v2`; the benchmark used candidate_k=10, configured serving top_k=5, and at most three context chunks.
5. Apply the calibrated relevance settings: rejection and minimum chunk thresholds -9.6; strong threshold 1.0. The logits are model-specific ranking signals, not calibrated confidence scores.

Optional single-retry query rewriting retrieves additional candidates from a rewrite, deduplicates by chunk ID, then reranks the union using the original question. It remains a studied option; the final evaluated and served configuration disables it.

### Generation and validation

The local model `qwen2.5:1.5b` receives the original user question and selected documentation. The prompt requests concise claims with source IDs, or an insufficient-context response when appropriate. The parser validates response structure; at most two claims are permitted. The renderer adds citations, and the validator checks that IDs refer to available context. The scope guard rejects high-confidence requests for private account observations before calling the models.

A valid citation ID proves only that the source exists in the selected context. It does not prove the claim is entailed. The qualitative evaluation intentionally measures correctness and claim support separately.

### Serving and monitoring

FastAPI starts the retrieval models once and accepts one concurrent inference per process. Streamlit calls the same HTTP endpoint; it does not instantiate another model. Requests are validated, and raw generation diagnostics are not returned to callers. Both services bind to loopback for a local portfolio prototype.

Operational monitoring writes one event per observed POST request to SQLite, including status code, outcome, random request ID, UTC completion timestamp, response preparation latency, pipeline timings, token counts and routing flags. It excludes question text, answer text, raw model responses, excerpts and exception text. The monitoring page reads this database independently and supports time filtering, p95 latency and CSV export. Missing measurements remain null and telemetry write failures are best-effort. Abrupt service stops may lose in-flight events.

## Trade-offs and future extensions

| Decision | Trade-off |
|---|---|
| Flat FAISS index | Exact search is inexpensive for 189 chunks, not intended for massive corpora. |
| Dense + sparse + cross-encoder | Better held-out recall and ranking at the cost of additional CPU latency. |
| Small local model | No paid API dependency, but material generation errors remain. |
| Structured claims and scope guard | Makes answer rendering and rejection more reliable; not a factual verifier. |
| Query rewrite disabled by default | Preserves the evaluated baseline and avoids measured latency degradation. |
| SQLite monitoring | Low setup overhead and persistence; no distributed tracing, retention automation, or centralized monitoring. |
| Single-worker API | Limits local memory usage and concurrency; not a production-scale deployment. |

Future work includes a larger versioned corpus, stronger generator, claim-level evidence verification, broader evaluation, latency optimization and secure authentication if the system is deployed beyond loopback.
