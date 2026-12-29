# Snowflake AI Intelligence Assistant

A local retrieval-augmented generation (RAG) application for exploring Snowflake documentation on warehouse sizing, cost management, resource monitors, query performance, and data storage. It combines document ingestion, hybrid information retrieval, citation-linked answer generation, offline benchmarking, HTTP serving, a Streamlit interface, and operational telemetry.

**Portfolio prototype, not an official Snowflake product.** The assistant answers documentation questions. It does not connect to a Snowflake account, execute SQL, access account usage, or guarantee factual correctness.

## Highlights

- Ingests six Snowflake documentation pages, cleans HTML, and produces token-aware overlapping chunks with source metadata.
- Indexes 189 chunks as normalized 384-dimensional embeddings using MiniLM and FAISS.
- Combines dense search with BM25 through reciprocal rank fusion (RRF), then uses a cross-encoder to rerank candidates.
- Applies a relevance filter and an account-data scope guard. Supports optional bounded query rewriting, disabled in the evaluated serving configuration.
- Generates structured responses through a local Ollama model and validates source IDs against selected context.
- Serves the pipeline through FastAPI with single-inference concurrency control, a Streamlit chat interface, and a SQLite-backed request monitoring dashboard.
- Benchmarks retrieval and generation using a 60-question calibration/test dataset.

## Architecture

```mermaid
flowchart TD
    A[Snowflake documentation URLs] --> B[Ingest and clean HTML]
    B --> C[Token-aware chunking and metadata]
    C --> D[MiniLM embeddings]
    D --> E[(FAISS index)]
    C --> F[BM25 lexical index]

    U[Streamlit assistant] --> H[FastAPI /api/v1/ask]
    H --> S{Account-data scope guard}
    S -->|In scope or uncertain| R[Hybrid retrieval]
    E --> R
    F --> R
    R --> RR[RRF and cross-encoder reranking]
    RR --> Q{Relevance filter}
    Q -->|Usable evidence| G[Ollama structured generation]
    G --> V[Schema and citation ID validation]
    S -->|Unavailable private data| X[Insufficient context]
    Q -->|No usable evidence| X
    V --> H
    X --> H
    H --> U
    H --> T[(SQLite request metrics)]
    T --> M[Streamlit monitoring]
```

See [architecture and design decisions](docs/ARCHITECTURE.md) for detailed component responsibilities.

## Benchmark results

The original corpus consisted of 6 documents and 189 chunks. The evaluation dataset has 60 questions (30 calibration, 30 held-out test); each split includes 20 answerable and 10 unanswerable questions. Graded relevance labels were constructed from the corpus and are provisional, not exhaustive or independently reviewed. The held-out set was evaluated after freezing the recorded RAG configuration.

### Retrieval: held-out test, k = 3

| Method | Precision@3 | Recall@3 | MRR@3 | Hit@3 | nDCG@3 | Mean latency |
|---|---:|---:|---:|---:|---:|---:|
| Dense (FAISS) | 0.3667 | 0.5267 | 0.5667 | 0.6500 | 0.5726 | 16.4 ms |
| Sparse (BM25) | 0.4333 | 0.7142 | 0.8250 | 0.8500 | 0.7364 | 1.3 ms |
| Hybrid (RRF) | 0.4167 | 0.7058 | 0.7167 | 0.9000 | 0.6848 | 17.8 ms |
| Hybrid + cross-encoder | **0.5000** | **0.8158** | **0.8917** | **0.9500** | **0.8161** | 427.3 ms |

Hybrid retrieval with reranking improved Recall@3 by **28.9 percentage points (54.9% relative)** over dense retrieval. Ranking metrics use 20 answerable questions; mean latency uses all 30 queries and excludes model initialization. Recall is relative to judged evidence.

### End-to-end evaluation

| Metric | Calibration (n=30) | Held-out test (n=30) |
|---|---:|---:|
| Answerable structured success | 20/20 (100%) | 19/20 (95%) |
| Unanswerable abstention | 10/10 (100%) | 10/10 (100%) |
| Citation-ID validity among structured successes | 100% | 100% |
| Fully correct answerable responses | 13/20 (65%) | 12/20 (60%) |
| Successful answerable responses with all claims supported | 14/20 (70%) | 9/19 (47.4%) |
| Mean end-to-end latency, all queries | 5.78 s | 6.06 s |

Structured success and valid citation IDs are not semantic accuracy. The correctness and claim support results come from an assistant-assisted qualitative review of actual answers against the reference answers and cited chunks. They are not independent human annotations. These small-sample results describe the frozen documentation snapshot and configuration, not general performance on all Snowflake questions.

See [evaluation methodology and limitations](docs/EVALUATION.md) and [aggregate benchmark data](docs/benchmark_summary.json).

## Technology stack

| Component | Technology | Purpose |
|---|---|---|
| Environment and dependencies | Python 3.11, uv | Reproducible dependency management |
| Ingestion | requests, BeautifulSoup, YAML | Download configured documentation and extract content |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 | Efficient dense semantic representations |
| Dense retrieval | FAISS IndexFlatIP, NumPy | Exact inner-product search on normalized embeddings (cosine similarity) |
| Sparse retrieval | BM25 | Lexical matching of technical keywords and SQL identifiers |
| Fusion | Reciprocal rank fusion | Combine dense and sparse rank lists |
| Reranking | cross-encoder/ms-marco-MiniLM-L6-v2 | Query–passage relevance scoring |
| Generation | Ollama, qwen2.5:1.5b | Local LLM with structured output |
| Validation | Pydantic | Structured request/response and citation contracts |
| Serving | FastAPI, Uvicorn | HTTP endpoint and OpenAPI documentation |
| UI and monitoring | Streamlit, pandas, SQLite | Chat, cited evidence, and persisted operational metrics |

## Quick start (Windows PowerShell)

Prerequisites: Python 3.11 managed by uv, Ollama installed, internet access for initial model and documentation downloads, and sufficient RAM. The measured prototype was developed on an approximately 8 GB RAM laptop with an Intel i7-8565U; CPU retrieval and local generation speeds vary.

From the repository root:

```powershell
uv sync
ollama pull qwen2.5:1.5b
```

Ensure Ollama is running (start the Ollama desktop application or run `ollama serve` if it is not already serving).

### Build the knowledge base

If the matching local index is not available, generate it from the configured URLs:

```powershell
uv run python src/ingestion/ingest_docs.py
uv run python src/ingestion/process_docs.py
uv run python src/chunking/chunk_docs.py
uv run python src/embeddings/build_index.py
```

Review `configs/sources.yaml` for source URLs and settings. The current documentation may differ from the historical snapshot, so a new crawl may produce different text, chunk IDs, or counts. Do not overwrite a matching historical index if you need to reproduce the original benchmark. The BM25 index is built from the index metadata at retrieval initialization.

### Start the API

Terminal 1:
```powershell
uv run uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

- Swagger: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health

Use one worker to avoid loading redundant embedding and reranking models on a memory-constrained machine.

### Start the interface

Terminal 2:
```powershell
uv run streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Open http://127.0.0.1:8501. Ask a documentation question, inspect the cited excerpts, and select **Monitoring** in the sidebar to examine local API metrics.

### API example

```powershell
$body = @{ question = "How do resource monitors work?" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/v1/ask" -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 8
```

| Endpoint | Description |
|---|---|
| GET /health | Initialized readiness (not continuous Ollama health) |
| POST /api/v1/ask | Answer a documentation question or report insufficient context |

HTTP 200 can indicate a structured answer or abstention; HTTP 422 indicates invalid input, 429 indicates concurrent inference in progress, 502 indicates an invalid model response, and 503 indicates service failure.

## Testing and evaluation

Run the focused contract and monitoring tests:

```powershell
uv run python -m unittest discover -s tests -p test_api.py -v
uv run python -m unittest discover -s tests -p test_frontend_client.py -v
uv run python -m unittest discover -s tests -p test_monitoring.py -v
```

The model-free tests cover request validation, abstention, backend errors and telemetry privacy. The full RAG benchmark requires the matching local corpus and index. If the frozen dataset is present and its validation passes:

```powershell
uv run python -m src.evaluation.validate_dataset
uv run python -m src.evaluation.evaluate_retrieval --split calibration
uv run python -m src.evaluation.evaluate_end_to_end --split calibration
uv run python -m src.evaluation.evaluate_retrieval --split test
uv run python -m src.evaluation.evaluate_end_to_end --split test --confirm-frozen
```

The test split is already used in the reported benchmark. Any new model tuning requires a fresh independent held-out set. Do not change dataset checksums to bypass corpus validation.

## Project structure

```text
snowflake-ai-intelligence-assistant/
├── configs/                  # Sources and pipeline settings
├── data/                     # Local corpus, chunks, indexes and evaluation data
├── docs/                     # Architecture and evaluation documentation
├── src/
│   ├── ingestion/            # Acquisition and cleaning
│   ├── chunking/             # Token-aware segmentation
│   ├── embeddings/           # Embedding and FAISS build
│   ├── retrieval/            # Dense, sparse, hybrid, reranking, relevance
│   ├── generation/           # Ollama, prompts, scope guard and schema
│   ├── evaluation/           # Benchmarking and dataset validation
│   ├── api/                  # FastAPI service
│   ├── frontend/             # HTTP client
│   └── monitoring/           # SQLite telemetry and aggregation
├── pages/1_Monitoring.py      # Streamlit monitoring page
├── tests/                    # Unit and contract tests
├── rag_pipeline.py           # RAG orchestration
├── streamlit_app.py          # Interactive assistant
├── pyproject.toml
└── uv.lock
```

## Limitations and future work

- Only six documentation pages were indexed in the evaluated corpus. The model can produce technically wrong or incomplete answers even when correct evidence exists.
- The 1.5B model trades answer quality for low local resource usage. The held-out test showed 60% fully correct answers despite 95% structured success.
- Relevance scores are ranking signals, not calibrated answer-confidence probabilities.
- Query rewriting was implemented and evaluated but disabled in the final configuration because the observed calibration gains did not justify the additional latency and answer-quality regressions.
- The interface stores display history in Streamlit session memory; each question is answered independently.
- Operational monitoring reports request outcomes and performance, not factual accuracy. Telemetry is best-effort, local, and stores no question/answer text.
- Local loopback serving has no authentication or remote-deployment hardening. No Snowflake account credentials are required.
- Future work: broader versioned corpus, stronger generator, claim-level verification, better multi-part question handling, and a new independent evaluation set.

## Data sources and attribution

The configured source material is official Snowflake documentation. Snowflake and its documentation are attributed to their respective owners. This is an independent learning project; it is not affiliated with or endorsed by Snowflake. Follow applicable documentation terms before redistribution. Raw HTML, extracted text, index metadata, and live logs should remain local unless redistribution rights are established. The code and aggregate experiment summaries can be shared independently of those corpus artifacts.


## Application Demo

### Interactive RAG Assistant

A local Streamlit interface for querying Snowflake documentation.

![Chatbot Home](docs/screenshots/chatbot_home.png)

### Source-Cited Responses

Hybrid retrieval and cross-encoder reranking provide relevant
documentation chunks to the local LLM. Users can inspect cited
evidence and response metrics.

![RAG Response](docs/screenshots/rag_response.png)

Citation ID validation does not guarantee factual accuracy
or answer completeness.

### Scope Checking and Abstention

The assistant abstains when requested account-specific
information is unavailable in the indexed documentation.

![Insufficient Context](docs/screenshots/insufficient_context.png)

### Operational Monitoring

SQLite-backed telemetry tracks request outcomes, response
latency, token usage, and citation validity.

![Monitoring Dashboard](docs/screenshots/monitoring_dashboard.png)

### REST API

FastAPI provides a documented REST endpoint with structured
responses and performance diagnostics.

![Swagger API](docs/screenshots/swagger_api.png)
