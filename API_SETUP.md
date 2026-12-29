# FastAPI serving layer

This adds an HTTP wrapper, not a new retriever or generator. Extract the package into your existing snowflake-ai-intelligence-assistant root. Do not replace the evaluated RAG files or change the settings. No test questions or labels are used by the server.

## PowerShell (from the project root)

```powershell
Expand-Archive -Path "$HOME\Downloads\snowflake_rag_api.zip" -DestinationPath .
uv add fastapi uvicorn
uv add --dev httpx
uv run python -m unittest discover -s tests -p test_api.py -v
```

The ZIP contains only new paths (`src/api`, `tests/test_api.py`, `API_SETUP.md`). If any already exist, inspect before copying, rather than overwrite.

Launch your existing Ollama service if it is not already running, then start:

```powershell
uv run uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Keep the server terminal open. In another PowerShell terminal:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"
$body = @{ question = "How can I reduce Snowflake warehouse costs?" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/v1/ask" -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 8
$body = @{ question = "What is the capital of France?" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/v1/ask" -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 8
```

Interactive OpenAPI documentation: http://127.0.0.1:8000/docs

## API contract

- GET /health: returns initialized readiness, not a continuous Ollama health probe.
- POST /api/v1/ask: accepts one trimmed non-empty question (max 2,000 characters).
- HTTP 200: successful structured answer or appropriate insufficient_context response. Returns cited snippets only, citation-ID validity, request ID, metrics.
- HTTP 422: invalid input.
- HTTP 429: one inference already in progress (single-worker, single-inference limit).
- HTTP 502: pipeline returned a generation/structure/citation validation failure.
- HTTP 503: initialization unavailable or runtime service failure.
- No authentication: intended for local loopback use only. Do not expose publicly.
- One worker loads the models once; do not use multiple workers on this laptop.
- No raw prompts, raw model responses or uncited context returned; exceptions hidden from clients.
- Citation-ID validity does not mean that the cited content actually supports a claim. The underlying model's correctness limitations are unchanged.
- The API does not connect to an actual Snowflake account, execute SQL, or perform live account analysis.

## Verification

Eight HTTP contract tests passed with synthetic mock pipeline outputs. Response serialization also passed against the 30 captured held-out pipeline outputs. Live Ollama integration must be verified on your computer using the commands above. No new model downloads are needed for this wrapper.
