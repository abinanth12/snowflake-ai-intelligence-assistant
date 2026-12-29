# RAG request monitoring

The new Streamlit Monitoring page shows persisted request-level operational metrics, with time filters and CSV export. The evaluated retrieval, prompt, model configuration, index and dataset are unchanged. Only the existing API wrapper is replaced.

## Install on Windows

Stop Uvicorn and Streamlit with Ctrl+C in their terminals. From the project root:
```powershell
Copy-Item src/api/main.py "$HOME\Downloads\rag_api_main_backup_$(Get-Date -Format yyyyMMdd_HHmmss).py"
Expand-Archive -Path "$HOME\Downloads\snowflake_rag_monitoring.zip" -DestinationPath . -Force
uv run python -m unittest discover -s tests -p test_monitoring.py -v
uv run python -m unittest discover -s tests -p test_api.py -v
```

The archive intentionally replaces src/api/main.py. Review other paths if you already created them. No additional dependencies beyond Python, FastAPI, and Streamlit (with pandas) are needed.

Restart Uvicorn and Streamlit in separate terminals, with Ollama already running.

```powershell
uv run uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```
```powershell
uv run streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Open http://127.0.0.1:8501, ask a few questions, then select Monitoring in the Streamlit page navigation. Refresh metrics to see new requests. The database is logs/rag_requests.sqlite3. Earlier requests cannot be reconstructed; monitoring starts after this update. The dashboard can continue to read saved metrics even when the API stops.

## What is measured

One row per POST /api/v1/ask request processed by this service, including HTTP 422 validation errors, 429 busy, 502 generation validation errors, 503 service failures and successful/abstained HTTP 200 responses. Health and docs calls are excluded.

Rows contain timestamps, random request IDs, outcome/HTTP status, timings, chunk counts, token counts, scope guard/rewrite flags and citation-ID validation where applicable. No question text, answer text, raw model output, source excerpts or exception text is stored in this database. Operational metrics do not establish semantic accuracy.

P95 is nearest-rank over recorded API latencies. API latency is measured through response preparation, before the telemetry write and network transfer. Unknown pipeline metrics are NULL, not zero. Citation validity is measured only for answered HTTP 200 responses with a recorded citation flag. The abstention rate is computed on answered/abstained HTTP 200 responses, not labeled answerability. Generation average is over requests with model calls and measured generation duration. Dashboard filters apply to the latest at most 5,000 rows.

The writer uses SQLite WAL and bounded timeouts. Telemetry is best-effort: disk errors are logged in the terminal without blocking the answer indefinitely or turning successful responses into errors. The database persists across service restarts. Abrupt process stops can lose events in progress. Retention is manual (no automatic deletion). For a small local demo that is sufficient.

Keep the database and SQLite sidecar files out of Git. Add this pattern to the project's .gitignore if logs/ is not already ignored:
```gitignore
logs/rag_requests.sqlite3*
```

Eight monitoring and eight existing API contract tests passed using mock pipelines and temporary SQLite databases. Dashboard Python was syntax-checked; live Streamlit rendering must be verified on the Windows laptop.
