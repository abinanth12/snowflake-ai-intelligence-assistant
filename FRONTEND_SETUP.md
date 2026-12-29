# Streamlit frontend

Extract the zip into the existing repository root after installing the API package. It adds only:
- streamlit_app.py
- src/frontend/__init__.py
- src/frontend/client.py
- tests/test_frontend_client.py
- FRONTEND_SETUP.md

If any path already exists, inspect it instead of overwriting.

## Install/test

From the project root in PowerShell:

```powershell
Expand-Archive -Path "$HOME\Downloads\snowflake_rag_frontend.zip" -DestinationPath .
uv add streamlit
uv run python -m unittest discover -s tests -p test_frontend_client.py -v
```

## Launch

Terminal 1 (keep running; make sure Ollama is running too):

```powershell
uv run uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Terminal 2, from the same project root:

```powershell
uv run streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Open http://127.0.0.1:8501

Test a documentation question (e.g. "How do resource monitors work?") and an unrelated question (e.g. "What is the capital of France?"). Check cited snippets, diagnostics, status, and appropriate abstention. The request timeout is 180 seconds; no automatic retry.

## Behavior and limitations

- This is a documentation-only application; it does not execute SQL or connect to live Snowflake account data.
- Each question is independent. The UI keeps session conversation history only for display; it does not send previous turns to the model.
- Exporting conversation history produces JSON on demand; the application does not automatically persist chat logs.
- The health endpoint checks initialization, not continuous downstream Ollama reachability.
- Citation-ID validation is not a factual-accuracy guarantee. Retrieval scores are ranking signals, not probabilities of correctness.
- One local API worker minimizes memory consumption. The frontend loads no model.
- Both services bind to loopback; no authentication or public deployment is provided.
- Eight client tests passed against a synthetic local HTTP server. The Streamlit source was syntax-checked, but the actual Streamlit UI and live local integration require testing on your Windows laptop.
