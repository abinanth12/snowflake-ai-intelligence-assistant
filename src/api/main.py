"""Single-process API wrapper around the frozen SnowflakeRAG pipeline."""
import logging
from pathlib import Path
import sqlite3
from contextlib import asynccontextmanager
from threading import Lock
from time import perf_counter
from typing import Callable
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from src.monitoring.store import DEFAULT_DB, TelemetryStore, OUTCOMES

from src.api.schemas import AskRequest, AskResponse, HealthResponse, Metrics, Source

logger = logging.getLogger(__name__)


def load_rag():
    # Keep model loading out of module import; the lifespan initializes once.
    from rag_pipeline import SnowflakeRAG
    return SnowflakeRAG()


def to_public_response(result: dict, request_id: str) -> AskResponse:
    status = result["status"]
    success = status == "success"
    context = {chunk["chunk_id"]: chunk for chunk in result["retrieved_context"]}
    sources = [
        Source(**source, excerpt=context[source["chunk_id"]]["text"])
        for source in result["sources"]
    ] if success else []
    return AskResponse(
        request_id=request_id,
        question=result["question"],
        status=status,
        answer=result["answer"],
        sources=sources,
        citation_ids_valid=result["citation_validation"]["valid"] if success else None,
        metrics=Metrics(**{key: result[key] for key in Metrics.model_fields}),
    )


def create_app(rag_factory: Callable = load_rag, telemetry_path: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Fail startup if the index, config, or Ollama probe cannot initialize.
        app.state.rag = rag_factory()
        app.state.inference_lock = Lock()
        logger.info("RAG initialized")
        app.state.telemetry = TelemetryStore(telemetry_path) if telemetry_path is not None else None
        if app.state.telemetry:
            try:
                app.state.telemetry.initialize()
            except (OSError, sqlite3.Error) as exc:
                logger.warning("Telemetry initialization failed: %s", type(exc).__name__)

        try:
            yield
        finally:
            app.state.rag = None

    app = FastAPI(
        title="Snowflake AI Intelligence Assistant",
        version="1.0.0",
        description="Local documentation-only RAG. Valid citation IDs do not establish factual accuracy.",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def measure_request(request: Request, call_next):
        if request.method != "POST" or request.url.path != "/api/v1/ask":
            return await call_next(request)
        request.state.request_id = str(uuid4())
        request.state.metrics = {}
        request.state.outcome = None
        start = perf_counter()
        http_status = 500
        try:
            response = await call_next(request)
            http_status = response.status_code
            response.headers["X-Request-ID"] = request.state.request_id
            return response
        finally:
            store = getattr(request.app.state, "telemetry", None)
            if store is not None:
                elapsed = perf_counter() - start
                fallback = {
                    422: "invalid_input", 429: "busy", 502: "generation_failed",
                    503: "service_unavailable",
                }.get(http_status, "server_error")
                outcome = request.state.outcome if http_status in (200, 502) else fallback
                if outcome not in OUTCOMES:
                    outcome = fallback
                try:
                    # No request body, prompt, answer, excerpt or error text is persisted.
                    await run_in_threadpool(
                        store.record, request.state.request_id, http_status,
                        outcome, elapsed, request.state.metrics
                    )
                except (OSError, sqlite3.Error, ValueError, TypeError) as exc:
                    logger.warning("Telemetry write failed: %s", type(exc).__name__)

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request):
        ready = getattr(request.app.state, "rag", None) is not None
        payload = HealthResponse(status="ready" if ready else "not_ready")
        if not ready:
            return JSONResponse(status_code=503, content=payload.model_dump())
        return payload

    @app.post("/api/v1/ask", response_model=AskResponse)
    def ask(payload: AskRequest, request: Request):
        request_id = request.state.request_id
        rag = getattr(request.app.state, "rag", None)
        if rag is None:
            raise HTTPException(status_code=503, detail={
                "request_id": request_id, "message": "RAG is not initialized."
            })
        # Only one inference at once on an 8 GB laptop. Fail fast rather than
        # accumulate concurrent model requests or block the health endpoint.
        lock = request.app.state.inference_lock
        if not lock.acquire(blocking=False):
            raise HTTPException(status_code=429, headers={"Retry-After": "2"}, detail={
                "request_id": request_id, "message": "Assistant is busy. Retry shortly."
            })
        start = perf_counter()
        try:
            result = rag.ask(payload.question)
            status = result["status"]
            request.state.outcome = status if status in OUTCOMES else "generation_failed"
            request.state.metrics = {key: result.get(key) for key in Metrics.model_fields}
            # Citation validity is meaningful only when an answer is successfully returned.
            if status == "success":
                request.state.metrics["citation_ids_valid"] = result.get("citation_validation", {}).get("valid")

            if status not in ("success", "insufficient_context"):
                logger.warning("request_id=%s status=%s", request_id, status)
                raise HTTPException(status_code=502, detail={
                    "request_id": request_id, "status": status,
                    "message": "The assistant could not produce a validated response."
                })
            response = to_public_response(result, request_id)
            logger.info("request_id=%s status=%s latency_s=%.3f",
                        request_id, status, perf_counter() - start)
            return response
        except HTTPException:
            raise
        except Exception as exc:
            # Do not send raw model output, prompts, traceback or local paths.
            # Log exception type only, without question/answer content.
            logger.error("request_id=%s error_type=%s", request_id, type(exc).__name__)
            raise HTTPException(status_code=503, detail={
                "request_id": request_id,
                "message": "The RAG service could not complete the request."
            }) from exc
        finally:
            lock.release()

    return app


app = create_app(telemetry_path=DEFAULT_DB)
