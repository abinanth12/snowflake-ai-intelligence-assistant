"""Lightweight HTTP client. No model loads or retrieval in the frontend."""
import http.client
import json
from socket import timeout as SocketTimeout
from pydantic import ValidationError

from src.api.schemas import AskRequest, AskResponse, HealthResponse


class APIError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class RAGClient:
    """Connect exclusively to the local backend; configurable port for tests."""

    def __init__(self, port: int = 8000, ask_timeout: float = 180):
        self.port = port
        self.ask_timeout = ask_timeout

    def _request(self, method: str, path: str, timeout: float, payload=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            body = json.dumps(payload).encode("utf-8") if payload is not None else None
            connection.request(method, path, body=body, headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
            })
            response = connection.getresponse()
            status = response.status
            if not 200 <= status < 300:
                messages = {
                    422: "The question was rejected. Enter 1–2,000 characters.",
                    429: "The assistant is busy. Wait a few seconds and ask again.",
                    502: "The model could not produce a validated answer. Try rephrasing.",
                    503: "The RAG service is unavailable. Check Uvicorn and Ollama.",
                }
                raise APIError(messages.get(status, f"The backend returned HTTP {status}."), status)
            # Bound response size before parsing; the API normally returns only a few KB.
            raw = response.read(1_000_001)
            if len(raw) > 1_000_000:
                raise APIError("Backend response exceeds the expected size.")
            try:
                return json.loads(raw)
            except (UnicodeError, ValueError) as exc:
                raise APIError("The backend did not return valid JSON.") from exc
        except (TimeoutError, SocketTimeout) as exc:
            raise APIError("The backend timed out. It may still be generating; wait before retrying.") from exc
        except (OSError, http.client.HTTPException) as exc:
            raise APIError("Cannot reach the local RAG API. Start Uvicorn on port 8000.") from exc
        finally:
            connection.close()

    def health(self) -> HealthResponse:
        result = self._request("GET", "/health", timeout=3)
        try:
            return HealthResponse.model_validate(result)
        except ValidationError as exc:
            raise APIError("Unexpected health response from the backend.") from exc

    def ask(self, question: str) -> AskResponse:
        try:
            request = AskRequest(question=question)
        except ValidationError as exc:
            raise APIError("Enter a question containing 1–2,000 characters.", 422) from exc
        result = self._request(
            "POST", "/api/v1/ask", self.ask_timeout, request.model_dump()
        )
        try:
            return AskResponse.model_validate(result)
        except ValidationError as exc:
            raise APIError("The backend returned an invalid answer format.") from exc
