"""Public API schemas; intentionally exclude raw prompts and retrieved context."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Annotated[str, StringConstraints(
        strip_whitespace=True, min_length=1, max_length=2000, strict=True
    )]


class Source(BaseModel):
    source_id: int
    chunk_id: str
    title: str
    section: str
    url: str
    similarity_score: float | None = None
    sparse_score: float | None = None
    rrf_score: float | None = None
    reranker_score: float | None = None
    excerpt: str


class Metrics(BaseModel):
    retrieval_seconds: float
    generation_seconds: float
    total_seconds: float
    context_chunks: int
    retrieved_chunks: int
    llm_call_count: int
    prompt_tokens: int
    generated_tokens: int
    rewrite_attempted: bool
    scope_guard_triggered: bool


class AskResponse(BaseModel):
    request_id: str
    question: str
    status: Literal["success", "insufficient_context"]
    answer: str
    sources: list[Source] = Field(default_factory=list)
    citation_ids_valid: bool | None = None
    metrics: Metrics


class HealthResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    service: str = "snowflake-ai-intelligence-assistant"
    version: str = "1.0.0"
