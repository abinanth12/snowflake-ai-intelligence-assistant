"""Adaptive Snowflake RAG: bounded query rewrite, grounded structured generation."""
import json
import time
from pathlib import Path

import yaml

from src.retrieval.reranker import SnowflakeReranker
from src.retrieval.relevance_filter import RelevanceFilter
from src.retrieval.adaptive_retriever import AdaptiveRetriever
from src.generation.ollama_client import OllamaClient
from src.generation.query_rewriter import QueryRewriter
from src.generation.scope_guard import QuestionScopeGuard, ACCOUNT_DATA_UNAVAILABLE
from src.generation.prompt_builder import build_prompt, validate_citations, INSUFFICIENT_CONTEXT
from src.generation.response_schema import build_response_schema, parse_response, render_answer

ROOT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = ROOT_DIR / "configs" / "sources.yaml"


class SnowflakeRAG:
    def __init__(self):
        self.config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
        self.rag_settings = self.config["rag"]
        self.llm = OllamaClient(self.config["generation"])
        self.llm.health_check()
        print("Ollama health check: PASS")
        self.retriever = SnowflakeReranker()
        self.relevance_filter = RelevanceFilter()
        self.adaptive = AdaptiveRetriever(
            self.retriever, self.relevance_filter, QueryRewriter(self.llm),
            enable_query_rewrite=self.rag_settings.get("enable_query_rewrite", False),
        )
        print("Query rewriting enabled:", self.adaptive.enable_query_rewrite)
        print("Reliable Snowflake RAG initialized successfully")

    def ask(self, question):
        start = time.perf_counter()
        question = question.strip()
        scope = QuestionScopeGuard.classify(question)
        if scope["blocked"]:
            # Documentation-only scope decision before retrieval and LLM calls.
            return {
                "question": question, "answer": ACCOUNT_DATA_UNAVAILABLE,
                "status": "insufficient_context", "scope_decision": scope,
                "scope_guard_triggered": True,
                "retrieved_chunks": 0, "context_chunks": 0, "retrieved_context": [],
                "initial_candidate_count": 0, "retry_candidate_count": 0, "new_candidate_count": 0,
                "initial_relevance_status": "not_run", "final_relevance_status": "not_run",
                "initial_top_reranker_score": None, "final_top_reranker_score": None,
                "initial_action": "abstain", "final_action": "abstain", "routing_reason": scope["reason"],
                "rewrite_attempted": False, "rewritten_query": None, "rewrite": None,
                "retry_attempted": False, "retry_status": "scope_guard", "retry_error": None,
                "retrieval_seconds": 0.0, "rewrite_seconds": 0.0, "adaptive_retrieval_seconds": 0.0,
                "llm_called": False, "llm_call_count": 0, "answer_llm_called": False,
                "generation_seconds": 0.0, "prompt_tokens": 0, "generated_tokens": 0,
                "tokens_per_second": 0, "completion_reason": None, "sources": [],
                "raw_response": None, "structured_response": None, "structured_error": None,
                "citation_validation": validate_citations("", []),
                "total_seconds": round(time.perf_counter() - start, 4),
            }
        adaptive = self.adaptive.retrieve(question)
        question = adaptive["question"]
        chunks = adaptive["selected_context"]
        initial_filter = adaptive["initial_filter"]
        final_filter = adaptive["final_filter"]
        rewrite = adaptive["rewrite"]
        # Report call attempts separately from successful answer generation.
        rewrite_calls = int(adaptive["rewrite_attempted"])
        base = {
            "question": question,
            "scope_decision": scope,
            "scope_guard_triggered": False,
            "retrieved_chunks": len(adaptive["final_ranking"]),
            "context_chunks": len(chunks),
            "retrieved_context": chunks,
            "initial_candidate_count": adaptive["initial_candidate_count"],
            "retry_candidate_count": adaptive["retry_candidate_count"],
            "new_candidate_count": adaptive["new_candidate_count"],
            "initial_relevance_status": initial_filter["relevance_status"],
            "final_relevance_status": final_filter["relevance_status"],
            "initial_top_reranker_score": initial_filter["top_reranker_score"],
            "final_top_reranker_score": final_filter["top_reranker_score"],
            "initial_action": initial_filter["next_action"],
            "final_action": adaptive["final_action"],
            "routing_reason": adaptive["routing_reason"],
            "rewrite_attempted": adaptive["rewrite_attempted"],
            "rewritten_query": rewrite["query"] if rewrite else None,
            "rewrite": rewrite,
            "retry_attempted": adaptive["retry_attempted"],
            "retry_status": adaptive["retry_status"],
            "retry_error": adaptive["retry_error"],
            "retrieval_seconds": adaptive["retrieval_seconds"],
            "rewrite_seconds": adaptive["rewrite_seconds"],
            "adaptive_retrieval_seconds": adaptive["adaptive_retrieval_seconds"],
            "llm_called": bool(rewrite_calls),
            "llm_call_count": rewrite_calls,
            "answer_llm_called": False,
            "generation_seconds": 0,
            "prompt_tokens": 0,
            "generated_tokens": 0,
            "tokens_per_second": 0,
            "completion_reason": None,
            "sources": [],
            "raw_response": None,
            "structured_response": None,
            "structured_error": None,
            "citation_validation": validate_citations("", chunks),
        }
        if not chunks:
            base.update({
                "answer": INSUFFICIENT_CONTEXT,
                "status": "insufficient_context",
                "total_seconds": round(time.perf_counter() - start, 4),
            })
            return base

        # Never use the rewritten query as the user's answer question.
        prompt = build_prompt(question, chunks, self.rag_settings["max_answer_words"])
        schema = build_response_schema(len(chunks))
        schema["properties"]["claims"]["maxItems"] = 2
        generation = self.llm.generate(prompt, response_schema=schema)
        raw = generation["answer"]
        structured = None
        error = None
        try:
            structured = parse_response(raw, len(chunks))
            if len(structured.claims) > 2:
                raise ValueError("At most two claims are permitted")
            # The renderer, not claim text, owns citation markers.
            import re
            if any(re.search(r"\[\d+\]", claim.text) for claim in structured.claims):
                raise ValueError("Claim text contains inline citation markers")
            answer = render_answer(structured)
        except ValueError as exc:
            error = str(exc)
            answer = "Unable to generate a valid structured answer."

        citations = validate_citations(answer, chunks)
        if generation["completion_reason"] == "length":
            status = "truncated_response"
        elif error is not None:
            status = "structured_validation_failed"
        elif structured.status == "insufficient_context":
            status = "insufficient_context"
        elif not citations["valid"]:
            status = "citation_validation_failed"
        elif sum(len(claim.text.split()) for claim in structured.claims) > self.rag_settings["max_answer_words"]:
            status = "word_limit_exceeded"
        else:
            status = "success"

        # Keep failures in diagnostics, not as a seemingly validated answer.
        if status not in ("success", "insufficient_context"):
            answer = "Unable to generate a valid structured answer."
        base.update({
            "answer": answer,
            "status": status,
            "sources": citations["sources"] if status == "success" else [],
            "citation_validation": citations,
            "raw_response": raw,
            "structured_error": error,
            "structured_response": structured.model_dump() if structured is not None else None,
            "generation_seconds": generation["generation_seconds"],
            "prompt_tokens": generation["prompt_tokens"],
            "generated_tokens": generation["generated_tokens"],
            "tokens_per_second": generation["tokens_per_second"],
            "completion_reason": generation["completion_reason"],
            "model": generation["model"],
            "answer_llm_called": True,
            "llm_called": True,
            "llm_call_count": rewrite_calls + 1,
            "total_seconds": round(time.perf_counter() - start, 4),
        })
        return base


def display_response(response):
    print("\n" + "=" * 70)
    print("QUESTION:", response["question"])
    print("SCOPE:", response["scope_decision"]["decision"])
    print("INITIAL:", response["initial_relevance_status"], "|", response["initial_action"])
    if response["rewrite_attempted"]:
        print("REWRITTEN QUERY:", response["rewritten_query"])
        print("RETRY:", response["retry_status"], "| new candidates:", response["new_candidate_count"])
    print("FINAL:", response["final_relevance_status"], "|", response["final_action"])
    print("ANSWER:\n", response["answer"])
    print("STATUS:", response["status"])
    for source in response["sources"]:
        print(f"[{source['source_id']}] {source['title']} | {source['section']}")
        print("URL:", source["url"])
        if source["reranker_score"] is not None:
            print("Cross-encoder score:", round(source["reranker_score"], 6))
        if source["similarity_score"] is not None:
            print("Dense similarity:", round(source["similarity_score"], 6))
    for key in ("context_chunks", "retrieval_seconds", "rewrite_seconds",
                "generation_seconds", "total_seconds", "llm_call_count"):
        print(f"{key}: {response[key]}")
    print("Citation IDs valid:", response["citation_validation"]["valid"])
    if response["structured_error"]:
        print("Structured validation error:", response["structured_error"])


def main():
    rag = SnowflakeRAG()
    # Development smoke tests, not held-out evaluation questions.
    questions = [
        "How can I reduce Snowflake warehouse costs?",
        "How does auto-suspend work?",
        "Who won the FIFA World Cup in 2022?",
    ]
    results = []
    for question in questions:
        response = rag.ask(question)
        display_response(response)
        results.append(response)
    output_path = ROOT_DIR / "logs" / "reliable_rag_smoke_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()
