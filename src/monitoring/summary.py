"""Metric definitions and aggregation; usable without Streamlit."""
from collections import Counter
from math import ceil
from statistics import mean


def summarize(rows):
    total = len(rows)
    answered = [row for row in rows if row["http_status"] == 200 and row["outcome"] == "success"]
    abstained = [row for row in rows if row["http_status"] == 200 and row["outcome"] == "insufficient_context"]
    errors = [row for row in rows if row["http_status"] >= 400]
    latencies = sorted(row["http_seconds"] for row in rows)
    valid = sum(row["citation_ids_valid"] == 1 for row in answered)
    citation_measured = sum(row["citation_ids_valid"] is not None for row in answered)
    generated = [row for row in rows if (row["llm_call_count"] or 0) > 0 and row["generation_seconds"] is not None]
    retrieved = [row["retrieval_seconds"] for row in rows if row["retrieval_seconds"] is not None and row["scope_guard_triggered"] != 1]
    tokens = [row for row in rows if row["prompt_tokens"] is not None and row["generated_tokens"] is not None]
    return {
        "total": total, "answered": len(answered), "abstained": len(abstained), "errors": len(errors),
        "abstention_rate": len(abstained)/(len(answered)+len(abstained)) if answered or abstained else None,
        "mean_http_seconds": mean(latencies) if latencies else None,
        "p95_http_seconds": latencies[ceil(0.95*len(latencies))-1] if latencies else None,
        "mean_generation_seconds": mean(row["generation_seconds"] for row in generated) if generated else None,
        "mean_retrieval_seconds": mean(retrieved) if retrieved else None,
        "citation_valid": valid, "citation_measured": citation_measured,
        "citation_id_rate": valid/citation_measured if citation_measured else None,
        "scope_guard_count": sum(row["scope_guard_triggered"] == 1 for row in rows),
        "prompt_tokens": sum(row["prompt_tokens"] for row in tokens),
        "generated_tokens": sum(row["generated_tokens"] for row in tokens),
        "token_measured_requests": len(tokens),
        "outcome_counts": dict(Counter(row["outcome"] for row in rows))
    }
