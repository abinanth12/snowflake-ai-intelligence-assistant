"""Evaluate the current RAG pipeline on one split; calibration is the default.

    uv run python -m src.evaluation.evaluate_end_to_end --split calibration
    # Run held-out only after configuration is frozen and approved:
    # uv run python -m src.evaluation.evaluate_end_to_end --split test --confirm-frozen
"""
import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

import yaml

from src.evaluation.validate_dataset import validate

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data" / "evaluation"
METADATA = ROOT / "data" / "indexes" / "snowflake_metadata.jsonl"
CONFIG = ROOT / "configs" / "sources.yaml"
LOGS = ROOT / "logs"


def rate(n, d):
    return round(n / d, 6) if d else None


def evaluate_one(rag, question, qrels):
    start = time.perf_counter()
    try:
        # Gold answers and relevance labels are never passed to the RAG system.
        result = rag.ask(question["question"])
    except (RuntimeError, OSError, ValueError) as error:
        result = {
            "question": question["question"],
            "answer": "", "status": "pipeline_error", "error": str(error),
            "scope_guard_triggered": False, "retrieved_context": [], "sources": [],
            "citation_validation": {"valid": False}, "llm_call_count": None, "llm_called": None,
            "answer_llm_called": None, "rewrite_attempted": None,
            "total_seconds": round(time.perf_counter() - start, 4),
            "retrieval_seconds": None, "generation_seconds": None,
        }

    judgments = qrels.get(question["question_id"], {})
    selected_direct = [
        chunk["chunk_id"] for chunk in result.get("retrieved_context", [])
        if judgments.get(chunk["chunk_id"]) == 2
    ]
    cited_direct = [
        source["chunk_id"] for source in result.get("sources", [])
        if judgments.get(source["chunk_id"]) == 2
    ]
    return {
        "question_id": question["question_id"], "category": question["category"],
        "question": question["question"], "answerable": question["answerable"],
        "expected_action": question["expected_action"],
        "reference_answer": question["reference_answer"],
        "selected_grade2_chunk_ids": selected_direct if question["answerable"] else None,
        "cited_grade2_chunk_ids": cited_direct if question["answerable"] else None,
        "response": result,
    }


def summarize(rows):
    a = [r for r in rows if r["answerable"]]
    u = [r for r in rows if not r["answerable"]]
    successes = [r for r in rows if r["response"]["status"] == "success"]
    answerable_successes = [r for r in successes if r["answerable"]]
    answered_unanswerable = [r for r in successes if not r["answerable"]]
    abstain = lambda r: r["response"]["status"] == "insufficient_context"
    guard = lambda r: r["response"].get("scope_guard_triggered", False)
    total_latencies = [r["response"]["total_seconds"] for r in rows]
    answered_latencies = [r["response"]["total_seconds"] for r in rows
                          if r["response"].get("answer_llm_called") is True]
    return {
        "questions": len(rows),
        "answerable": len(a), "unanswerable": len(u),
        "status_counts": dict(Counter(r["response"]["status"] for r in rows)),
        "answerable_structured_success_count": len(answerable_successes),
        "answerable_structured_success_rate": rate(len(answerable_successes), len(a)),
        "answerable_abstention_count": sum(abstain(r) for r in a),
        "unanswerable_abstention_count": sum(abstain(r) for r in u),
        "unanswerable_abstention_rate": rate(sum(abstain(r) for r in u), len(u)),
        "unanswerable_structured_success_ids": [r["question_id"] for r in answered_unanswerable],
        "unanswerable_structured_success_count": len(answered_unanswerable),
        "scope_guard_answerable_ids": [r["question_id"] for r in a if guard(r)],
        "scope_guard_unanswerable_ids": [r["question_id"] for r in u if guard(r)],
        "out_of_domain_abstention_count": sum(abstain(r) for r in u if r["category"] == "out_of_domain"),
        "in_domain_unanswerable_abstention_count": sum(abstain(r) for r in u if r["category"] == "in_domain_unanswerable"),
        "valid_citation_rate_among_structured_successes": rate(
            sum(r["response"].get("citation_validation", {}).get("valid", False) for r in successes),
            len(successes),
        ),
        "answerable_with_grade2_context_count": sum(bool(r["selected_grade2_chunk_ids"]) for r in a),
        "answerable_success_with_grade2_citation_count": sum(bool(r["cited_grade2_chunk_ids"]) for r in answerable_successes),
        "mean_total_latency_seconds": round(mean(total_latencies), 6) if total_latencies else None,
        "mean_total_latency_seconds_answer_llm_called": round(mean(answered_latencies), 6) if answered_latencies else None,
        "known_llm_call_attempts": sum(r["response"].get("llm_call_count") or 0 for r in rows),
        "unknown_call_counts_due_to_errors": sum(r["response"].get("llm_call_count") is None for r in rows),
        "queries_with_answer_llm_call": sum(r["response"].get("answer_llm_called") is True for r in rows),
        "queries_with_rewrite": sum(r["response"].get("rewrite_attempted") is True for r in rows),
    }


def write_review(rows, output):
    fields = ["question_id", "category", "question", "reference_answer", "expected_action",
              "status", "answer", "scope_guard_triggered", "citation_ids_valid",
              "cited_chunk_ids", "cited_evidence", "correctness_0_1_2",
              "claim_grounding_labels", "review_notes"]
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            response = r["response"]
            context = {c["chunk_id"]: c for c in response.get("retrieved_context", [])}
            sources = response.get("sources", [])
            evidence = "\n\n".join(
                f"[{s['source_id']}] {context[s['chunk_id']]['text']}"
                for s in sources if s["chunk_id"] in context
            )
            writer.writerow({
                "question_id": r["question_id"], "category": r["category"], "question": r["question"],
                "reference_answer": r["reference_answer"], "expected_action": r["expected_action"],
                "status": response["status"], "answer": response.get("answer", ""),
                "scope_guard_triggered": response.get("scope_guard_triggered", False),
                "citation_ids_valid": response.get("citation_validation", {}).get("valid", False),
                "cited_chunk_ids": ";".join(s["chunk_id"] for s in sources), "cited_evidence": evidence,
                "correctness_0_1_2": "", "claim_grounding_labels": "", "review_notes": "",
            })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("calibration", "test"), default="calibration")
    parser.add_argument("--confirm-frozen", action="store_true",
                        help="Confirm the configuration is frozen before using the held-out test split")
    args = parser.parse_args()
    if args.split == "test" and not args.confirm_frozen:
        parser.error("Held-out test is locked until you explicitly confirm the configuration is frozen")
    questions, qrels = validate(DATASET, metadata=METADATA)
    selected = [q for q in questions if q["split"] == args.split]
    manifest = json.loads((DATASET / "dataset_manifest.json").read_text(encoding="utf-8"))
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    # Reproduce the calibrated filter and the selected no-rewrite architecture.
    expected = {"rejection_threshold": -9.6, "strong_threshold": 1.0,
                "min_chunk_score": -9.6, "max_context_chunks": 3}
    if any(config["relevance"].get(k) != v for k, v in expected.items()):
        raise ValueError("Apply the calibrated relevance settings first")
    if config["rag"].get("enable_query_rewrite", False) is not False:
        raise ValueError("Disable rewriting for the revised baseline (rag.enable_query_rewrite: false)")

    from rag_pipeline import SnowflakeRAG
    rag = SnowflakeRAG()
    print(f"\nLIVE END-TO-END {args.split.upper()} EVALUATION: {len(selected)} questions")
    print(f"Query rewriting enabled: {rag.adaptive.enable_query_rewrite}")
    rows = []
    for i, question in enumerate(selected, 1):
        row = evaluate_one(rag, question, qrels)
        rows.append(row)
        result = row["response"]
        print(f"[{i:02d}/{len(selected):02d}] {row['question_id']} | {row['category']} | "
              f"status={result['status']} | scope_guard={result.get('scope_guard_triggered', False)} | "
              f"llm_calls={result.get('llm_call_count')} | {result['total_seconds']:.3f}s", flush=True)
    summary = summarize(rows)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(), "split": args.split,
        "dataset_version": manifest["dataset_version"],
        "corpus_metadata_checksum": manifest["corpus_metadata_checksum"],
        "dataset_file_sha256": manifest["file_sha256"],
        "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        "code_sha256": {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in ["rag_pipeline.py", "src/generation/scope_guard.py",
                         "src/generation/prompt_builder.py", "src/retrieval/adaptive_retriever.py",
                         "src/generation/response_schema.py", "src/retrieval/relevance_filter.py",
                         "src/retrieval/reranker.py", "src/retrieval/hybrid_retriever.py",
                         "src/retrieval/retriever.py", "src/retrieval/bm25_retriever.py"]
        },
        "model": config["generation"]["model_name"],
        "query_rewriting_enabled": rag.adaptive.enable_query_rewrite,
        "summary": summary,
        "per_question": rows,
        "limitations": [
            "Structural success is not answer correctness.",
            "Citation IDs and matching relevance labels are not claim-entailment verification.",
            "Scope guard is a heuristic calibrated on a small dataset; held-out results are needed.",
            "Live end-to-end timing includes retrieval/generation, unlike the earlier cached evaluation.",
        ],
    }
    LOGS.mkdir(parents=True, exist_ok=True)
    output = LOGS / f"reliable_rag_{args.split}_results.json"
    review = LOGS / f"reliable_rag_{args.split}_review.csv"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    write_review(rows, review)
    print("\nEND-TO-END SUMMARY")
    print(json.dumps(summary, indent=2))
    print("Results:", output)
    print("Manual review:", review)


if __name__ == "__main__":
    main()
