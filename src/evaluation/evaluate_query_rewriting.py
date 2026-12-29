"""Evaluate bounded query rewriting on weak calibration questions only.

    uv run python -m src.evaluation.evaluate_query_rewriting

Rewrites may call the local Ollama model; this experiment does not generate
final answers or use the held-out test split.
"""
import hashlib
import json
from pathlib import Path
from statistics import mean

import yaml

from src.evaluation.retrieval_metrics import score_at_k
from src.evaluation.validate_dataset import validate

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "logs" / "retrieval_evaluation_calibration.json"
CONFIG = ROOT / "configs" / "sources.yaml"
DATASET = ROOT / "data" / "evaluation"
METADATA = ROOT / "data" / "indexes" / "snowflake_metadata.jsonl"
K = 3
EXPECTED_SETTINGS = {
    "rejection_threshold": -9.6,
    "strong_threshold": 1.0,
    "min_chunk_score": -9.6,
    "max_context_chunks": 3,
}


def ids(chunks):
    return [chunk["chunk_id"] for chunk in chunks]


def candidate_recall(chunks, judgments):
    directly_relevant = {cid for cid, relevance in judgments.items() if relevance == 2}
    return len(set(ids(chunks)) & directly_relevant) / len(directly_relevant)


def result_row(question, outcome, qrels):
    before = outcome["initial_filter"]["results"]
    after = outcome["selected_context"]
    row = {
        "question_id": question["question_id"],
        "question": question["question"],
        "category": question["category"],
        "answerable": question["answerable"],
        "initial_status": outcome["initial_filter"]["relevance_status"],
        "final_status": outcome["final_filter"]["relevance_status"],
        "initial_top_score": outcome["initial_filter"]["top_reranker_score"],
        "final_top_score": outcome["final_filter"]["top_reranker_score"],
        "rewrite_attempted": outcome["rewrite_attempted"],
        "rewrite": outcome["rewrite"],
        "retry_attempted": outcome["retry_attempted"],
        "retry_status": outcome["retry_status"],
        "retry_error": outcome["retry_error"],
        "new_candidate_count": outcome["new_candidate_count"],
        "final_action": outcome["final_action"],
        "initial_context_ids": ids(before),
        "final_context_ids": ids(after),
        "initial_candidate_ids": ids(outcome["initial_ranking"]),
        "final_candidate_ids": ids(outcome["final_ranking"]),
        "retrieval_seconds": outcome["retrieval_seconds"],
        "rewrite_seconds": outcome["rewrite_seconds"],
        "total_seconds": outcome["adaptive_retrieval_seconds"],
        "initial_metrics_at_3": None,
        "final_metrics_at_3": None,
        "initial_candidate_recall": None,
        "final_candidate_recall": None,
    }
    if question["answerable"]:
        judgments = qrels[question["question_id"]]
        row["initial_metrics_at_3"] = score_at_k(ids(before), judgments, K)
        row["final_metrics_at_3"] = score_at_k(ids(after), judgments, K)
        row["initial_candidate_recall"] = candidate_recall(outcome["initial_ranking"], judgments)
        row["final_candidate_recall"] = candidate_recall(outcome["final_ranking"], judgments)
    return row


def summarize(rows):
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    summary = {
        "questions": len(rows), "answerable": len(answerable), "unanswerable": len(unanswerable),
        "rewrite_attempts": sum(r["rewrite_attempted"] for r in rows),
        "retry_attempts": sum(r["retry_attempted"] for r in rows),
        "queries_with_new_candidates": sum(r["new_candidate_count"] > 0 for r in rows),
        "answerable_routed_to_generation": sum(r["final_action"] == "generate" for r in answerable),
        "unanswerable_routed_to_generation": sum(r["final_action"] == "generate" for r in unanswerable),
        "mean_rewrite_seconds_all_queries": mean(r["rewrite_seconds"] for r in rows),
        "mean_total_seconds_all_queries": mean(r["total_seconds"] for r in rows),
    }
    if answerable:
        for label in ("initial", "final"):
            scores = [r[f"{label}_metrics_at_3"] for r in answerable]
            summary[f"{label}_context_metrics_at_3"] = {
                metric: round(mean(score[metric] for score in scores), 6)
                for metric in scores[0]
            }
            summary[f"{label}_candidate_recall"] = round(
                mean(r[f"{label}_candidate_recall"] for r in answerable), 6
            )
    return summary


def main():
    questions, qrels = validate(DATASET, metadata=METADATA)
    manifest = json.loads((DATASET / "dataset_manifest.json").read_text(encoding="utf-8"))
    cached = json.loads(REPORT.read_text(encoding="utf-8"))
    if cached["split"] != "calibration":
        raise ValueError("Only calibration data may be used for rewrite experiments")
    if (cached["dataset"]["corpus_metadata_checksum"] != manifest["corpus_metadata_checksum"]
            or cached["dataset"]["dataset_file_sha256"] != manifest["file_sha256"]):
        raise ValueError("Retrieval report does not match frozen dataset")
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if any(config["relevance"].get(k) != v for k, v in EXPECTED_SETTINGS.items()):
        raise ValueError("Apply the calibrated relevance settings in configs/sources.yaml first")

    from src.retrieval.relevance_filter import RelevanceFilter
    from rag_pipeline import SnowflakeRAG

    # Select weak cases using only the previous calibration scores and current
    # filter. Do not select by answerability or by any held-out test results.
    f = RelevanceFilter()
    calibration = {q["question_id"]: q for q in questions if q["split"] == "calibration"}
    cached_ids = [row["question_id"] for row in cached["per_question"]]
    if len(set(cached_ids)) != len(cached_ids) or set(cached_ids) != set(calibration):
        raise ValueError("Cached report does not contain exactly the calibration split")
    selected = []
    for row in cached["per_question"]:
        current = calibration[row["question_id"]]
        if current["question"] != row["question"]:
            raise ValueError(f"Cached report question mismatch: {row['question_id']}")
        ranking = row["methods"]["hybrid_reranked"]["ranking"]
        action = f.filter({
            "question": current["question"],
            "all_reranked_results": [
                {k: v for k, v in r.items() if k != "relevance"} for r in ranking
            ],
        })["next_action"]
        if action == "rewrite_query":
            selected.append(current)
    if not selected:
        raise ValueError("No weak calibration questions found")
    print(f"\nWeak calibration questions: {len(selected)}")
    print(f"Answerable: {sum(q['answerable'] for q in selected)}")
    print(f"Unanswerable: {sum(not q['answerable'] for q in selected)}")
    rag = SnowflakeRAG()
    rows = []
    for i, q in enumerate(selected, start=1):
        outcome = rag.adaptive.retrieve(q["question"])
        row = result_row(q, outcome, qrels)
        rows.append(row)
        print(f"\n[{i}/{len(selected)}] {q['question_id']} | {q['question']}")
        print("Rewrite:", row["rewrite"]["query"] if row["rewrite"] else None)
        print("Retry:", row["retry_status"], "| New candidates:", row["new_candidate_count"])
        if row["retry_error"]:
            print("Retry error:", row["retry_error"])
        print("Initial/final top score:", row["initial_top_score"], row["final_top_score"])
        print("Initial/final context IDs:", row["initial_context_ids"], row["final_context_ids"])
        print("Final action:", row["final_action"], "| Seconds:", row["total_seconds"])
    summary = summarize(rows)
    report = {
        "split": "calibration",
        "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        "dataset_version": manifest["dataset_version"],
        "corpus_metadata_checksum": manifest["corpus_metadata_checksum"],
        "selection": "Weak initial actions in cached calibration rankings under calibrated relevance configuration",
        "summary": summary,
        "per_question": rows,
        "limitations": "Retrieval and routing only; no final answers were generated. "
                       "Grade-2 judgments are provisional. The weak subset is small.",
    }
    output = ROOT / "logs" / "query_rewrite_calibration_results.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print("\nQUERY REWRITE EVALUATION SUMMARY")
    print(json.dumps(summary, indent=2))
    print("Results saved to:", output)


if __name__ == "__main__":
    main()
