"""Replay the actual relevance filter on cached calibration retrieval rankings.

No embedding model or cross-encoder initialization, no LLM calls, and no edits
to configs/sources.yaml. Compare current settings with a proposed configuration.

    uv run python -m src.evaluation.evaluate_relevance
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "sources.yaml"
REPORT_PATH = ROOT / "logs" / "retrieval_evaluation_calibration.json"
ACTIONS = ("generate", "rewrite_query", "abstain")
SETTING_KEYS = (
    "rejection_threshold", "strong_threshold", "min_chunk_score", "max_context_chunks"
)
PROPOSED = {
    "rejection_threshold": -9.6,
    "strong_threshold": 1.0,
    "min_chunk_score": -9.6,
    "max_context_chunks": 3,
}


def filter_rows(relevance_filter, rows):
    """Replay production filter; attach judgments only after filtering."""
    evaluated = []
    for row in rows:
        ranking = row["methods"]["hybrid_reranked"]["ranking"]
        judgments = {item["chunk_id"]: item["relevance"] for item in ranking}
        # Do not pass ground-truth labels or answerability to the filter.
        response = {
            "question": row["question"],
            "all_reranked_results": [
                {key: value for key, value in item.items() if key != "relevance"}
                for item in ranking
            ],
        }
        filtered = relevance_filter.filter(response)
        action = filtered["next_action"]
        if action not in ACTIONS:
            raise ValueError(f"Unexpected filter action: {action}")
        if filtered["generation_allowed"] != (action == "generate"):
            raise ValueError("Inconsistent generation_allowed flag")
        context = [
            {
                "chunk_id": chunk["chunk_id"],
                "context_rank": chunk["context_rank"],
                "reranker_score": chunk["reranker_score"],
                "relevance": judgments[chunk["chunk_id"]],
            }
            for chunk in filtered["results"]
        ]
        evaluated.append({
            "question_id": row["question_id"],
            "question": row["question"],
            "category": row["category"],
            "answerable": row["answerable"],
            "top_reranker_score": filtered["top_reranker_score"],
            "relevance_status": filtered["relevance_status"],
            "next_action": action,
            "reason": filtered["reason"],
            "context_chunk_count": filtered["context_chunk_count"],
            "eligible_chunk_count": filtered["eligible_chunk_count"],
            "generation_allowed": filtered["generation_allowed"],
            "selected_context": context,
            "has_grade2_context": (
                any(c["relevance"] == 2 for c in context) if row["answerable"] else None
            ),
            "filtering_seconds": filtered["filtering_seconds"],
        })
    return evaluated


def summarize(rows):
    counts = {"answerable": Counter(), "unanswerable": Counter()}
    categories = defaultdict(Counter)
    for row in rows:
        group = "answerable" if row["answerable"] else "unanswerable"
        action = row["next_action"]
        counts[group][action] += 1
        categories[row["category"]][action] += 1
    answerable = [row for row in rows if row["answerable"]]
    unanswerable = [row for row in rows if not row["answerable"]]
    return {
        "answerable_actions": {a: counts["answerable"][a] for a in ACTIONS},
        "unanswerable_actions": {a: counts["unanswerable"][a] for a in ACTIONS},
        "actions_by_category": {
            cat: {a: c[a] for a in ACTIONS} for cat, c in sorted(categories.items())
        },
        "answerable_with_grade2_context": sum(row["has_grade2_context"] for row in answerable),
        "answerable_generate_with_grade2_context": sum(
            row["has_grade2_context"] and row["next_action"] == "generate" for row in answerable
        ),
        "answerable_rewrite_with_grade2_context": sum(
            row["has_grade2_context"] and row["next_action"] == "rewrite_query" for row in answerable
        ),
        "answerable_abstained_ids": [
            row["question_id"] for row in answerable if row["next_action"] == "abstain"
        ],
        "unanswerable_generate_ids": [
            row["question_id"] for row in unanswerable if row["next_action"] == "generate"
        ],
        "unanswerable_rewrite_ids": [
            row["question_id"] for row in unanswerable if row["next_action"] == "rewrite_query"
        ],
    }


def print_summary(label, settings, summary):
    print("\n" + "=" * 65)
    print(label.upper())
    print("Settings:", json.dumps(settings))
    print(f"{'Question type':<18}{'Generate':>12}{'Rewrite':>12}{'Abstain':>12}")
    for group in ("answerable", "unanswerable"):
        counts = summary[f"{group}_actions"]
        print(f"{group:<18}{counts['generate']:>12}{counts['rewrite_query']:>12}{counts['abstain']:>12}")
    print("Answerable with grade-2 context:", summary["answerable_with_grade2_context"])
    print("Answerable abstained IDs:", summary["answerable_abstained_ids"])
    print("Unanswerable generate IDs:", summary["unanswerable_generate_ids"])
    print("Unanswerable rewrite IDs:", summary["unanswerable_rewrite_ids"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--candidate-reject", type=float, default=PROPOSED["rejection_threshold"])
    parser.add_argument("--candidate-strong", type=float, default=PROPOSED["strong_threshold"])
    parser.add_argument("--candidate-min-chunk", type=float, default=PROPOSED["min_chunk_score"])
    parser.add_argument("--candidate-context", type=int, default=PROPOSED["max_context_chunks"])
    args = parser.parse_args()

    raw_report = args.report.read_bytes()
    report = json.loads(raw_report)
    if report["split"] != "calibration":
        parser.error("Configuration comparison must use calibration data only")
    if not report["per_question"]:
        parser.error("No questions in report")

    raw_config = args.config.read_bytes()
    config = yaml.safe_load(raw_config)
    current = {key: config["relevance"][key] for key in SETTING_KEYS}
    proposed = {
        "rejection_threshold": args.candidate_reject,
        "strong_threshold": args.candidate_strong,
        "min_chunk_score": args.candidate_min_chunk,
        "max_context_chunks": args.candidate_context,
    }
    same_config = report["dataset"]["config_sha256"] == hashlib.sha256(raw_config).hexdigest()
    if not same_config:
        print("WARNING: current config checksum differs from retrieval report. "
              "This replay compares filters over stored scores; "
              "verify the retrieval settings were not changed.")
    print("Replaying existing calibration scores. No retrieval or LLM calls.")

    from src.retrieval.relevance_filter import RelevanceFilter

    comparisons = {}
    # Filter loads only the config; its imported models are not instantiated.
    # Supply only the relevance block to the temporary config: no other settings
    # or potential secrets are copied, and the original file is left unchanged.
    with TemporaryDirectory() as tmp:
        for label, settings in (("current", current), ("proposed", proposed)):
            path = Path(tmp) / f"{label}.yaml"
            path.write_text(yaml.safe_dump({"relevance": settings}), encoding="utf-8")
            relevance_filter = RelevanceFilter(config_path=path)
            rows = filter_rows(relevance_filter, report["per_question"])
            summary = summarize(rows)
            comparisons[label] = {"settings": settings, "summary": summary, "per_question": rows}
            print_summary(label, settings, summary)

    output = {
        "split": report["split"],
        "question_count": len(report["per_question"]),
        "retrieval_report_sha256": hashlib.sha256(raw_report).hexdigest(),
        "config_matched_retrieval_report": same_config,
        "dataset": report["dataset"],
        "comparison": comparisons,
        "limitations": [
            "Filter actions are not final answer or abstention quality.",
            "A rewrite action does not imply a rewrite was executed.",
            "Grade-2 evidence counts use the frozen provisional labels; a multi-part question may need more evidence.",
            "Stored rankings are reused; no new retrieval or LLM calls are made.",
        ],
    }
    path = args.report.parent / "relevance_filter_evaluation_calibration.json"
    path.write_text(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print("\nEvaluation report:", path)
    print("Original config unchanged.")


if __name__ == "__main__":
    main()
