"""Evaluate dense, BM25, RRF hybrid, and hybrid + cross-encoder retrieval.

Run from the project root:
    uv run python -m src.evaluation.evaluate_retrieval --split calibration

No LLM calls or changes to retriever configuration. The test split is opt-in.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter

from src.evaluation.retrieval_metrics import score_at_k
from src.evaluation.validate_dataset import validate, read_jsonl

ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "data" / "evaluation"
METADATA_PATH = ROOT / "data" / "indexes" / "snowflake_metadata.jsonl"
CONFIG_PATH = ROOT / "configs" / "sources.yaml"
KS = (1, 3, 5)
METHODS = ("dense", "bm25", "hybrid", "hybrid_reranked")
METRICS = ("precision", "recall", "reciprocal_rank", "hit_rate", "ndcg")
SCORE_FIELDS = ("similarity_score", "score", "dense_score", "sparse_score",
                "rrf_score", "reranker_score")
WARMUP_QUESTION = "How can I reduce Snowflake warehouse costs?"


def finite_float(value):
    """Convert numpy scalar values to JSON-safe finite Python floats."""
    if value is None:
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Non-finite score or latency: {value}")
    return result


def compact_ranking(results, known_ids, judgments=None):
    """Keep an auditable ranked list without duplicating the corpus text."""
    compact = []
    seen = set()
    for rank, result in enumerate(results, start=1):
        cid = result["chunk_id"]
        if cid not in known_ids:
            raise ValueError(f"Unknown chunk ID returned by retriever: {cid}")
        if cid in seen:
            raise ValueError(f"Duplicate chunk ID in returned ranking: {cid}")
        seen.add(cid)
        row = {
            "rank": rank,
            "chunk_id": cid,
            "document_id": result.get("document_id"),
            "section": result.get("section"),
            # None means answerability is evaluated separately, not grade 0.
            "relevance": judgments.get(cid, 0) if judgments is not None else None,
        }
        for field in SCORE_FIELDS:
            if field in result:
                row[field] = finite_float(result[field])
        for field in ("dense_rank", "sparse_rank", "hybrid_rank"):
            if field in result:
                row[field] = int(result[field]) if result[field] is not None else None
        compact.append(row)
    return compact


def run_retrieval(reranker, question, candidate_k):
    """Reuse the nested retrievers: one dense/BM25 pass and one reranking pass.

    The current hybrid implementation returns both component ranked lists.
    Its own RRF and the current cross-encoder are used unchanged.
    """
    hybrid_response = reranker.hybrid.retrieve(question, top_k=candidate_k)
    candidates = hybrid_response["results"]
    # Do not call reranker.retrieve(): that would run hybrid retrieval again.
    rerank_start = perf_counter()
    reranked = reranker.rerank(question, candidates)
    rerank_seconds = perf_counter() - rerank_start

    hybrid_seconds = finite_float(hybrid_response["total_retrieval_seconds"])
    rankings = {
        "dense": hybrid_response["dense_results"],
        "bm25": hybrid_response["sparse_results"],
        "hybrid": candidates,
        "hybrid_reranked": reranked,
    }
    latencies = {
        "dense": finite_float(hybrid_response["dense_retrieval_seconds"]),
        "bm25": finite_float(hybrid_response["sparse_retrieval_seconds"]),
        "hybrid": hybrid_seconds,
        # End-to-end retrieval latency, excluding loading and report writing.
        "hybrid_reranked": hybrid_seconds + rerank_seconds,
    }
    if any(seconds is None or seconds < 0 for seconds in latencies.values()):
        raise ValueError("Missing or negative retrieval latency")
    # Reranking may only reorder the candidate pool.
    if (len(candidates) != len(reranked)
            or {r["chunk_id"] for r in candidates} != {r["chunk_id"] for r in reranked}):
        raise ValueError("Reranker changed the candidate pool")
    return rankings, latencies, rerank_seconds


def evaluate_question(reranker, q, qrels, known_ids, candidate_k):
    rankings, latencies, rerank_seconds = run_retrieval(
        reranker, q["question"], candidate_k
    )
    judgments = qrels[q["question_id"]] if q["answerable"] else None
    row = {
        "question_id": q["question_id"],
        "category": q["category"],
        "split": q["split"],
        "question": q["question"],
        "answerable": q["answerable"],
        "methods": {},
        "reranking_seconds": round(rerank_seconds, 6),
    }
    for method in METHODS:
        ranking = compact_ranking(rankings[method], known_ids, judgments)
        ids = [r["chunk_id"] for r in ranking]
        # Unanswerable questions do not enter answerable retrieval averages.
        metrics = (
            {str(k): score_at_k(ids, judgments, k) for k in KS}
            if judgments is not None else None
        )
        row["methods"][method] = {
            "latency_seconds": round(latencies[method], 6),
            "returned_chunks": len(ranking),
            "metrics_at_k": metrics,
            "ranking": ranking,
        }
    reranked = row["methods"]["hybrid_reranked"]["ranking"]
    row["top_reranker_score"] = reranked[0]["reranker_score"] if reranked else None
    if judgments is not None:
        positives = {cid for cid, grade in judgments.items() if grade == 2}
        hybrid_ids = {r["chunk_id"] for r in rankings["hybrid"]}
        row["hybrid_candidate_recall"] = len(positives & hybrid_ids) / len(positives)
    else:
        row["hybrid_candidate_recall"] = None
    return row


def summarize(rows):
    if not rows:
        raise ValueError("No evaluation rows")
    answerable = [r for r in rows if r["answerable"]]
    if not answerable:
        raise ValueError("No answerable questions to score")
    result = []
    for method in METHODS:
        all_seconds = [r["methods"][method]["latency_seconds"] for r in rows]
        answerable_seconds = [r["methods"][method]["latency_seconds"] for r in answerable]
        for k in KS:
            scores = [r["methods"][method]["metrics_at_k"][str(k)] for r in answerable]
            entry = {
                "method": method,
                "k": k,
                "answerable_questions": len(answerable),
                "latency_questions": len(rows),
                **{name: round(mean(s[name] for s in scores), 6) for name in METRICS},
                "mean_latency_sec_all": round(mean(all_seconds), 6),
                "mean_latency_sec_answerable": round(mean(answerable_seconds), 6),
                "answerable_short_rankings": sum(
                    r["methods"][method]["returned_chunks"] < k for r in answerable
                ),
            }
            result.append(entry)
    return result


def display_summary(summary):
    print("\n" + "=" * 92)
    print("RETRIEVAL EVALUATION SUMMARY")
    print("Ranking metrics: answerable queries only | Mean latency: all queries")
    print("=" * 92)
    print(f"{'Method':<20} {'K':>3} {'P@K':>8} {'R@K':>8} {'MRR':>8} "
          f"{'Hit':>8} {'nDCG':>8} {'Latency(s)':>12}")
    for r in summary:
        print(f"{r['method']:<20} {r['k']:>3} {r['precision']:>8.4f} "
              f"{r['recall']:>8.4f} {r['reciprocal_rank']:>8.4f} "
              f"{r['hit_rate']:>8.4f} {r['ndcg']:>8.4f} "
              f"{r['mean_latency_sec_all']:>12.4f}")


def write_reports(output_dir, split, rows, manifest, reranker, warmup):
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows)
    categories = {}
    for category in sorted({r["category"] for r in rows if r["answerable"]}):
        categories[category] = summarize([r for r in rows if r["category"] == category])

    dataset_info = {
        "dataset_version": manifest["dataset_version"],
        "corpus_metadata_checksum": manifest["corpus_metadata_checksum"],
        "dataset_file_sha256": manifest["file_sha256"],
        "config_sha256": hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest(),
    }
    reranking = reranker.settings
    hybrid = reranker.hybrid
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "split": split,
        "question_count": len(rows),
        "answerable_count": sum(r["answerable"] for r in rows),
        "unanswerable_count": sum(not r["answerable"] for r in rows),
        "dataset": dataset_info,
        "configuration": {
            "candidate_k": reranking["candidate_k"],
            "configured_serving_top_k": reranking["top_k"],
            "model_name": reranking["model_name"],
            "device": reranking["device"],
            "max_length": reranking["max_length"],
            "batch_size": reranking["batch_size"],
            "rrf_k": hybrid.rrf_k,
            "dense_weight": hybrid.dense_weight,
            "sparse_weight": hybrid.sparse_weight,
            "warmup_excluded_from_metrics": warmup,
            "evaluation_k": list(KS),
        },
        "model_load_seconds": reranker.model_load_seconds,
        "metric_policy": "Grade 2 binary relevance; graded 0/1/2 nDCG. "
                         "Means over answerable questions only; unjudged pairs are treated as 0. "
                         "Recall is relative to judged evidence. Latencies exclude initialization.",
        "mean_hybrid_candidate_recall": round(
            mean(r["hybrid_candidate_recall"] for r in rows if r["answerable"]), 6
        ),
        "mean_reranking_seconds": round(mean(r["reranking_seconds"] for r in rows), 6),
        "summary": summary,
        "by_answerable_category": categories,
        # Scores for rejection/calibration are recorded but no abstention decision is made here.
        "unanswerable_scores": [
            {"question_id": r["question_id"], "category": r["category"],
             "top_reranker_score": r["top_reranker_score"]}
            for r in rows if not r["answerable"]
        ],
        "per_question": rows,
    }
    json_path = output_dir / f"retrieval_evaluation_{split}.json"
    csv_path = output_dir / f"retrieval_evaluation_{split}_summary.csv"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
                         encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    display_summary(summary)
    print(f"\nMean hybrid candidate recall: {report['mean_hybrid_candidate_recall']:.4f}")
    print(f"Mean cross-encoder-only latency: {report['mean_reranking_seconds']:.4f}s")
    print(f"Per-question details and scores: {json_path}")
    print(f"Summary CSV: {csv_path}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("calibration", "test"), default="calibration")
    parser.add_argument("--no-warmup", action="store_true",
                        help="Skip one untimed development-query warmup")
    args = parser.parse_args()

    print("Validating frozen evaluation dataset...")
    questions, qrels = validate(DATASET_DIR, metadata=METADATA_PATH)
    known_ids = {r["chunk_id"] for r in read_jsonl(METADATA_PATH)}
    manifest = json.loads((DATASET_DIR / "dataset_manifest.json").read_text(encoding="utf-8"))
    selected = [q for q in questions if q["split"] == args.split]
    print(f"\nSplit: {args.split} | Questions: {len(selected)}")
    print(f"Answerable: {sum(q['answerable'] for q in selected)}")
    print("Initializing retrieval models once...")
    # Load lazily, after verifying all data and checksums.
    from src.retrieval.reranker import SnowflakeReranker

    reranker = SnowflakeReranker()
    candidate_k = reranker.settings["candidate_k"]
    if candidate_k < max(KS):
        raise ValueError("reranking.candidate_k must be at least 5 to evaluate K=5")
    if not args.no_warmup:
        print("\nWarming up models with an existing development question...")
        run_retrieval(reranker, WARMUP_QUESTION, candidate_k)

    rows = []
    print("\nEvaluating (no LLM calls)...")
    for i, q in enumerate(selected, start=1):
        row = evaluate_question(reranker, q, qrels, known_ids, candidate_k)
        rows.append(row)
        score = row["top_reranker_score"]
        score_text = f"{score:.4f}" if score is not None else "None"
        print(f"[{i:02d}/{len(selected):02d}] {q['question_id']} "
              f"({q['category']}) | top reranker score: {score_text} | "
              f"reranked: {row['methods']['hybrid_reranked']['latency_seconds']:.3f}s",
              flush=True)
    write_reports(ROOT / "logs", args.split, rows, manifest, reranker, not args.no_warmup)
    print("\nEvaluation: COMPLETE")


if __name__ == "__main__":
    main()
