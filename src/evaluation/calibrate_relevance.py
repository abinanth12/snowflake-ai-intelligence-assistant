"""Analyze threshold trade-offs from the saved calibration retrieval report.

This is an offline experiment, not a production filter. No LLM/model calls.
Run: uv run python -m src.evaluation.calibrate_relevance
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORT = ROOT / "logs" / "retrieval_evaluation_calibration.json"


def passes(score, threshold):
    return score is not None and score >= threshold


def evaluate(rows, threshold, context_k=3):
    tp = fp = tn = fn = 0
    errors = {"false_pass": [], "false_reject": []}
    context_support_count = context_support_chunks = 0
    by_category = {}
    for row in rows:
        accepted = passes(row["top_reranker_score"], threshold)
        answerable = row["answerable"]
        cat = by_category.setdefault(row["category"], {"total": 0, "passed": 0, "rejected": 0})
        cat["total"] += 1
        cat["passed" if accepted else "rejected"] += 1
        if answerable:
            if accepted:
                tp += 1
            else:
                fn += 1
                errors["false_reject"].append(row["question_id"])
            # An evidence-coverage diagnostic, assuming top-K candidates with scores
            # below the threshold are removed. Not the actual production filter.
            ranking = row["methods"]["hybrid_reranked"]["ranking"][:context_k]
            direct = sum(
                result["relevance"] == 2 and passes(result.get("reranker_score"), threshold)
                for result in ranking
            )
            if accepted:
                context_support_count += int(direct > 0)
                context_support_chunks += direct
        elif accepted:
            fp += 1
            errors["false_pass"].append(row["question_id"])
        else:
            tn += 1
    tpr = tp / (tp + fn)
    tnr = tn / (tn + fp)
    return {
        "threshold": threshold,
        "true_pass": tp, "false_pass": fp, "true_reject": tn, "false_reject": fn,
        "answerable_pass_rate": tpr,
        "unanswerable_reject_rate": tnr,
        "balanced_accuracy": (tpr + tnr) / 2,
        "top_k_answerable_with_grade2_after_score_floor": context_support_count,
        "top_k_grade2_chunks_after_score_floor": context_support_chunks,
        "category_counts": by_category, "errors": errors,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    p.add_argument("--current-reject", type=float, default=-7.0)
    p.add_argument("--strong", type=float, default=1.0)
    p.add_argument("--context-k", type=int, default=3)
    args = p.parse_args()
    if args.context_k < 1 or not all(math.isfinite(v) for v in (args.current_reject, args.strong)):
        p.error("Context size must be positive and thresholds must be finite")
    if args.current_reject > args.strong:
        p.error("Rejection threshold cannot exceed the strong threshold")

    raw = args.report.read_bytes()
    report = json.loads(raw)
    if report["split"] != "calibration":
        p.error("Threshold selection must use the calibration split only")
    rows = report["per_question"]
    if not rows or not any(r["answerable"] for r in rows) or all(r["answerable"] for r in rows):
        p.error("The calibration report must contain both answerable and unanswerable examples")
    scores = []
    for row in rows:
        score = row["top_reranker_score"]
        if score is not None:
            if not math.isfinite(score):
                p.error("Non-finite reranker score")
            scores.append(score)
    if not scores:
        p.error("No reranker scores to evaluate")
    ordered = sorted(set(scores))
    exhaustive_cutoffs = [ordered[0] - 1] + [
        (a + b) / 2 for a, b in zip(ordered, ordered[1:])
    ] + [ordered[-1] + 1]
    exhaustive = [evaluate(rows, t, args.context_k) for t in exhaustive_cutoffs]
    best = max(exhaustive, key=lambda m: (m["balanced_accuracy"],
                                          m["answerable_pass_rate"],
                                          m["unanswerable_reject_rate"]))

    answer_scores = [r["top_reranker_score"] for r in rows if r["answerable"]]
    ood_scores = [r["top_reranker_score"] for r in rows
                  if r["category"] == "out_of_domain" and r["top_reranker_score"] is not None]
    # Select midpoint only when the observed answerable vs OOD scores separate.
    # The goal is a high-recall OOD gate, not a classifier of answerability.
    proposed = None
    if answer_scores and all(s is not None for s in answer_scores) and ood_scores:
        lo, hi = max(ood_scores), min(answer_scores)
        if lo < hi:
            # Round to one decimal only if the rounded value preserves separation.
            midpoint = (lo + hi) / 2
            rounded = round(midpoint, 1)
            proposed = rounded if lo < rounded <= hi else midpoint

    fixed_thresholds = sorted(set([-10.0, args.current_reject, -2.0, -0.4, 0.0, args.strong] +
                                  ([proposed] if proposed is not None else [])))
    comparison = [evaluate(rows, t, args.context_k) for t in fixed_thresholds]
    print("CALIBRATION THRESHOLD EXPERIMENT")
    print("Pass = top reranker score >= threshold; not actual answer generation.")
    print(f"{'Threshold':>10} {'True pass':>10} {'False reject':>13} "
          f"{'False pass':>11} {'True reject':>12} {'Bal. acc.':>10}")
    for m in comparison:
        print(f"{m['threshold']:>10.2f} {m['true_pass']:>10} {m['false_reject']:>13} "
              f"{m['false_pass']:>11} {m['true_reject']:>12} {m['balanced_accuracy']:>10.3f}")
    print(f"Best observed balanced accuracy: {best['balanced_accuracy']:.3f} "
          f"at threshold {best['threshold']:.4f}")
    print(f"Proposed high-recall OOD gate: {proposed if proposed is not None else 'none (overlap or missing scores)'}")
    bands = None
    if proposed is not None:
        bands = {}
        for row in rows:
            s = row["top_reranker_score"]
            band = "rejected" if not passes(s, proposed) else ("strong" if passes(s, args.strong) else "weak")
            counts = bands.setdefault(band, {"answerable": 0, "unanswerable": 0})
            counts["answerable" if row["answerable"] else "unanswerable"] += 1
        print("Proposed score bands:", json.dumps(bands))

    output = {
        "report_sha256": hashlib.sha256(raw).hexdigest(),
        "split": report["split"],
        "question_count": len(rows),
        "context_k": args.context_k,
        "dataset": report["dataset"],
        "current_reject_threshold": args.current_reject,
        "original": evaluate(rows, args.current_reject, args.context_k),
        "comparison": comparison,
        "best_balanced_accuracy_observed": best,
        "proposed_ood_gate": proposed,
        "proposed_ood_gate_result": evaluate(rows, proposed, args.context_k) if proposed is not None else None,
        "strong_threshold": args.strong,
        "proposed_score_bands": bands,
        "note": "Scores measure estimated passage relevance, not whether an answer exists. "
                "The candidate OOD gate is calibrated on a small dataset; validate once on held-out questions. "
                "Evidence coverage uses frozen provisional chunk labels. Actual filter and LLM abstention "
                "must be evaluated separately.",
    }
    out = args.report.parent / "relevance_calibration_summary.json"
    out.write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")
    print("Saved:", out)


if __name__ == "__main__":
    main()
