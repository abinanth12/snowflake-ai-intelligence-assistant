"""Paired calibration generation experiment using cached retrieval contexts.

Compare the same grounded generation pipeline with and without query rewriting.
No embedding, BM25, cross-encoder, or query-rewriting calls are repeated.

    uv run python -m src.evaluation.evaluate_generation

The held-out split is not read for evaluation.
"""
import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import yaml

from src.evaluation.validate_dataset import validate, read_jsonl

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data" / "evaluation"
METADATA = ROOT / "data" / "indexes" / "snowflake_metadata.jsonl"
CONFIG = ROOT / "configs" / "sources.yaml"
LOGS = ROOT / "logs"
RETRIEVAL_REPORT = LOGS / "retrieval_evaluation_calibration.json"
REWRITE_REPORT = LOGS / "query_rewrite_calibration_results.json"
ARMS = ("no_rewrite", "adaptive")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def hydrate(ids, metadata, ranking):
    """Recover original text and source metadata; never fabricate missing scores."""
    by_id = {row["chunk_id"]: row for row in ranking}
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate context IDs")
    result = []
    for rank, cid in enumerate(ids, 1):
        if cid not in metadata:
            raise ValueError(f"Unknown chunk ID: {cid}")
        context = dict(metadata[cid])
        # The rewrite report stores final IDs but not every new candidate score.
        # Old ranking scores are optional and do not affect the answer prompt.
        for name in ("dense_score", "sparse_score", "rrf_score", "reranker_score"):
            if name in by_id.get(cid, {}):
                context[name] = by_id[cid][name]
        context["context_rank"] = rank
        result.append(context)
    return result


def prepare_pairs(questions, retrieval, rewrites, relevance_filter, metadata):
    cal = {q["question_id"]: q for q in questions if q["split"] == "calibration"}
    cached = {r["question_id"]: r for r in retrieval["per_question"]}
    retried = {r["question_id"]: r for r in rewrites["per_question"]}
    if len(cached) != len(retrieval["per_question"]) or set(cached) != set(cal):
        raise ValueError("Retrieval report must contain exactly the calibration questions")
    if len(retried) != len(rewrites["per_question"]) or not set(retried).issubset(cal):
        raise ValueError("Invalid rewrite report question IDs")
    pairs = []
    expected_weak = set()
    for qid, question in cal.items():
        record = cached[qid]
        if record["question"] != question["question"]:
            raise ValueError(f"Cached question mismatch: {qid}")
        ranking = record["methods"]["hybrid_reranked"]["ranking"]
        filtered = relevance_filter.filter({
            "question": question["question"],
            "all_reranked_results": [
                {k: v for k, v in item.items() if k != "relevance"} for item in ranking
            ],
        })
        ids = [r["chunk_id"] for r in filtered["results"]]
        initial_status = filtered["relevance_status"]
        final_status = initial_status
        old_action = filtered["next_action"]
        initial_score = final_score = filtered["top_reranker_score"]
        final_ids = list(ids)
        adaptive_action = "generate" if ids else "abstain"
        rewrite_seconds = 0.0
        rewrite_info = None
        if old_action == "rewrite_query":
            expected_weak.add(qid)
            if qid not in retried:
                raise ValueError(f"Missing rewrite result for weak question {qid}")
            rw = retried[qid]
            if rw["question"] != question["question"]:
                raise ValueError(f"Rewrite question mismatch: {qid}")
            # For fairness, compare against the initial context from the SAME
            # live rewriting run, rather than a potentially different prior run.
            ids = rw["initial_context_ids"]
            final_ids = rw["final_context_ids"]
            initial_status, final_status = rw["initial_status"], rw["final_status"]
            initial_score, final_score = rw["initial_top_score"], rw["final_top_score"]
            adaptive_action = rw["final_action"]
            rewrite_seconds = rw["rewrite_seconds"]
            rewrite_info = rw["rewrite"]
        if bool(final_ids) != (adaptive_action == "generate"):
            raise ValueError(f"Inconsistent adaptive action for {qid}")
        pairs.append({
            "question": question, "initial_status": initial_status, "final_status": final_status,
            "initial_score": initial_score, "final_score": final_score,
            "cached_rewrite_seconds": rewrite_seconds, "cached_rewrite": rewrite_info,
            "originally_weak": old_action == "rewrite_query",
            "no_rewrite": hydrate(ids, metadata, ranking),
            "adaptive": hydrate(final_ids, metadata, ranking),
            "adaptive_action": adaptive_action,
        })
    if set(retried) != expected_weak:
        raise ValueError("Rewrite report does not match the current weak calibration selection")
    return pairs


class CachedContext:
    """Adapter for SnowflakeRAG.ask: bypass retrieval using verified cached context.

    The real prompt builder, Ollama client, schema parser and citation validation
    remain unchanged. Only the retrieval result is replayed.
    """
    def __init__(self, pair, arm):
        self.pair = pair
        self.arm = arm

    def retrieve(self, question):
        pair = self.pair
        if question != pair["question"]["question"]:
            raise ValueError("Cached context cannot be used for a different question")
        chunks = pair[self.arm]
        initial = {
            "relevance_status": pair["initial_status"],
            "top_reranker_score": pair["initial_score"],
            "next_action": "generate" if chunks else "abstain",
        }
        final = {
            "relevance_status": pair["final_status"] if self.arm == "adaptive" else pair["initial_status"],
            "top_reranker_score": pair["final_score"] if self.arm == "adaptive" else pair["initial_score"],
        }
        # Zero recorded retrieval/rewrite seconds means these stages were NOT
        # executed in the replay. Do not interpret them as live inference times.
        return {
            "question": question,
            "initial_filter": initial,
            "final_filter": final,
            "selected_context": chunks,
            "initial_candidate_count": len(pair["no_rewrite"]),
            "retry_candidate_count": 0,
            "new_candidate_count": 0,
            "final_ranking": chunks,
            "rewrite": None,
            "rewrite_attempted": False,
            "retry_attempted": False,
            "retry_status": "cached_context_replay",
            "retry_error": None,
            "final_action": "generate" if chunks else "abstain",
            "routing_reason": "Evaluate cached context without rerunning retrieval or rewriting.",
            "retrieval_seconds": 0.0,
            "rewrite_seconds": 0.0,
            "adaptive_retrieval_seconds": 0.0,
        }


def run_generation(rag, pair, arm):
    rag.adaptive = CachedContext(pair, arm)
    question = pair["question"]
    start = time.perf_counter()
    try:
        response = rag.ask(question["question"])
    except (RuntimeError, OSError, ValueError) as exc:
        return {
            "status": "generation_error",
            "answer": "",
            "sources": [],
            "citation_validation": {"valid": False},
            "answer_llm_called": bool(pair[arm]),
            "generation_seconds": round(time.perf_counter() - start, 4),
            "error": str(exc),
            "raw_response": None,
            "structured_response": None,
        }
    # Only record generation-relevant fields; candidate counts in the adapter
    # describe selected context, not the live retriever.
    fields = (
        "status", "answer", "sources", "citation_validation", "answer_llm_called",
        "generation_seconds", "prompt_tokens", "generated_tokens", "completion_reason",
        "raw_response", "structured_response", "structured_error",
    )
    return {key: response.get(key) for key in fields}


def rate(n, d):
    return round(n / d, 6) if d else None


def summarize(rows, arm, qrels):
    counts = Counter(r[arm]["status"] for r in rows)
    answered = [r for r in rows if r[arm]["status"] == "success"]
    a = [r for r in rows if r["answerable"]]
    u = [r for r in rows if not r["answerable"]]
    valid = sum(r[arm].get("citation_validation", {}).get("valid", False) for r in answered)
    # Grade-2 citation evidence is a retrieval-label proxy, not claim entailment.
    cite_support = sum(
        any(qrels[r["question_id"]].get(s["chunk_id"], 0) == 2 for s in r[arm]["sources"])
        for r in answered if r["answerable"]
    )
    answered_answerable = sum(r["answerable"] for r in answered)
    return {
        "questions": len(rows),
        "answerable": len(a), "unanswerable": len(u),
        "statuses": dict(counts),
        "answerable_structured_success_count": sum(r[arm]["status"] == "success" for r in a),
        "answerable_structured_success_rate": rate(sum(r[arm]["status"] == "success" for r in a), len(a)),
        "answerable_abstention_count": sum(r[arm]["status"] == "insufficient_context" for r in a),
        "unanswerable_abstention_count": sum(r[arm]["status"] == "insufficient_context" for r in u),
        "unanswerable_abstention_rate": rate(sum(r[arm]["status"] == "insufficient_context" for r in u), len(u)),
        "unanswerable_structured_success_count": sum(r[arm]["status"] == "success" for r in u),
        "unanswerable_structured_success_ids": [
            r["question_id"] for r in u if r[arm]["status"] == "success"
        ],
        "valid_citations_among_structured_success": rate(valid, len(answered)),
        "answerable_success_with_grade2_citation": cite_support,
        "grade2_citation_hit_among_answerable_success": rate(cite_support, answered_answerable),
        "mean_cached_context_generation_seconds": round(
            sum(r[arm]["generation_seconds"] for r in rows) / len(rows), 6
        ),
    }


def write_review_csv(rows, path):
    fields = [
        "question_id", "method", "category", "question", "expected_action",
        "reference_answer", "status", "answer", "cited_chunk_ids",
        "selected_chunk_ids", "cited_evidence", "citation_ids_valid", "correctness_0_or_1",
        "faithfulness_0_or_1", "review_notes",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            for arm in ARMS:
                result = row[arm]
                by_chunk = {c["chunk_id"]: c for c in row[f"{arm}_context_evidence"]}
                cited_evidence = "\n\n".join(
                    f"[{source['source_id']}] {by_chunk[source['chunk_id']]['text']}"
                    for source in result["sources"] if source["chunk_id"] in by_chunk
                )
                writer.writerow({
                    "question_id": row["question_id"], "method": arm,
                    "category": row["category"], "question": row["question"],
                    "expected_action": row["expected_action"],
                    "reference_answer": row["reference_answer"],
                    "status": result["status"], "answer": result["answer"],
                    "cited_chunk_ids": ";".join(s["chunk_id"] for s in result["sources"]),
                    "selected_chunk_ids": ";".join(row[f"{arm}_context_ids"]),
                    "cited_evidence": cited_evidence,
                    "citation_ids_valid": result.get("citation_validation", {}).get("valid"),
                    "correctness_0_or_1": "", "faithfulness_0_or_1": "", "review_notes": "",
                })


def main():
    questions, qrels = validate(DATASET, metadata=METADATA)
    manifest = read_json(DATASET / "dataset_manifest.json")
    metadata_rows = read_jsonl(METADATA)
    metadata = {row["chunk_id"]: row for row in metadata_rows}
    retrieval = read_json(RETRIEVAL_REPORT)
    rewrites = read_json(REWRITE_REPORT)
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if retrieval["split"] != "calibration" or rewrites["split"] != "calibration":
        raise ValueError("Generation calibration must use calibration reports only")
    if (retrieval["dataset"]["corpus_metadata_checksum"] != manifest["corpus_metadata_checksum"]
            or retrieval["dataset"]["dataset_file_sha256"] != manifest["file_sha256"]
            or rewrites["corpus_metadata_checksum"] != manifest["corpus_metadata_checksum"]
            or rewrites["dataset_version"] != manifest["dataset_version"]):
        raise ValueError("Cached reports do not match validated dataset")
    if rewrites["config_sha256"] != sha256(CONFIG):
        raise ValueError("Config changed since query rewrite evaluation. Restore it or rerun that calibration.")

    from src.retrieval.relevance_filter import RelevanceFilter
    from src.generation.ollama_client import OllamaClient
    from rag_pipeline import SnowflakeRAG

    pairs = prepare_pairs(questions, retrieval, rewrites, RelevanceFilter(), metadata)
    # Initialize ONLY the generation client. No retrieval model loading.
    rag = SnowflakeRAG.__new__(SnowflakeRAG)
    rag.rag_settings = config["rag"]
    rag.llm = OllamaClient(config["generation"])
    rag.llm.health_check()
    print("Ollama health check: PASS")
    print("Paired generation calibration: no rewrite vs adaptive cached context")
    print(f"Questions: {len(pairs)} | No new retrieval or rewriting calls")
    rows = []
    actual_answer_calls = 0
    reused = 0
    for i, pair in enumerate(pairs, 1):
        q = pair["question"]
        baseline_ids = [c["chunk_id"] for c in pair["no_rewrite"]]
        adaptive_ids = [c["chunk_id"] for c in pair["adaptive"]]
        first = run_generation(rag, pair, "no_rewrite")
        actual_answer_calls += int(first["answer_llm_called"])
        same_context = baseline_ids == adaptive_ids
        if same_context:
            # Same original question, same ordered sources, same prompt and model.
            # Reuse rather than introduce stochastic noise or pay for a duplicate call.
            second = dict(first)
            reused += 1
        else:
            second = run_generation(rag, pair, "adaptive")
            actual_answer_calls += int(second["answer_llm_called"])
        row = {
            "question_id": q["question_id"], "question": q["question"],
            "category": q["category"], "answerable": q["answerable"],
            "expected_action": q["expected_action"], "reference_answer": q["reference_answer"],
            "originally_weak": pair["originally_weak"], "identical_context_reused": same_context,
            "cached_rewrite_seconds": pair["cached_rewrite_seconds"],
            "cached_rewrite": pair["cached_rewrite"],
            "no_rewrite_context_ids": baseline_ids, "adaptive_context_ids": adaptive_ids,
            **{f"{arm}_context_evidence": [
                {k: c[k] for k in ("chunk_id", "title", "section", "source_url", "text")}
                for c in pair[arm]
            ] for arm in ARMS},
            "no_rewrite": first, "adaptive": second,
        }
        rows.append(row)
        print(f"[{i:02d}/{len(pairs):02d}] {q['question_id']} | "
              f"original={first['status']} | adaptive={second['status']} | "
              f"reused={same_context}", flush=True)

    summary = {arm: summarize(rows, arm, qrels) for arm in ARMS}
    weak_rows = [r for r in rows if r["originally_weak"]]
    report = {
        "split": "calibration",
        "dataset_version": manifest["dataset_version"],
        "corpus_metadata_checksum": manifest["corpus_metadata_checksum"],
        "config_sha256": sha256(CONFIG),
        "retrieval_report_sha256": sha256(RETRIEVAL_REPORT),
        "rewrite_report_sha256": sha256(REWRITE_REPORT),
        "actual_answer_call_attempts": actual_answer_calls,
        "identical_context_pairs_reused": reused,
        "different_context_pairs": len(rows) - reused,
        "summary": summary,
        "weak_subset_summary": {arm: summarize(weak_rows, arm, qrels) for arm in ARMS},
        "limitations": [
            "Structured success and valid citation IDs do not establish correctness or faithfulness.",
            "Actual answer correctness and claim support require review against references and sources.",
            "Identical ordered prompt contexts reuse one output; no repeated stochastic samples.",
            "Only cached-context generation latency is measured; not end-to-end live latency.",
            "Unanswerable structured success denotes a response accepted for an unsupported question, not validated accuracy.",
        ],
        "per_question": rows,
    }
    out = LOGS / "generation_calibration_results.json"
    review = LOGS / "generation_calibration_review.csv"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    write_review_csv(rows, review)
    print("\nGENERATION CALIBRATION SUMMARY")
    print(json.dumps(summary, indent=2))
    print(f"Actual answer-call attempts: {actual_answer_calls}")
    print(f"Identical contexts reused: {reused}")
    print("Results:", out)
    print("Manual evaluation CSV:", review)


if __name__ == "__main__":
    main()
