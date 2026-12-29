"""Validate frozen Snowflake retrieval evaluation data against its corpus."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPECTED = {
    "direct_factual": 15,
    "technical_keyword": 10,
    "semantic_paraphrase": 10,
    "multi_part": 5,
    "in_domain_unanswerable": 10,
    "out_of_domain": 10,
}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]

def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def validate(dataset_dir, metadata=None, corpus=None):
    manifest = json.loads((dataset_dir / "dataset_manifest.json").read_text(encoding="utf-8-sig"))
    for name, digest in manifest["file_sha256"].items():
        require(checksum(dataset_dir / name) == digest, f"Dataset checksum mismatch: {name}")
    questions = read_jsonl(dataset_dir / "questions.jsonl")
    labels = read_jsonl(dataset_dir / "relevance_labels.jsonl")

    if metadata is not None:
        require(checksum(metadata) == manifest["corpus_metadata_checksum"],
                "Metadata checksum mismatch: this dataset targets a different index version.")
        chunks = read_jsonl(metadata)
        source = "Index metadata (verified SHA-256)"
    elif corpus is not None:
        review = json.loads(corpus.read_text(encoding="utf-8-sig"))
        require(review["metadata_checksum"] == manifest["corpus_metadata_checksum"],
                "Corpus export reports a different metadata checksum.")
        chunks = review["chunks"]
        source = "Corpus review export (reported metadata SHA-256)"
        require(review["total_chunks"] == len(chunks), "Corpus export count mismatch")
    else:
        raise ValueError("Provide index metadata or the corpus review export.")

    ids = {chunk["chunk_id"] for chunk in chunks}
    require(len(ids) == len(chunks) == manifest["corpus_chunk_count"], "Chunk count or duplicate chunk IDs")
    qids = {q["question_id"] for q in questions}
    require(len(qids) == len(questions) == manifest["question_count"] == 60, "Question count or duplicate IDs")
    normalized = {" ".join(q["question"].casefold().split()) for q in questions}
    require(len(normalized) == len(questions), "Duplicate question text")
    category_counts = Counter(q["category"] for q in questions)
    require(category_counts == EXPECTED == manifest["category_counts"], "Unexpected category counts")
    split_counts = Counter(q["split"] for q in questions)
    require(split_counts == manifest["split_counts"] == {"calibration": 30, "test": 30}, "Split counts mismatch")
    for split in split_counts:
        require(sum(q["answerable"] for q in questions if q["split"] == split) == 20,
                f"Expected 20 answerable questions in {split}")

    grade_counts = Counter()
    qrels = defaultdict(dict)
    for label in labels:
        qid, cid, grade = label["question_id"], label["chunk_id"], label["relevance"]
        require(qid in qids, f"Unknown question: {qid}")
        require(cid in ids, f"Unknown chunk: {cid}")
        require(type(grade) is int and grade in (1, 2), f"Invalid explicit relevance grade: {grade}")
        require(cid not in qrels[qid], f"Duplicate question/chunk pair: {qid}, {cid}")
        qrels[qid][cid] = grade
        grade_counts[str(grade)] += 1

    for q in questions:
        qid = q["question_id"]
        answerable = q["category"] not in ("in_domain_unanswerable", "out_of_domain")
        require(type(q["answerable"]) is bool and q["answerable"] == answerable, f"Incorrect answerability: {qid}")
        if answerable:
            require(q["expected_action"] == "answer", f"Incorrect expected action: {qid}")
            require(isinstance(q["reference_answer"], str) and q["reference_answer"].strip(), f"Missing answer: {qid}")
            require(2 in qrels[qid].values(), f"No direct evidence for {qid}")
        else:
            require(q["expected_action"] == "abstain" and q["reference_answer"] is None, f"Incorrect expected action: {qid}")
            require(not qrels[qid] and q.get("unanswerable_reason"), f"Unexpected label or missing rationale: {qid}")

    require(sum(q["answerable"] for q in questions) == manifest["answerable_count"] == 40, "Answerable count mismatch")
    require(len(labels) == manifest["relevance_pair_count"], "Relevance pair count mismatch")
    require(grade_counts == manifest["grade_counts"], "Relevance grade counts mismatch")

    print(f"Corpus source: {source}")
    print(f"Corpus chunks: {len(ids)}")
    print(f"Questions: {len(questions)}")
    print(f"Answerable: {manifest['answerable_count']}")
    print(f"Unanswerable: {len(questions)-manifest['answerable_count']}")
    print(f"Calibration: {split_counts['calibration']} | Test: {split_counts['test']}")
    print(f"Relevance pairs: {len(labels)} (direct={grade_counts['2']}, partial={grade_counts['1']})")
    for category, count in category_counts.items():
        print(f"  {category}: {count}")
    print("Dataset validation: PASS")
    return questions, dict(qrels)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "data/evaluation")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--metadata", type=Path, help="Index metadata JSONL (preferred)")
    group.add_argument("--corpus", type=Path, help="Corpus review JSON export (fallback)")
    args = parser.parse_args()
    metadata = args.metadata if args.corpus or args.metadata else ROOT / "data/indexes/snowflake_metadata.jsonl"
    try:
        validate(args.dataset_dir, metadata=metadata, corpus=args.corpus)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f"Dataset validation: FAIL — {exc}\n")

if __name__ == "__main__":
    main()
