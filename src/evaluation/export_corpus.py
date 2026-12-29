
import hashlib
import json
from collections import Counter
from pathlib import Path

import yaml


ROOT_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = ROOT_DIR / "configs" / "sources.yaml"

OUTPUT_DIR = ROOT_DIR / "data" / "evaluation"


def calculate_checksum(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def load_corpus():

    config = yaml.safe_load(
        CONFIG_PATH.read_text(encoding="utf-8")
    )

    metadata_path = (
        ROOT_DIR
        / config["vector_index"]["metadata_file"]
    )

    manifest_path = (
        ROOT_DIR
        / config["vector_index"]["manifest_file"]
    )

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    actual_checksum = calculate_checksum(
        metadata_path
    )

    if actual_checksum != manifest["metadata_checksum"]:

        raise ValueError(
            "Metadata checksum validation failed"
        )

    print("Metadata checksum validation: PASS")

    chunks = []

    with metadata_path.open(
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            if line.strip():

                chunks.append(json.loads(line))

    if not chunks:

        raise ValueError("Corpus is empty")

    if len(chunks) != manifest["total_vectors"]:

        raise ValueError(
            "Corpus size does not match manifest"
        )

    chunk_ids = [
        chunk["chunk_id"]
        for chunk in chunks
    ]

    if len(chunk_ids) != len(set(chunk_ids)):

        raise ValueError("Duplicate chunk IDs")

    print("Corpus validation: PASS")

    return chunks, actual_checksum


def build_review_corpus(chunks):

    corpus = []

    for chunk in chunks:

        corpus.append({
            "chunk_id": chunk["chunk_id"],
            "document_id": chunk["document_id"],
            "title": chunk["title"],
            "category": chunk["category"],
            "section": chunk["section"],
            "source_url": chunk["source_url"],
            "text": chunk["text"]
        })

    corpus.sort(
        key=lambda chunk: (
            chunk["document_id"],
            chunk["section"],
            chunk["chunk_id"]
        )
    )

    return corpus


def export_json(corpus, checksum):

    output_path = (
        OUTPUT_DIR / "corpus_review.json"
    )

    payload = {
        "metadata_checksum": checksum,
        "total_chunks": len(corpus),
        "chunks": corpus
    }

    output_path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    return output_path


def export_text(corpus, checksum):

    output_path = (
        OUTPUT_DIR / "corpus_review.txt"
    )

    lines = [
        "SNOWFLAKE KNOWLEDGE BASE",
        "CORPUS FOR RELEVANCE LABELING",
        f"Total chunks: {len(corpus)}",
        f"Metadata checksum: {checksum}",
        ""
    ]

    for number, chunk in enumerate(
        corpus,
        start=1
    ):

        lines.extend([
            "=" * 80,
            f"CHUNK NUMBER: {number}",
            f"CHUNK ID: {chunk['chunk_id']}",
            f"DOCUMENT: {chunk['document_id']}",
            f"TITLE: {chunk['title']}",
            f"CATEGORY: {chunk['category']}",
            f"SECTION: {chunk['section']}",
            f"SOURCE: {chunk['source_url']}",
            "-" * 80,
            chunk["text"],
            ""
        ])

    output_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    return output_path


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    chunks, checksum = load_corpus()

    corpus = build_review_corpus(chunks)

    json_path = export_json(
        corpus,
        checksum
    )

    text_path = export_text(
        corpus,
        checksum
    )

    document_counts = Counter(
        chunk["document_id"]
        for chunk in corpus
    )

    category_counts = Counter(
        chunk["category"]
        for chunk in corpus
    )

    print("\n" + "=" * 70)

    print("EVALUATION CORPUS SUMMARY")

    print("=" * 70)

    print("Total chunks:", len(corpus))

    print(
        "Unique documents:",
        len(document_counts)
    )

    print(
        "Unique categories:",
        len(category_counts)
    )

    print("\nCHUNKS BY DOCUMENT:")

    for document, count in sorted(
        document_counts.items()
    ):

        print(f"{document}: {count}")

    print("\nCHUNKS BY CATEGORY:")

    for category, count in sorted(
        category_counts.items()
    ):

        print(f"{category}: {count}")

    print("\nMetadata checksum:", checksum)

    print("\nOUTPUT FILES:")

    for path in [json_path, text_path]:

        print(
            f"{path} | "
            f"{path.stat().st_size:,} bytes"
        )

    print("\nCorpus export: PASS")


if __name__ == "__main__":

    main()
