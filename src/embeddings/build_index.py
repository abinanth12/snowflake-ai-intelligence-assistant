
import hashlib
import json
import logging
import time

from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np
import yaml

from sentence_transformers import SentenceTransformer


ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT_DIR / "configs" / "sources.yaml"


def load_config():

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def setup_logging(log_dir):

    log_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(
                log_dir / "embedding.log",
                encoding="utf-8"
            ),
            logging.StreamHandler()
        ]
    )


def calculate_checksum(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def load_chunks(path):

    chunks = []

    with path.open("r", encoding="utf-8") as file:

        for line in file:

            if line.strip():
                chunks.append(json.loads(line))

    if not chunks:
        raise ValueError("No chunks found")

    chunk_ids = [
        chunk["chunk_id"]
        for chunk in chunks
    ]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Duplicate chunk IDs")

    return chunks


def generate_embeddings(chunks, model, settings):

    texts = [
        chunk["embedding_text"]
        for chunk in chunks
    ]

    print("\nGenerating embeddings...")

    start_time = time.perf_counter()

    embeddings = model.encode(
        texts,
        batch_size=settings["batch_size"],
        normalize_embeddings=settings[
            "normalize_embeddings"
        ],
        convert_to_numpy=True,
        show_progress_bar=True
    )

    embeddings = np.ascontiguousarray(
        embeddings,
        dtype=np.float32
    )

    elapsed = time.perf_counter() - start_time

    return embeddings, elapsed


def validate_embeddings(embeddings, chunks, settings):

    expected_shape = (
        len(chunks),
        settings["expected_dimension"]
    )

    if embeddings.shape != expected_shape:

        raise ValueError(
            f"Unexpected embedding shape: "
            f"{embeddings.shape}"
        )

    if embeddings.dtype != np.float32:
        raise ValueError("Expected float32 embeddings")

    if not np.isfinite(embeddings).all():
        raise ValueError("NaN or infinite values detected")

    norms = np.linalg.norm(
        embeddings,
        axis=1
    )

    if settings["normalize_embeddings"]:

        if not np.allclose(
            norms,
            1.0,
            atol=1e-5
        ):
            raise ValueError(
                "Embedding normalization failed"
            )

    return norms


def build_faiss_index(embeddings):

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    if index.ntotal != len(embeddings):
        raise ValueError("FAISS vector count mismatch")

    return index


def save_metadata(chunks, metadata_path):

    with metadata_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        for vector_id, chunk in enumerate(chunks):

            metadata = {
                **chunk,
                "vector_id": vector_id
            }

            file.write(
                json.dumps(
                    metadata,
                    ensure_ascii=False
                ) + "\n"
            )


def validate_persisted_index(
    index_path,
    metadata_path,
    embeddings,
    chunks
):

    reloaded_index = faiss.read_index(
        str(index_path)
    )

    metadata = load_chunks(metadata_path)

    if reloaded_index.ntotal != len(metadata):
        raise ValueError(
            "Index and metadata count mismatch"
        )

    if reloaded_index.d != embeddings.shape[1]:
        raise ValueError("Index dimension mismatch")

    for position, item in enumerate(metadata):

        if item["vector_id"] != position:
            raise ValueError("Vector ID mismatch")

        if item["chunk_id"] != chunks[position]["chunk_id"]:
            raise ValueError("Chunk ID mapping mismatch")

    # Confirm stored vectors match original vectors
    restored_vectors = reloaded_index.reconstruct_n(
        0,
        reloaded_index.ntotal
    )

    if not np.allclose(
        restored_vectors,
        embeddings,
        atol=1e-6
    ):
        raise ValueError("Persisted vector mismatch")

    return reloaded_index


def run_smoke_test(index, model, chunks):

    question = (
        "How can I reduce Snowflake warehouse costs?"
    )

    query_embedding = model.encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    query_embedding = np.ascontiguousarray(
        query_embedding,
        dtype=np.float32
    )

    scores, indices = index.search(
        query_embedding,
        min(5, index.ntotal)
    )

    print("\n" + "=" * 60)
    print("RETRIEVAL SMOKE TEST")
    print("=" * 60)

    print("\nQuestion:", question)

    for rank, (score, idx) in enumerate(
        zip(scores[0], indices[0]),
        start=1
    ):

        if idx < 0:
            continue

        chunk = chunks[int(idx)]

        print(f"\nRank: {rank}")
        print(f"Score: {score:.6f}")
        print("Vector ID:", idx)
        print("Chunk ID:", chunk["chunk_id"])
        print("Title:", chunk["title"])
        print("Section:", chunk["section"])
        print("Source:", chunk["source_url"])
        print("Preview:", chunk["text"][:350])


def main():

    config = load_config()

    settings = config["embeddings"]
    index_settings = config["vector_index"]

    log_dir = ROOT_DIR / config["storage"]["log_dir"]

    setup_logging(log_dir)

    chunks_path = (
        ROOT_DIR /
        config["chunking"]["output_file"]
    )

    index_path = (
        ROOT_DIR /
        index_settings["index_file"]
    )

    metadata_path = (
        ROOT_DIR /
        index_settings["metadata_file"]
    )

    manifest_path = (
        ROOT_DIR /
        index_settings["manifest_file"]
    )

    index_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    metadata_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    manifest_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if index_settings["index_type"] != "IndexFlatIP":
        raise ValueError("Unsupported index type")

    if not settings["normalize_embeddings"]:
        raise ValueError(
            "Cosine search requires normalized embeddings"
        )

    chunks = load_chunks(chunks_path)

    print("Loaded chunks:", len(chunks))

    print("\nLoading embedding model...")

    model_start = time.perf_counter()

    model = SentenceTransformer(
        settings["model_name"],
        device=settings["device"]
    )

    model_load_time = (
        time.perf_counter() - model_start
    )

    print("Model device:", model.device)
    print("Model max sequence length:", model.max_seq_length)

    if settings["model_name"] != config["chunking"]["model_name"]:
        raise ValueError(
            "Chunking and embedding models differ"
        )

    # Verify token lengths using the loaded model tokenizer
    for chunk in chunks:

        actual_tokens = len(
            model.tokenizer.encode(
                chunk["embedding_text"],
                add_special_tokens=True,
                truncation=False,
                verbose=False
            )
        )

        if actual_tokens > model.max_seq_length:
            raise ValueError(
                f"Chunk exceeds model input limit: "
                f"{chunk['chunk_id']}"
            )

    embeddings, embedding_time = generate_embeddings(
        chunks,
        model,
        settings
    )

    norms = validate_embeddings(
        embeddings,
        chunks,
        settings
    )

    print("\nEmbedding shape:", embeddings.shape)
    print("Embedding dtype:", embeddings.dtype)
    print("Minimum vector norm:", norms.min())
    print("Maximum vector norm:", norms.max())

    print("\nBuilding FAISS index...")

    index_start = time.perf_counter()

    index = build_faiss_index(embeddings)

    index_build_time = (
        time.perf_counter() - index_start
    )

    faiss.write_index(
        index,
        str(index_path)
    )

    save_metadata(
        chunks,
        metadata_path
    )

    reloaded_index = validate_persisted_index(
        index_path,
        metadata_path,
        embeddings,
        chunks
    )

    manifest = {
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "model_name": settings["model_name"],
        "device": settings["device"],
        "batch_size": settings["batch_size"],
        "normalized": settings[
            "normalize_embeddings"
        ],
        "index_type": index_settings["index_type"],
        "similarity_metric": "cosine",
        "embedding_dimension": int(
            embeddings.shape[1]
        ),
        "total_vectors": int(index.ntotal),
        "embedding_dtype": str(embeddings.dtype),
        "chunks_checksum": calculate_checksum(
            chunks_path
        ),
        "index_checksum": calculate_checksum(
            index_path
        ),
        "metadata_checksum": calculate_checksum(
            metadata_path
        ),
        "index_size_bytes": index_path.stat().st_size,
        "metadata_size_bytes": metadata_path.stat().st_size,
        "model_load_seconds": round(
            model_load_time, 4
        ),
        "embedding_seconds": round(
            embedding_time, 4
        ),
        "index_build_seconds": round(
            index_build_time, 4
        ),
        "chunks_per_second": round(
            len(chunks) / embedding_time,
            2
        ),
        "validation": "PASS"
    }

    manifest_path.write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8"
    )

    logging.info(
        "Index built successfully | vectors=%s | dimension=%s",
        index.ntotal,
        index.d
    )

    print("\n" + "=" * 60)
    print("INDEX BUILD SUMMARY")
    print("=" * 60)

    print(
        json.dumps(
            manifest,
            indent=4
        )
    )

    run_smoke_test(
        reloaded_index,
        model,
        chunks
    )

    print("\nIndex saved to:", index_path)
    print("Metadata saved to:", metadata_path)
    print("Manifest saved to:", manifest_path)

    print("\nValidation: PASS")


if __name__ == "__main__":
    main()
