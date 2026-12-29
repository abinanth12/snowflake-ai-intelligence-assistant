
import hashlib
import json
import time

from pathlib import Path

import faiss
import numpy as np
import yaml

from sentence_transformers import SentenceTransformer


ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT_DIR / "configs" / "sources.yaml"


def calculate_checksum(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


class SnowflakeRetriever:

    def __init__(self, config_path=CONFIG_PATH):

        self.config_path = Path(config_path)

        self.config = yaml.safe_load(
            self.config_path.read_text(
                encoding="utf-8"
            )
        )

        self.settings = self.config["retrieval"]

        index_settings = self.config["vector_index"]

        self.index_path = (
            ROOT_DIR / index_settings["index_file"]
        )

        self.metadata_path = (
            ROOT_DIR / index_settings["metadata_file"]
        )

        self.manifest_path = (
            ROOT_DIR / index_settings["manifest_file"]
        )

        self.manifest = json.loads(
            self.manifest_path.read_text(
                encoding="utf-8"
            )
        )

        if self.settings["verify_checksums"]:

            self.verify_checksums()

        print("Loading FAISS index...")

        self.index = faiss.read_index(
            str(self.index_path)
        )

        print("Loading metadata...")

        self.metadata = self.load_metadata()

        self.validate_knowledge_base()

        print("Loading embedding model...")

        self.model = SentenceTransformer(
            self.manifest["model_name"],
            device=self.config["embeddings"]["device"]
        )

        dimension = self.model.encode(
            ["dimension validation"],
            convert_to_numpy=True,
            show_progress_bar=False
        ).shape[1]

        if dimension != self.index.d:

            raise ValueError(
                "Embedding model dimension mismatch"
            )

        print(
            f"Retriever initialized: "
            f"{self.index.ntotal} vectors"
        )

    def verify_checksums(self):

        expected_files = [
            (
                self.index_path,
                self.manifest["index_checksum"]
            ),
            (
                self.metadata_path,
                self.manifest["metadata_checksum"]
            )
        ]

        for path, expected in expected_files:

            actual = calculate_checksum(path)

            if actual != expected:

                raise ValueError(
                    f"Checksum mismatch: {path.name}"
                )

        print("Checksum validation: PASS")

    def load_metadata(self):

        metadata = []

        with self.metadata_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            for line in file:

                if line.strip():

                    metadata.append(
                        json.loads(line)
                    )

        return metadata

    def validate_knowledge_base(self):

        if self.index.ntotal == 0:

            raise ValueError("FAISS index is empty")

        if self.index.ntotal != len(self.metadata):

            raise ValueError(
                "Index and metadata count mismatch"
            )

        if self.index.ntotal != self.manifest["total_vectors"]:

            raise ValueError(
                "Manifest vector count mismatch"
            )

        if self.index.d != self.manifest["embedding_dimension"]:

            raise ValueError(
                "Index dimension mismatch"
            )

        if not self.manifest["normalized"]:

            raise ValueError(
                "Expected normalized vectors"
            )

        if self.index.metric_type != faiss.METRIC_INNER_PRODUCT:

            raise ValueError(
                "Expected inner product index"
            )

        for position, item in enumerate(self.metadata):

            if item["vector_id"] != position:

                raise ValueError(
                    f"Metadata mapping mismatch: {position}"
                )

        print("Knowledge base validation: PASS")

    def retrieve(
        self,
        question,
        top_k=None,
        min_score=None
    ):

        question = question.strip()

        if not question:

            raise ValueError("Question cannot be empty")

        if top_k is None:

            top_k = self.settings["top_k"]

        if min_score is None:

            min_score = self.settings["min_score"]

        if top_k <= 0:

            raise ValueError("top_k must be positive")

        if not -1 <= min_score <= 1:

            raise ValueError("Invalid similarity threshold")

        top_k = min(
            top_k,
            self.index.ntotal
        )

        start_time = time.perf_counter()

        query_embedding = self.model.encode(
            [question],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        query_embedding = np.ascontiguousarray(
            query_embedding,
            dtype=np.float32
        )

        embedding_time = (
            time.perf_counter() - start_time
        )

        search_start = time.perf_counter()

        scores, indices = self.index.search(
            query_embedding,
            top_k
        )

        search_time = (
            time.perf_counter() - search_start
        )

        results = []

        for score, vector_id in zip(
            scores[0],
            indices[0]
        ):

            if vector_id < 0:

                continue

            if float(score) < min_score:

                continue

            chunk = self.metadata[int(vector_id)]

            results.append({
                "rank": len(results) + 1,
                "vector_id": int(vector_id),
                "chunk_id": chunk["chunk_id"],
                "document_id": chunk["document_id"],
                "title": chunk["title"],
                "section": chunk["section"],
                "category": chunk["category"],
                "source_url": chunk["source_url"],
                "text": chunk["text"],
                "score": float(score)
            })

        return {
            "question": question,
            "requested_top_k": top_k,
            "returned_chunks": len(results),
            "min_score": min_score,
            "query_embedding_seconds": round(
                embedding_time, 6
            ),
            "faiss_search_seconds": round(
                search_time, 6
            ),
            "total_retrieval_seconds": round(
                time.perf_counter() - start_time,
                6
            ),
            "results": results
        }


def main():

    retriever = SnowflakeRetriever()

    questions = [
        "How can I reduce Snowflake warehouse costs?",
        "How does auto-suspend work?",
        "How can resource monitors control credit usage?",
        "How do I identify expensive SQL queries?",
        "Who won the FIFA World Cup in 2022?"
    ]

    for question in questions:

        response = retriever.retrieve(question)

        print("\n" + "=" * 60)
        print("Question:", question)
        print("=" * 60)

        print(
            "Returned chunks:",
            response["returned_chunks"]
        )

        print(
            "Embedding time:",
            response["query_embedding_seconds"]
        )

        print(
            "FAISS search time:",
            response["faiss_search_seconds"]
        )

        print(
            "Total retrieval time:",
            response["total_retrieval_seconds"]
        )

        for result in response["results"]:

            print(
                f"\nRank {result['rank']} | "
                f"Score: {result['score']:.6f}"
            )

            print("Title:", result["title"])
            print("Section:", result["section"])
            print("Source:", result["source_url"])
            print("Preview:", result["text"][:250])

        if not response["results"]:

            print("No relevant documents found.")


if __name__ == "__main__":
    main()
