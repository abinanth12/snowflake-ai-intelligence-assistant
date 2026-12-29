
import hashlib
import json
import re
import time

from pathlib import Path

import numpy as np
import yaml

from rank_bm25 import BM25Okapi


ROOT_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = ROOT_DIR / "configs" / "sources.yaml"


def tokenize(text):

    text = text.lower()

    tokens = re.findall(
        r"[a-z0-9]+(?:[_-][a-z0-9]+)*",
        text
    )

    expanded_tokens = []

    for token in tokens:

        expanded_tokens.append(token)

        if "_" in token or "-" in token:

            parts = re.split(
                r"[_-]+",
                token
            )

            expanded_tokens.extend(parts)

    return expanded_tokens


class SnowflakeBM25Retriever:

    def __init__(self, config_path=CONFIG_PATH):

        self.config = yaml.safe_load(
            Path(config_path).read_text(
                encoding="utf-8"
            )
        )

        self.settings = self.config["bm25"]

        index_settings = self.config["vector_index"]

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

        self.verify_metadata()

        print("Loading BM25 metadata...")

        self.metadata = self.load_metadata()

        self.validate_metadata()

        print("Tokenizing documentation chunks...")

        start_time = time.perf_counter()

        self.tokenized_corpus = [
            tokenize(
                chunk["embedding_text"]
            )
            for chunk in self.metadata
        ]

        if any(
            not tokens
            for tokens in self.tokenized_corpus
        ):

            raise ValueError(
                "Empty tokenized document found"
            )

        tokenization_seconds = (
            time.perf_counter() - start_time
        )

        print("Building BM25 index...")

        build_start = time.perf_counter()

        self.index = BM25Okapi(
            self.tokenized_corpus,
            k1=self.settings["k1"],
            b=self.settings["b"]
        )

        build_seconds = (
            time.perf_counter() - build_start
        )

        print(
            f"BM25 initialized: "
            f"{len(self.metadata)} chunks"
        )

        print(
            f"Vocabulary size: "
            f"{len(self.index.idf)}"
        )

        print(
            f"Average document length: "
            f"{self.index.avgdl:.2f}"
        )

        print(
            f"Tokenization time: "
            f"{tokenization_seconds:.6f}s"
        )

        print(
            f"BM25 build time: "
            f"{build_seconds:.6f}s"
        )

    def verify_metadata(self):

        actual_checksum = hashlib.sha256(
            self.metadata_path.read_bytes()
        ).hexdigest()

        expected_checksum = self.manifest[
            "metadata_checksum"
        ]

        if actual_checksum != expected_checksum:

            raise ValueError(
                "BM25 metadata checksum mismatch"
            )

        print("BM25 checksum validation: PASS")

    def load_metadata(self):

        with self.metadata_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            return [
                json.loads(line)
                for line in file
                if line.strip()
            ]

    def validate_metadata(self):

        if not self.metadata:

            raise ValueError(
                "BM25 metadata is empty"
            )

        if len(self.metadata) != self.manifest[
            "total_vectors"
        ]:

            raise ValueError(
                "BM25 metadata count mismatch"
            )

        chunk_ids = set()

        for position, chunk in enumerate(
            self.metadata
        ):

            if chunk["vector_id"] != position:

                raise ValueError(
                    "BM25 vector ID mapping mismatch"
                )

            if chunk["chunk_id"] in chunk_ids:

                raise ValueError(
                    "Duplicate chunk ID"
                )

            chunk_ids.add(
                chunk["chunk_id"]
            )

            if not chunk["embedding_text"].strip():

                raise ValueError(
                    "Empty embedding text"
                )

        print("BM25 metadata validation: PASS")

    def retrieve(
        self,
        question,
        top_k=None,
        min_score=None
    ):

        question = question.strip()

        if not question:

            raise ValueError(
                "Question cannot be empty"
            )

        if top_k is None:

            top_k = self.settings["top_k"]

        if min_score is None:

            min_score = self.settings["min_score"]

        if top_k <= 0:

            raise ValueError(
                "top_k must be positive"
            )

        top_k = min(
            top_k,
            len(self.metadata)
        )

        start_time = time.perf_counter()

        query_tokens = tokenize(question)

        tokenization_seconds = (
            time.perf_counter() - start_time
        )

        search_start = time.perf_counter()

        scores = self.index.get_scores(
            query_tokens
        )

        ranked_indices = np.argsort(
            -scores,
            kind="stable"
        )[:top_k]

        search_seconds = (
            time.perf_counter() - search_start
        )

        results = []

        for vector_id in ranked_indices:

            score = float(scores[vector_id])

            if score <= min_score:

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
                "score": score,
                "retrieval_method": "bm25"
            })

        return {
            "question": question,
            "retrieval_method": "bm25",
            "query_tokens": query_tokens,
            "requested_top_k": top_k,
            "returned_chunks": len(results),
            "tokenization_seconds": round(
                tokenization_seconds, 6
            ),
            "bm25_search_seconds": round(
                search_seconds, 6
            ),
            "total_retrieval_seconds": round(
                time.perf_counter() - start_time,
                6
            ),
            "results": results
        }


def main():

    retriever = SnowflakeBM25Retriever()

    questions = [
        "How can I reduce Snowflake warehouse costs?",
        "How does auto-suspend work?",
        "How can resource monitors control credit usage?",
        "How do I identify expensive SQL queries?",
        "Who won the FIFA World Cup in 2022?",
        "What is AUTO_SUSPEND?",
        "What does RESOURCE_CONSTRAINT mean?",
        "What is SUSPEND_IMMEDIATE?",
        "How can I stop wasting money on idle compute resources?"
    ]

    results = []

    for question in questions:

        response = retriever.retrieve(question)

        results.append(response)

        print("\n" + "=" * 70)

        print("QUESTION:", question)

        print("=" * 70)

        print(
            "Query tokens:",
            response["query_tokens"]
        )

        print(
            "Returned chunks:",
            response["returned_chunks"]
        )

        print(
            "BM25 search time:",
            response["bm25_search_seconds"]
        )

        print(
            "Total retrieval time:",
            response["total_retrieval_seconds"]
        )

        for result in response["results"]:

            print(
                f"\nRank {result['rank']} | "
                f"BM25 Score: {result['score']:.6f}"
            )

            print("Chunk ID:", result["chunk_id"])

            print("Title:", result["title"])

            print("Section:", result["section"])

            print("Source:", result["source_url"])

            print("Preview:", result["text"][:250])

        if not response["results"]:

            print("No matching documents found.")

    output_path = (
        ROOT_DIR / "logs" / "bm25_test_results.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path.write_text(
        json.dumps(
            results,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)

    print("BM25 TEST SUMMARY")

    print("=" * 70)

    print("Total questions:", len(results))

    print(
        "Average retrieval latency:",
        round(
            sum(
                result["total_retrieval_seconds"]
                for result in results
            ) / len(results),
            6
        ),
        "seconds"
    )

    print("Results saved to:", output_path)


if __name__ == "__main__":

    main()
