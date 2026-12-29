
import json
import math
import time

from pathlib import Path

import yaml

from src.retrieval.retriever import SnowflakeRetriever

from src.retrieval.bm25_retriever import (
    SnowflakeBM25Retriever
)


ROOT_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = ROOT_DIR / "configs" / "sources.yaml"


class SnowflakeHybridRetriever:

    def __init__(self, config_path=CONFIG_PATH):

        self.config = yaml.safe_load(
            Path(config_path).read_text(
                encoding="utf-8"
            )
        )

        self.settings = self.config["hybrid"]

        self.rrf_k = self.settings["rrf_k"]

        self.dense_weight = self.settings[
            "dense_weight"
        ]

        self.sparse_weight = self.settings[
            "sparse_weight"
        ]

        self.validate_settings()

        print("\nInitializing dense retriever...")

        self.dense = SnowflakeRetriever()

        print("\nInitializing sparse retriever...")

        self.sparse = SnowflakeBM25Retriever()

        print("\nHybrid retriever initialized")

        print("RRF constant:", self.rrf_k)

        print("Dense weight:", self.dense_weight)

        print("Sparse weight:", self.sparse_weight)


    def validate_settings(self):

        if self.rrf_k <= 0:

            raise ValueError(
                "RRF constant must be positive"
            )

        weights = [
            self.dense_weight,
            self.sparse_weight
        ]

        if any(
            not math.isfinite(weight)
            or weight < 0
            for weight in weights
        ):

            raise ValueError(
                "Weights must be finite and non-negative"
            )

        if sum(weights) == 0:

            raise ValueError(
                "At least one weight must be positive"
            )

        if self.settings["top_k"] <= 0:

            raise ValueError(
                "top_k must be positive"
            )


    def reciprocal_rank_fusion(
        self,
        dense_results,
        sparse_results
    ):

        fused = {}

        retrieval_lists = [
            (
                "dense",
                dense_results,
                self.dense_weight
            ),
            (
                "sparse",
                sparse_results,
                self.sparse_weight
            )
        ]

        for method, results, weight in retrieval_lists:

            if weight == 0:

                continue

            seen_ids = set()

            for rank, result in enumerate(
                results,
                start=1
            ):

                chunk_id = result["chunk_id"]

                if chunk_id in seen_ids:

                    continue

                seen_ids.add(chunk_id)

                if chunk_id not in fused:

                    fused[chunk_id] = {
                        "vector_id": result["vector_id"],
                        "chunk_id": chunk_id,
                        "document_id": result["document_id"],
                        "title": result["title"],
                        "section": result["section"],
                        "category": result["category"],
                        "source_url": result["source_url"],
                        "text": result["text"],
                        "dense_rank": None,
                        "sparse_rank": None,
                        "dense_score": None,
                        "sparse_score": None,
                        "dense_contribution": 0.0,
                        "sparse_contribution": 0.0,
                        "rrf_score": 0.0,
                        "matched_methods": []
                    }

                entry = fused[chunk_id]

                if (
                    entry["vector_id"]
                    != result["vector_id"]
                    or entry["text"]
                    != result["text"]
                ):

                    raise ValueError(
                        f"Metadata mismatch: {chunk_id}"
                    )

                contribution = (
                    weight / (self.rrf_k + rank)
                )

                entry[f"{method}_rank"] = rank

                entry[
                    f"{method}_contribution"
                ] = contribution

                if method == "dense":

                    entry["dense_score"] = result.get(
                        "similarity_score",
                        result.get("score")
                    )

                else:

                    entry["sparse_score"] = result[
                        "score"
                    ]

                entry["rrf_score"] += contribution

                entry["matched_methods"].append(
                    method
                )

        ranked_results = sorted(
            fused.values(),
            key=lambda result: (
                -result["rrf_score"],
                result["chunk_id"]
            )
        )

        for rank, result in enumerate(
            ranked_results,
            start=1
        ):

            result["rank"] = rank

            result["retrieval_method"] = "hybrid"

            result["matched_by_both"] = (
                len(result["matched_methods"]) == 2
            )

        return ranked_results


    def retrieve(self, question, top_k=None):

        question = question.strip()

        if not question:

            raise ValueError(
                "Question cannot be empty"
            )

        if top_k is None:

            top_k = self.settings["top_k"]

        if top_k <= 0:

            raise ValueError(
                "top_k must be positive"
            )

        start_time = time.perf_counter()

        # Retrieve semantic candidates
        dense_response = self.dense.retrieve(
            question
        )

        dense_results = dense_response["results"]

        # Retrieve keyword candidates
        sparse_response = self.sparse.retrieve(
            question
        )

        sparse_results = sparse_response["results"]

        # Fuse the two ranked lists
        fusion_start = time.perf_counter()

        fused_results = self.reciprocal_rank_fusion(
            dense_results,
            sparse_results
        )

        fusion_seconds = (
            time.perf_counter() - fusion_start
        )

        dense_ids = {
            result["chunk_id"]
            for result in dense_results
        }

        sparse_ids = {
            result["chunk_id"]
            for result in sparse_results
        }

        overlap = dense_ids & sparse_ids

        final_results = fused_results[:top_k]

        return {
            "question": question,
            "retrieval_method": "hybrid",
            "requested_top_k": top_k,
            "returned_chunks": len(final_results),

            "dense_candidates": len(dense_results),

            "sparse_candidates": len(sparse_results),

            "unique_candidates": len(fused_results),

            "overlapping_candidates": len(overlap),

            "dense_retrieval_seconds": dense_response[
                "total_retrieval_seconds"
            ],

            "sparse_retrieval_seconds": sparse_response[
                "total_retrieval_seconds"
            ],

            "fusion_seconds": round(
                fusion_seconds,
                6
            ),

            "total_retrieval_seconds": round(
                time.perf_counter() - start_time,
                6
            ),

            "dense_results": dense_results,

            "sparse_results": sparse_results,

            "results": final_results
        }


def display_results(response):

    print("\n" + "=" * 70)

    print("QUESTION:", response["question"])

    print("=" * 70)

    metrics = [
        "dense_candidates",
        "sparse_candidates",
        "unique_candidates",
        "overlapping_candidates",
        "returned_chunks",
        "dense_retrieval_seconds",
        "sparse_retrieval_seconds",
        "fusion_seconds",
        "total_retrieval_seconds"
    ]

    for metric in metrics:

        print(f"{metric}: {response[metric]}")

    print("\nDENSE TOP 3:")

    for result in response["dense_results"][:3]:

        print(
            f"Rank {result['rank']} | "
            f"{result['section']}"
        )

    print("\nSPARSE TOP 3:")

    for result in response["sparse_results"][:3]:

        print(
            f"Rank {result['rank']} | "
            f"{result['section']}"
        )

    print("\nHYBRID RESULTS:")

    for result in response["results"]:

        print(
            f"\nRank {result['rank']} | "
            f"RRF: {result['rrf_score']:.6f}"
        )

        print("Chunk ID:", result["chunk_id"])

        print("Dense rank:", result["dense_rank"])

        print("Sparse rank:", result["sparse_rank"])

        print("Dense score:", result["dense_score"])

        print("Sparse score:", result["sparse_score"])

        print(
            "Matched by both:",
            result["matched_by_both"]
        )

        print("Title:", result["title"])

        print("Section:", result["section"])

        print("Source:", result["source_url"])

        print("Preview:", result["text"][:250])

    if not response["results"]:

        print("No matching chunks found.")


def main():

    retriever = SnowflakeHybridRetriever()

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

        display_results(response)

        results.append(response)

    output_path = (
        ROOT_DIR
        / "logs"
        / "hybrid_test_results.json"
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

    print("HYBRID RETRIEVAL SUMMARY")

    print("=" * 70)

    print("Total questions:", len(results))

    metrics = [
        "dense_candidates",
        "sparse_candidates",
        "unique_candidates",
        "overlapping_candidates",
        "dense_retrieval_seconds",
        "sparse_retrieval_seconds",
        "fusion_seconds",
        "total_retrieval_seconds"
    ]

    for metric in metrics:

        average = sum(
            result[metric]
            for result in results
        ) / len(results)

        print(
            f"Average {metric}: "
            f"{average:.6f}"
        )

    print("Results saved to:", output_path)


if __name__ == "__main__":

    main()
