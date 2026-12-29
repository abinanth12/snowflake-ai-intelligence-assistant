
import json
import time
from pathlib import Path

import numpy as np
import yaml

from sentence_transformers import CrossEncoder
from torch import nn

from src.retrieval.hybrid_retriever import (
    SnowflakeHybridRetriever
)


ROOT_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = ROOT_DIR / "configs" / "sources.yaml"


class SnowflakeReranker:

    def __init__(self, config_path=CONFIG_PATH):

        self.config = yaml.safe_load(
            Path(config_path).read_text(
                encoding="utf-8"
            )
        )

        self.settings = self.config["reranking"]

        self.validate_settings()

        self.hybrid = SnowflakeHybridRetriever(
            config_path=config_path
        )

        print("\nLoading cross-encoder model...")

        start_time = time.perf_counter()

        self.model = CrossEncoder(
            self.settings["model_name"],
            device=self.settings["device"],
            max_length=self.settings["max_length"]
        )

        self.model_load_seconds = round(
            time.perf_counter() - start_time,
            6
        )

        print("Cross-encoder initialized")

        print("Model:", self.settings["model_name"])

        print("Device:", self.settings["device"])

        print(
            "Model load seconds:",
            self.model_load_seconds
        )


    def validate_settings(self):

        for field in [
            "batch_size",
            "max_length",
            "candidate_k",
            "top_k"
        ]:

            value = self.settings[field]

            if not isinstance(value, int) or value <= 0:

                raise ValueError(
                    f"{field} must be a positive integer"
                )

        if (
            self.settings["top_k"]
            > self.settings["candidate_k"]
        ):

            raise ValueError(
                "top_k cannot exceed candidate_k"
            )


    def build_pairs(self, question, candidates):

        pairs = []

        for candidate in candidates:

            passage = (
                f"Title: {candidate['title']}\n"
                f"Section: {candidate['section']}\n"
                f"{candidate['text']}"
            )

            pairs.append(
                (question, passage)
            )

        return pairs


    def rerank(self, question, candidates):

        if not candidates:

            return []

        pairs = self.build_pairs(
            question,
            candidates
        )

        scores = self.model.predict(
            pairs,
            batch_size=self.settings["batch_size"],
            activation_fn=nn.Identity(),
            show_progress_bar=False,
            convert_to_numpy=True
        )

        scores = np.asarray(
            scores,
            dtype=np.float32
        ).reshape(-1)

        if len(scores) != len(candidates):

            raise ValueError(
                "Score count does not match candidates"
            )

        if not np.isfinite(scores).all():

            raise ValueError(
                "Non-finite reranker scores detected"
            )

        reranked = []

        for candidate, score in zip(
            candidates,
            scores
        ):

            result = dict(candidate)

            result["hybrid_rank"] = candidate["rank"]

            result["reranker_score"] = float(score)

            result["retrieval_method"] = (
                "hybrid_reranked"
            )

            reranked.append(result)

        reranked.sort(
            key=lambda result: (
                -result["reranker_score"],
                -result["rrf_score"],
                result["chunk_id"]
            )
        )

        for rank, result in enumerate(
            reranked,
            start=1
        ):

            result["rank"] = rank

            result["rank_improvement"] = (
                result["hybrid_rank"] - rank
            )

        return reranked


    def retrieve(self, question, top_k=None):

        question = question.strip()

        if not question:

            raise ValueError(
                "Question cannot be empty"
            )

        if top_k is None:

            top_k = self.settings["top_k"]

        if (
            not isinstance(top_k, int)
            or top_k <= 0
            or top_k > self.settings["candidate_k"]
        ):

            raise ValueError(
                "Invalid top_k"
            )

        total_start = time.perf_counter()

        hybrid_start = time.perf_counter()

        hybrid_response = self.hybrid.retrieve(
            question,
            top_k=self.settings["candidate_k"]
        )

        hybrid_seconds = (
            time.perf_counter() - hybrid_start
        )

        candidates = hybrid_response["results"]

        reranking_start = time.perf_counter()

        reranked = self.rerank(
            question,
            candidates
        )

        reranking_seconds = (
            time.perf_counter() - reranking_start
        )

        final_results = reranked[:top_k]

        return {
            "question": question,

            "retrieval_method": "hybrid_reranked",

            "dense_candidates": hybrid_response[
                "dense_candidates"
            ],

            "sparse_candidates": hybrid_response[
                "sparse_candidates"
            ],

            "candidate_count": len(candidates),

            "returned_chunks": len(final_results),

            "hybrid_retrieval_seconds": round(
                hybrid_seconds,
                6
            ),

            "reranking_seconds": round(
                reranking_seconds,
                6
            ),

            "total_retrieval_seconds": round(
                time.perf_counter() - total_start,
                6
            ),

            "top_reranker_score": (
                reranked[0]["reranker_score"]
                if reranked
                else None
            ),

            "hybrid_results": candidates,

            "all_reranked_results": reranked,

            "results": final_results
        }


def display_results(response):

    print("\n" + "=" * 70)

    print("QUESTION:", response["question"])

    print("=" * 70)

    metrics = [
        "dense_candidates",
        "sparse_candidates",
        "candidate_count",
        "returned_chunks",
        "hybrid_retrieval_seconds",
        "reranking_seconds",
        "total_retrieval_seconds",
        "top_reranker_score"
    ]

    for metric in metrics:

        print(f"{metric}: {response[metric]}")

    print("\nBEFORE RERANKING:")

    for result in response["hybrid_results"]:

        print(
            f"Rank {result['rank']} | "
            f"RRF: {result['rrf_score']:.6f} | "
            f"{result['section']}"
        )

    print("\nAFTER RERANKING:")

    for result in response["results"]:

        print(
            f"\nRank {result['rank']} | "
            f"Cross-encoder score: "
            f"{result['reranker_score']:.6f}"
        )

        print(
            "Previous hybrid rank:",
            result["hybrid_rank"]
        )

        print(
            "Rank improvement:",
            result["rank_improvement"]
        )

        print("Chunk ID:", result["chunk_id"])

        print("Dense rank:", result["dense_rank"])

        print("Sparse rank:", result["sparse_rank"])

        print("Title:", result["title"])

        print("Section:", result["section"])

        print("Source:", result["source_url"])

        print("Preview:", result["text"][:300])

    if not response["results"]:

        print("No candidates available.")


def main():

    reranker = SnowflakeReranker()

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

        response = reranker.retrieve(question)

        display_results(response)

        results.append(response)

    output_path = (
        ROOT_DIR
        / "logs"
        / "reranking_test_results.json"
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

    print("RERANKING TEST SUMMARY")

    print("=" * 70)

    print("Total questions:", len(results))

    print(
        "Model load seconds:",
        reranker.model_load_seconds
    )

    metrics = [
        "candidate_count",
        "hybrid_retrieval_seconds",
        "reranking_seconds",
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

    print("\nTOP SCORE BY QUESTION:")

    for result in results:

        score = result["top_reranker_score"]

        score_text = (
            f"{score:.6f}"
            if score is not None
            else "None"
        )

        print(
            f"{score_text} | "
            f"{result['question']}"
        )

    print("\nResults saved to:", output_path)


if __name__ == "__main__":

    main()
