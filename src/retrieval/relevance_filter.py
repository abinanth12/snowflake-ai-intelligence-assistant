
import json
import math
import time
from pathlib import Path

import yaml

from src.retrieval.reranker import SnowflakeReranker


ROOT_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = ROOT_DIR / "configs" / "sources.yaml"


class RelevanceFilter:

    def __init__(self, config_path=CONFIG_PATH):

        self.config = yaml.safe_load(
            Path(config_path).read_text(
                encoding="utf-8"
            )
        )

        self.settings = self.config["relevance"]

        self.rejection_threshold = float(
            self.settings["rejection_threshold"]
        )

        self.strong_threshold = float(
            self.settings["strong_threshold"]
        )

        self.min_chunk_score = float(
            self.settings["min_chunk_score"]
        )

        self.max_context_chunks = self.settings[
            "max_context_chunks"
        ]

        self.validate_settings()

        print("\nRelevance filter initialized")

        print(
            "Rejection threshold:",
            self.rejection_threshold
        )

        print(
            "Strong threshold:",
            self.strong_threshold
        )

        print(
            "Minimum chunk score:",
            self.min_chunk_score
        )


    def validate_settings(self):

        thresholds = [
            self.rejection_threshold,
            self.strong_threshold,
            self.min_chunk_score
        ]

        if not all(
            math.isfinite(value)
            for value in thresholds
        ):

            raise ValueError(
                "Thresholds must be finite"
            )

        if (
            self.rejection_threshold
            >= self.strong_threshold
        ):

            raise ValueError(
                "Rejection threshold must be "
                "below strong threshold"
            )

        if (
            not isinstance(
                self.max_context_chunks, int
            )
            or self.max_context_chunks <= 0
        ):

            raise ValueError(
                "max_context_chunks must be "
                "a positive integer"
            )


    def classify(self, top_score):

        if top_score is None:

            return "rejected"

        if not math.isfinite(top_score):

            raise ValueError(
                "Invalid relevance score"
            )

        if top_score < self.rejection_threshold:

            return "rejected"

        if top_score < self.strong_threshold:

            return "weak"

        return "strong"


    def filter(self, retrieval_response):

        start_time = time.perf_counter()

        candidates = retrieval_response[
            "all_reranked_results"
        ]

        top_score = (
            candidates[0]["reranker_score"]
            if candidates
            else None
        )

        relevance_status = self.classify(
            top_score
        )

        eligible_chunks = [
            dict(chunk)
            for chunk in candidates
            if chunk["reranker_score"]
            >= self.min_chunk_score
        ]

        if relevance_status == "rejected":

            selected_chunks = []

            next_action = "abstain"

            reason = (
                "No sufficiently relevant "
                "documentation was retrieved."
            )

        elif not eligible_chunks:

            selected_chunks = []

            next_action = "abstain"

            reason = (
                "No chunks passed the "
                "minimum chunk score."
            )

        elif relevance_status == "weak":

            selected_chunks = eligible_chunks[
                :self.max_context_chunks
            ]

            next_action = "rewrite_query"

            reason = (
                "Potentially relevant evidence "
                "was found, but retrieval quality "
                "is weak."
            )

        else:

            selected_chunks = eligible_chunks[
                :self.max_context_chunks
            ]

            next_action = "generate"

            reason = (
                "Retrieved evidence passed "
                "the relevance gate."
            )

        for context_rank, chunk in enumerate(
            selected_chunks,
            start=1
        ):

            chunk["context_rank"] = context_rank

        return {
            "question": retrieval_response[
                "question"
            ],

            "relevance_status": relevance_status,

            "next_action": next_action,

            "reason": reason,

            "top_reranker_score": top_score,

            "candidate_count": len(candidates),

            "eligible_chunk_count": len(
                eligible_chunks
            ),

            "filtered_chunk_count": (
                len(candidates)
                - len(eligible_chunks)
            ),

            "context_chunk_count": len(
                selected_chunks
            ),

            "generation_allowed": (
                next_action == "generate"
            ),

            "results": selected_chunks,

            "filtering_seconds": round(
                time.perf_counter() - start_time,
                6
            )
        }


def display_results(response):

    print("\n" + "=" * 70)

    print("QUESTION:", response["question"])

    print("=" * 70)

    metrics = [
        "relevance_status",
        "next_action",
        "top_reranker_score",
        "candidate_count",
        "eligible_chunk_count",
        "filtered_chunk_count",
        "context_chunk_count",
        "generation_allowed",
        "filtering_seconds"
    ]

    for metric in metrics:

        print(f"{metric}: {response[metric]}")

    print("Reason:", response["reason"])

    print("\nSELECTED CONTEXT:")

    for chunk in response["results"]:

        print(
            f"\nContext rank: "
            f"{chunk['context_rank']}"
        )

        print(
            f"Score: "
            f"{chunk['reranker_score']:.6f}"
        )

        print("Chunk ID:", chunk["chunk_id"])

        print("Section:", chunk["section"])

        print("Preview:", chunk["text"][:250])

    if not response["results"]:

        print("No context selected.")


def main():

    reranker = SnowflakeReranker()

    relevance_filter = RelevanceFilter()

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

        retrieval_response = reranker.retrieve(
            question
        )

        filtered_response = relevance_filter.filter(
            retrieval_response
        )

        display_results(filtered_response)

        results.append(filtered_response)

    output_path = (
        ROOT_DIR
        / "logs"
        / "relevance_test_results.json"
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

    print("RELEVANCE FILTER SUMMARY")

    print("=" * 70)

    print("Total questions:", len(results))

    for status in [
        "strong",
        "weak",
        "rejected"
    ]:

        count = sum(
            result["relevance_status"] == status
            for result in results
        )

        print(f"{status}: {count}")

    generation_allowed = sum(
        result["generation_allowed"]
        for result in results
    )

    print(
        "Generation allowed:",
        generation_allowed
    )

    print(
        "Generation blocked:",
        len(results) - generation_allowed
    )

    average_filtering_seconds = sum(
        result["filtering_seconds"]
        for result in results
    ) / len(results)

    print(
        "Average filtering seconds:",
        round(average_filtering_seconds, 6)
    )

    print("\nResults saved to:", output_path)


if __name__ == "__main__":

    main()
