
import time
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.generation.ollama_demo import generate_answer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

INDEX_PATH = Path("data/indexes/snowflake_demo.faiss")

TOP_K = 3


# Document order must match the saved FAISS index
DOCUMENTS = [
    "Snowflake warehouses consume credits while running.",
    "Auto-suspend reduces idle warehouse costs.",
    "Query history helps identify expensive SQL queries.",
    "Python is a general-purpose programming language.",
    "Manchester United is a football club.",
    "Right-sizing warehouses can reduce credit consumption."
]


def load_resources():

    print("Loading embedding model...")

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )

    print("Loading FAISS index...")

    index = faiss.read_index(str(INDEX_PATH))

    if index.ntotal != len(DOCUMENTS):
        raise ValueError(
            "Index and document count do not match."
        )

    if index.d != model.get_embedding_dimension():
        raise ValueError(
            "Index and embedding dimensions do not match."
        )

    print("Indexed documents:", index.ntotal)

    return model, index


def retrieve_documents(question, model, index, top_k=TOP_K):

    start_time = time.perf_counter()

    query_embedding = model.encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True
    ).astype(np.float32)

    scores, indices = index.search(
        query_embedding,
        min(top_k, index.ntotal)
    )

    retrieved = []

    for idx, score in zip(indices[0], scores[0]):

        if idx < 0:
            continue

        retrieved.append({
            "document_id": int(idx),
            "text": DOCUMENTS[idx],
            "score": float(score)
        })

    elapsed_time = time.perf_counter() - start_time

    return retrieved, elapsed_time


def build_prompt(question, retrieved_documents):

    context = "\n".join(
        f"[{doc['document_id'] + 1}] {doc['text']}"
        for doc in retrieved_documents
    )

    prompt = f"""
You are a Snowflake technical assistant.

Instructions:
- Answer using only the provided context.
- Do not invent facts or recommendations.
- Cite supporting documents using their source numbers.
- If the context is insufficient, say so.
- Keep the answer concise and under 100 words.

Context:
{context}

Question:
{question}

Answer:
"""

    return prompt.strip()


def main():

    model, index = load_resources()

    question = "How can I reduce Snowflake warehouse costs?"

    print("\nQuestion:", question)

    # Step 1: Retrieval
    retrieved, retrieval_time = retrieve_documents(
        question,
        model,
        index
    )

    print("\nRetrieved documents:")

    for rank, doc in enumerate(retrieved, start=1):

        print(
            f"{rank}. "
            f"Source [{doc['document_id'] + 1}] | "
            f"Score: {doc['score']:.6f}"
        )

        print(doc["text"])

    # Step 2: Prompt augmentation
    prompt = build_prompt(question, retrieved)

    print("\n" + "=" * 60)
    print("AUGMENTED PROMPT")
    print("=" * 60)

    print(prompt)

    # Step 3: Baseline generation
    print("\nGenerating baseline answer...")

    baseline, baseline_time = generate_answer(question)

    # Step 4: RAG generation
    print("Generating RAG answer...")

    rag_result, generation_time = generate_answer(prompt)

    # Step 5: Compare results
    print("\n" + "=" * 60)
    print("WITHOUT RAG")
    print("=" * 60)

    print(baseline["response"])

    print("\n" + "=" * 60)
    print("WITH RAG")
    print("=" * 60)

    print(rag_result["response"])

    # Step 6: Performance metrics
    print("\nPerformance metrics:")

    print(f"Retrieval time: {retrieval_time:.4f} seconds")

    print(f"Baseline generation: {baseline_time:.2f} seconds")

    print(f"RAG generation: {generation_time:.2f} seconds")

    print(
        f"Total RAG latency: "
        f"{retrieval_time + generation_time:.2f} seconds"
    )

    print(
        "Baseline prompt tokens:",
        baseline.get("prompt_eval_count", 0)
    )

    print(
        "RAG prompt tokens:",
        rag_result.get("prompt_eval_count", 0)
    )

    print(
        "Baseline generated tokens:",
        baseline.get("eval_count", 0)
    )

    print(
        "RAG generated tokens:",
        rag_result.get("eval_count", 0)
    )

    print(
        "RAG completion reason:",
        rag_result.get("done_reason")
    )


if __name__ == "__main__":
    main()
