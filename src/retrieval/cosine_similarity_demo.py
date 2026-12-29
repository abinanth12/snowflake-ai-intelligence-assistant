
import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def cosine_similarity(vector_a, vector_b):
    dot_product = np.dot(vector_a, vector_b)

    norm_a = np.linalg.norm(vector_a)
    norm_b = np.linalg.norm(vector_b)

    return dot_product / (norm_a * norm_b)


def main():

    documents = [
        "Snowflake warehouses consume credits while running.",
        "Auto-suspend reduces idle warehouse costs.",
        "Query history helps identify expensive SQL queries.",
        "Python is a general-purpose programming language.",
        "Manchester United is a football club.",
        "Right-sizing warehouses can reduce credit consumption."
    ]

    print("Loading embedding model...")

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )

    document_embeddings = model.encode(
        documents,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    question = "How can I reduce Snowflake costs?"

    query_embedding = model.encode(
        question,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    # Method 1: Manual cosine similarity
    manual_scores = []

    for embedding in document_embeddings:

        score = cosine_similarity(
            query_embedding,
            embedding
        )

        manual_scores.append(score)

    manual_scores = np.array(manual_scores)

    # Method 2: Vectorized similarity
    vectorized_scores = document_embeddings @ query_embedding

    print("\nQuestion:", question)

    print("\nAll document similarity scores:")

    for i, score in enumerate(vectorized_scores):

        print(f"\nDocument {i + 1}")
        print(f"Text: {documents[i]}")
        print(f"Similarity: {score:.6f}")

    # Validate both implementations
    print(
        "\nManual and vectorized scores match:",
        np.allclose(
            manual_scores,
            vectorized_scores,
            atol=1e-6
        )
    )

    # Sort documents by similarity
    ranked_indices = np.argsort(vectorized_scores)[::-1]

    print("\nDocuments ranked by relevance:")

    for rank, idx in enumerate(ranked_indices, start=1):

        print(
            f"{rank}. "
            f"Score: {vectorized_scores[idx]:.6f} | "
            f"{documents[idx]}"
        )

    # Retrieve Top-K documents
    top_k = 3

    top_indices = ranked_indices[:top_k]

    retrieved_documents = [
        documents[idx]
        for idx in top_indices
    ]

    print(f"\nTop-{top_k} retrieved documents:")

    for rank, document in enumerate(
        retrieved_documents,
        start=1
    ):
        print(f"{rank}. {document}")


if __name__ == "__main__":
    main()
