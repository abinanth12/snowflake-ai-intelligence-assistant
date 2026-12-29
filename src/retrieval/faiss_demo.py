
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

INDEX_PATH = Path("data/indexes/snowflake_demo.faiss")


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

    # Generate document embeddings
    document_embeddings = model.encode(
        documents,
        normalize_embeddings=True,
        convert_to_numpy=True
    ).astype(np.float32)

    dimension = document_embeddings.shape[1]

    print("\nEmbedding shape:", document_embeddings.shape)
    print("Embedding dimension:", dimension)

    # Create FAISS index
    index = faiss.IndexFlatIP(dimension)

    print("\nIndex created successfully")
    print("Vectors before insertion:", index.ntotal)

    # Insert document embeddings
    index.add(document_embeddings)

    print("Vectors after insertion:", index.ntotal)

    # Generate query embedding
    question = "How can I reduce Snowflake costs?"

    query_embedding = model.encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True
    ).astype(np.float32)

    print("\nQuery:", question)
    print("Query shape:", query_embedding.shape)

    # Retrieve Top-K documents
    top_k = 3

    scores, indices = index.search(
        query_embedding,
        top_k
    )

    print("\nFAISS similarity scores:")
    print(scores)

    print("\nFAISS document indices:")
    print(indices)

    print(f"\nTop-{top_k} FAISS results:")

    for rank, (idx, score) in enumerate(
        zip(indices[0], scores[0]),
        start=1
    ):
        print(
            f"{rank}. Score: {score:.6f} | "
            f"{documents[idx]}"
        )

    # Validate against NumPy
    numpy_scores = (
        document_embeddings @ query_embedding[0]
    )

    numpy_indices = np.argsort(
        numpy_scores
    )[::-1][:top_k]

    numpy_top_scores = numpy_scores[numpy_indices]

    print("\nValidation against NumPy:")

    print(
        "Rankings match:",
        np.array_equal(
            indices[0],
            numpy_indices
        )
    )

    print(
        "Similarity scores match:",
        np.allclose(
            scores[0],
            numpy_top_scores,
            atol=1e-6
        )
    )

    # Save index to disk
    INDEX_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    faiss.write_index(
        index,
        str(INDEX_PATH)
    )

    print("\nIndex saved to:", INDEX_PATH)
    print("Index size:", INDEX_PATH.stat().st_size, "bytes")

    # Reload saved index
    loaded_index = faiss.read_index(
        str(INDEX_PATH)
    )

    loaded_scores, loaded_indices = loaded_index.search(
        query_embedding,
        top_k
    )

    print("\nReloaded index vector count:", loaded_index.ntotal)

    print(
        "Reloaded index rankings match:",
        np.array_equal(indices, loaded_indices)
    )

    print(
        "Reloaded index scores match:",
        np.allclose(scores, loaded_scores, atol=1e-6)
    )


if __name__ == "__main__":
    main()
