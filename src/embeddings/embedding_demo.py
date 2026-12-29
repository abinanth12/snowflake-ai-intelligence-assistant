from sentence_transformers import SentenceTransformer
import numpy as np


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main():

    # Sample knowledge base
    documents = [
        "Snowflake warehouses consume credits while running.",
        "Auto-suspend reduces idle warehouse costs.",
        "Query history helps identify expensive SQL queries.",
        "Python is a general-purpose programming language.",
        "Manchester United is a football club.",
        "Right-sizing warehouses can reduce credit consumption."
    ]

    # Load embedding model
    print("Loading embedding model...")

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )

    # Generate document embeddings
    embeddings = model.encode(
        documents,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    print("\nDocument count:", len(documents))
    print("Embedding shape:", embeddings.shape)
    print("Embedding dimension:", embeddings.shape[1])
    print("Data type:", embeddings.dtype)

    # Inspect embeddings
    for i, document in enumerate(documents):

        print(f"\nDocument {i + 1}:")
        print(document)

        print("First 5 embedding values:")
        print(embeddings[i][:5])

        print("Vector norm:")
        print(np.linalg.norm(embeddings[i]))

    # Generate query embedding
    question = "How can I reduce Snowflake costs?"

    query_embedding = model.encode(
        question,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    print("\nQuestion:", question)
    print("Query embedding shape:", query_embedding.shape)
    print("First 5 values:", query_embedding[:5])


if __name__ == "__main__":
    main()