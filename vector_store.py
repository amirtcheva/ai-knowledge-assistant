import ollama
import numpy as np

EMBED_MODEL = "nomic-embed-text"


def create_embeddings(texts):
    """Convert text chunks into numerical vectors."""

    response = ollama.embed(
        model=EMBED_MODEL,
        input=texts
    )

    return np.array(response.embeddings)


def search_documents(question, documents, embeddings, sources=None, top_k=3):
    """Find document chunks most relevant to a question."""

    question_embedding = create_embeddings([question])[0]

    # Calculate cosine similarity
    scores = (
        embeddings @ question_embedding
        / (
            np.linalg.norm(embeddings, axis=1)
            * np.linalg.norm(question_embedding)
            + 1e-10
        )
    )

    # Return highest-scoring chunks
    best_indices = np.argsort(scores)[::-1][:top_k]

    return [
        {
            "text": documents[i],
            "source": sources[i] if sources else "Uploaded document",
            "score": float(scores[i]),
            "index": int(i)
        }
        for i in best_indices
    ]

    print("DEBUG — SOURCES RECEIVED:", sources)