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


def search_documents(question, documents, embeddings, sources=None, top_k=3, threshold=0.25):
    """Find relevant document chunks using cosine similarity."""

    if not documents or embeddings.size == 0:
        return []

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

    # Keep only results above the relevance threshold
    best_indices = [
        i for i in np.argsort(scores)[::-1]
        if scores[i] >= threshold
    ][:top_k]

    return [
        {
            "text": documents[i],
            "source": sources[i] if sources else "Uploaded document",
            "score": float(scores[i]),
            "index": int(i)
        }
        for i in best_indices
    ]
