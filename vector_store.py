
import numpy as np
from fastembed import TextEmbedding
from functools import lru_cache

EMBED_MODEL = "BAAI/bge-small-en-v1.5"


@lru_cache(maxsize=1)
def get_embedding_model():
    """Load the embedding model once and reuse it."""
    return TextEmbedding(model_name=EMBED_MODEL)


def create_embeddings(texts):
    """Convert text chunks into numerical vectors."""
    model = get_embedding_model()
    embeddings = list(model.embed(texts))
    return np.array(embeddings)


def search_documents(question, documents, embeddings, sources=None, top_k=3, threshold=0.25):
    """Find relevant document chunks using cosine similarity."""

    if not documents or embeddings.size == 0:
        return []

    question_embedding = create_embeddings([question])[0]

    scores = (
        embeddings @ question_embedding
        / (
            np.linalg.norm(embeddings, axis=1)
            * np.linalg.norm(question_embedding)
            + 1e-10
        )
    )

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
