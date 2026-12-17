
import sqlite3
import json
import numpy as np

DB_PATH = "knowledge_base.db"


def initialize_database():
    """Create the document storage table if it doesn't exist."""

    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding TEXT NOT NULL
            )
        """)


def save_documents(documents, sources, embeddings):
    """Save document chunks and their embeddings."""

    initialize_database()

    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("DELETE FROM documents")

        for document, source, embedding in zip(
            documents, sources, embeddings
        ):
            connection.execute(
                """
                INSERT INTO documents (source, content, embedding)
                VALUES (?, ?, ?)
                """,
                (
                    source,
                    document,
                    json.dumps(embedding.tolist())
                )
            )


def load_documents():
    """Load saved documents and embeddings."""

    initialize_database()

    with sqlite3.connect(DB_PATH) as connection:
        rows = connection.execute(
            "SELECT source, content, embedding FROM documents"
        ).fetchall()

    sources = [row[0] for row in rows]
    documents = [row[1] for row in rows]

    embeddings = np.array([
        json.loads(row[2]) for row in rows
    ])

    return documents, sources, embeddings
