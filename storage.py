
import sqlite3
import json
import numpy as np

DB_PATH = "knowledge_base.db"


def initialize_database():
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
    """Save documents while preserving other uploaded files."""

    initialize_database()

    with sqlite3.connect(DB_PATH) as connection:

        # Replace existing versions of files with the same filename.
        for source in dict.fromkeys(sources):
            connection.execute(
                "DELETE FROM documents WHERE source = ?",
                (source,)
            )

        # Insert chunks, avoiding duplicates within the upload.
        for document, source, embedding in zip(
            documents, sources, embeddings
        ):
            connection.execute(
                """
                INSERT INTO documents (source, content, embedding)
                SELECT ?, ?, ?
                WHERE NOT EXISTS (
                    SELECT 1 FROM documents
                    WHERE source = ? AND content = ?
                )
                """,
                (
                    source,
                    document,
                    json.dumps(embedding.tolist()),
                    source,
                    document
                )
            )


def load_documents():
    initialize_database()

    with sqlite3.connect(DB_PATH) as connection:
        rows = connection.execute(
            """
            SELECT source, content, embedding
            FROM documents
            ORDER BY id
            """
        ).fetchall()

    sources = [row[0] for row in rows]
    documents = [row[1] for row in rows]

    if rows:
        embeddings = np.array([
            json.loads(row[2]) for row in rows
        ])
    else:
        embeddings = np.empty((0, 0))

    return documents, sources, embeddings


def delete_document(source):
    """Delete all chunks belonging to one document."""

    initialize_database()

    with sqlite3.connect(DB_PATH) as connection:
        connection.execute(
            "DELETE FROM documents WHERE source = ?",
            (source,)
        )
