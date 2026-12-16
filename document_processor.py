
from pypdf import PdfReader


def extract_text(file):
    """Extract text from a PDF or TXT file."""

    filename = file.name.lower()

    if filename.endswith(".pdf"):
        reader = PdfReader(file)
        return "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    if filename.endswith(".txt"):
        return file.getvalue().decode(
            "utf-8",
            errors="replace"
        )

    raise ValueError("Unsupported file type")


def chunk_text(text, chunk_size=1000, overlap=150):
    """Split text into overlapping chunks."""

    chunks = []

    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks
