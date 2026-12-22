# AI Knowledge Assistant

A local AI-powered document assistant that allows users to upload PDF and TXT files, search their contents, and ask questions using natural language.

Built with Python, Streamlit, Ollama, and Retrieval-Augmented Generation (RAG).

## Application Preview

![AI Knowledge Assistant Screenshot](screenshots/app-demo.png)

## Live Demo

[Try the AI Knowledge Assistant](https://ai-knowledge-assistant-1.streamlit.app)

## Features

- Upload PDF and TXT documents.
- Extract and split document text into searchable chunks.
- Generate local embeddings using `nomic-embed-text`.
- Retrieve relevant document passages using cosine similarity.
- Generate context-grounded answers using `qwen2.5:3b`.
- Display source filenames to support answers.
- Maintain conversation history for follow-up questions.
- Persist uploaded documents and embeddings in SQLite.
- Manage the document library, including deleting documents.
- Avoid unsupported answers when information is missing.

## How It Works

The application uses a Retrieval-Augmented Generation (RAG) pipeline:

1. **Document ingestion:** Extracts text from uploaded PDF and TXT files.
2. **Chunking:** Splits documents into smaller overlapping sections.
3. **Embedding:** Converts text chunks into numerical vectors using Ollama.
4. **Storage:** Saves document chunks and embeddings in SQLite.
5. **Retrieval:** Converts each question into an embedding and retrieves relevant chunks using cosine similarity.
6. **Generation:** Sends the question and retrieved context to the local language model.
7. **Grounding:** Uses document evidence and source filenames to produce answers while avoiding unsupported claims.

## Technology Stack

- Python
- Streamlit
- Ollama
- Qwen 2.5 (3B)
- Nomic Embed Text
- SQLite
- NumPy
- PyPDF

## Requirements

- Python 3.10+
- Ollama
- Git

## Installation

Clone the repository:

```bash
git clone https://github.com/amirtcheva/ai-knowledge-assistant.git
cd ai-knowledge-assistant
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Install the Ollama models:

```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

Start the application:

```bash
streamlit run app.py
```

## Example Questions

Using the included sample documents:

- What does the security policy say about passwords?
- Are employees allowed to share company passwords?
- What happens if an employee shares their password?
- What does the policy say about reporting incidents?
- What is the capital of Japan?

The application uses retrieved document evidence rather than relying on the language model's general knowledge.

## Current Limitations

- The application runs locally and requires Ollama.
- Answer quality depends on document quality and retrieval relevance.
- Small language models may occasionally produce inconsistent responses.
- Source citations identify the retrieved document filename, not exact page numbers.

## Future Improvements

- User authentication and access control.
- Improved document-level and page-level citations.
- More advanced retrieval and reranking.
- Support for additional document formats.
- Automated evaluation of retrieval accuracy and answer grounding.

## Independent Software Project

Independently developed as a portfolio project using AI-assisted coding and debugging. AI tools served as development collaborators throughout implementation, while the project involved hands-on architecture, code integration, troubleshooting, testing, and refinement.

This project demonstrates practical skills in:

- Python development
- AI integration and local LLM deployment
- Retrieval-Augmented Generation (RAG)
- Semantic search and vector embeddings
- Prompt engineering and context management
- Document processing and information retrieval
- SQLite database design and persistence
- Streamlit application development
- Debugging, testing, and Git version control