
import streamlit as st

from storage import (
    initialize_database,
    save_documents,
    load_documents,
    delete_document
)

from document_processor import extract_text, chunk_text
from vector_store import create_embeddings, search_documents
from rag import generate_answer



# Initialize persistent storage
initialize_database()

# Restore previously saved documents
if "documents" not in st.session_state:
    documents, sources, embeddings = load_documents()

    st.session_state.documents = documents
    st.session_state.sources = sources
    st.session_state.embeddings = embeddings


st.set_page_config(
    page_title="Enterprise AI Knowledge Assistant",
    page_icon="🧠",
    layout="wide"
)


st.markdown("""
<style>
    /* Overall application */
    .stApp {
        background-color: #F5F7FB;
        color: #17243A;
    }

    /* Main content width */
    .block-container {
        max-width: 1200px;
        padding-top: 2.5rem;
        padding-bottom: 3rem;
    }

    /* Main headings */
    h1, h2, h3 {
        color: #142B4A !important;
        font-family: Arial, sans-serif;
        letter-spacing: -0.5px;
    }

    h1 {
        font-size: 2.2rem !important;
        font-weight: 700 !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #142B4A;
    }

    [data-testid="stSidebar"] * {
        color: #FFFFFF;
    }

    /* Buttons */
    .stButton > button {
        background-color: #2457A7;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.55rem 1.2rem;
        font-weight: 600;
    }

    .stButton > button:hover {
        background-color: #183F7C;
        color: white;
        border: none;
    }

    /* Input fields */
    .stTextInput input {
        border-radius: 8px;
        border: 1px solid #D6DFEB;
        padding: 0.75rem;
    }

    /* File uploader */
    [data-testid="stFileUploader"] {
        background-color: white;
        border: 1px dashed #AABBD1;
        border-radius: 10px;
        padding: 1rem;
    }

    /* Expandable source panels */
    [data-testid="stExpander"] {
        background-color: white;
        border: 1px solid #E1E7F0;
        border-radius: 8px;
    }

    /* Divider */
    hr {
        border-color: #E1E7F0;
    }


/* File uploader - light enterprise styling */
[data-testid="stFileUploaderDropzone"] {
    background-color: #FFFFFF !important;
    border: 1px dashed #9AACC5 !important;
    border-radius: 12px !important;
}

[data-testid="stFileUploaderDropzone"] * {
    color: #263B59 !important;
}

[data-testid="stFileUploaderDropzone"] button {
    background-color: #2457A7 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 7px !important;
}

[data-testid="stFileUploaderDropzone"] button * {
    color: #FFFFFF !important;
}

[data-testid="stFileUploader"] {
    background-color: transparent !important;
    border: none !important;
}


/* Improve text contrast throughout the app */
.stApp,
.stApp p,
.stApp label {
    color: #263B59 !important;
}

/* Upload labels */
[data-testid="stFileUploader"] label {
    color: #263B59 !important;
}

/* Uploaded file names and metadata */
[data-testid="stFileUploaderFile"] {
    background-color: #FFFFFF !important;
}

[data-testid="stFileUploaderFile"] * {
    color: #263B59 !important;
}

/* Question input label */
[data-testid="stTextInput"] label {
    color: #263B59 !important;
    font-weight: 600;
}

/* Question input field */
.stTextInput input {
    background-color: #FFFFFF !important;
    color: #17243A !important;
    border: 1px solid #D6DFEB !important;
    border-radius: 9px !important;
    min-height: 48px;
}

/* Placeholder text */
.stTextInput input::placeholder {
    color: #8290A5 !important;
}


/* Force white text on all action buttons */
.stButton > button,
.stButton > button p,
.stButton > button span {
    color: #FFFFFF !important;
}

/* Keep buttons blue on hover */
.stButton > button:hover,
.stButton > button:hover p,
.stButton > button:hover span {
    color: #FFFFFF !important;
}


/* Sidebar: force readable white text */
[data-testid="stSidebar"] {
    background-color: #142B4A !important;
}

[data-testid="stSidebar"] *,
[data-testid="stSidebar"] a,
[data-testid="stSidebar"] a:visited,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #FFFFFF !important;
}

/* Sidebar secondary text */
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
    color: #D1DCEC !important;
}

/* Sidebar dividers */
[data-testid="stSidebar"] hr {
    border-color: #526782 !important;
}



</style>
""", unsafe_allow_html=True)


# Sidebar: document library and system status
with st.sidebar:

    st.markdown("## 🧠 Knowledge AI")
    st.caption("Enterprise knowledge workspace")

    st.divider()

    st.markdown("### Workspace")

    if "documents" in st.session_state:
        st.success("Knowledge base ready")

        unique_sources = list(
            dict.fromkeys(st.session_state.sources)
        )
        st.caption(
             f"{len(st.session_state.documents)} searchable chunks"
        )

        st.caption(f"{len(unique_sources)} documents indexed")

        st.markdown("### Document library")


        for source in unique_sources:
            col1, col2 = st.columns([4, 1])

            with col1:
                st.markdown(f"📄 {source}")

            with col2:
                if st.button("✕", key=f"delete_{source}"):
                    delete_document(source)

                    # Reload documents from the database
                    documents, sources, embeddings = load_documents()

                    st.session_state.documents = documents
                    st.session_state.sources = sources
                    st.session_state.embeddings = embeddings

                    st.rerun()


    else:
        st.info("No documents indexed yet.")
        st.caption("Upload documents to build your knowledge base.")

    st.divider()

    st.markdown("### AI configuration")
    st.caption("Language model: Qwen 2.5 3B")
    st.caption("Embedding model: Nomic Embed Text")
    st.caption("Processing: Local")

st.title("Knowledge Assistant")
st.caption("Your company's knowledge, intelligently connected.")


# Document upload
uploaded_files = st.file_uploader(
    "Upload PDF or TXT documents",
    type=["pdf", "txt"],
    accept_multiple_files=True
)

if uploaded_files and st.button(
    "Process documents",
    key="process_documents_button"
):
    new_documents = []
    new_sources = []

    with st.spinner("Reading and processing documents..."):

        try:
            for file in uploaded_files:
                text = extract_text(file)
                chunks = chunk_text(text)

                new_documents.extend(chunks)
                new_sources.extend([file.name] * len(chunks))

            if not new_documents:
                st.error("No readable text found.")
                st.stop()

            new_embeddings = create_embeddings(new_documents)

            # Save new documents to SQLite
            save_documents(
                new_documents,
                new_sources,
                new_embeddings
            )

            # Reload everything, including previous documents
            documents, sources, embeddings = load_documents()

            st.session_state.documents = documents
            st.session_state.sources = sources
            st.session_state.embeddings = embeddings

            st.success(
                f"Successfully processed {len(new_documents)} chunks "
                f"from {len(uploaded_files)} documents."
            )

            st.rerun()

        except Exception as error:
            st.error(f"Processing error: {error}")


# if uploaded_files and st.button("Process documents"):

    documents = []
    sources = []

    with st.spinner("Reading and processing documents..."):

        for file in uploaded_files:
            text = extract_text(file)
            chunks = chunk_text(text)

            documents.extend(chunks)
            sources.extend([file.name] * len(chunks))

        if not documents:
            st.error("No readable text found.")
            st.stop()

        try:
            embeddings = create_embeddings(documents)

            st.session_state.documents = documents
            st.session_state.sources = sources
            st.session_state.embeddings = embeddings

            st.success(
                f"Successfully processed {len(documents)} chunks "
                f"from {len(uploaded_files)} documents."
            )

        except Exception as error:
            st.error(f"Processing error: {error}")


# Question and answer interface
if "documents" in st.session_state:

    st.divider()

    st.subheader("Ask your documents")

    question = st.text_input(
        "What would you like to know?"
    )

if st.button("Ask AI", key="ask_ai_button") and question.strip():
        with st.spinner("Searching documents and generating answer..."):

            try:
                results = search_documents(
                    question,
                    st.session_state.documents,
                    st.session_state.embeddings,
                    top_k=3
                )

                answer = generate_answer(question, results)

                st.markdown("### Answer")

                with st.container(border=True):
                    st.markdown("**Knowledge Assistant**")
                    st.write(answer)

                st.markdown("### Supporting evidence")

                for index, result in enumerate(results):

                    source_index = result["index"]
                    source_name = st.session_state.sources[source_index]

                    with st.container(border=True):
                        st.markdown(
                            f"**Source {index + 1} · {source_name}**"
                        )

                        st.caption(
                            f"Relevance score: {result['score']:.3f}"
                        )

                        st.write(result["text"])


                for index, result in enumerate(results):

                    source_index = result["index"]

                    with st.expander(
                        f"Source {index + 1} | "
                        f"Similarity: {result['score']:.3f}"
                    ):
                        st.write(
                            st.session_state.sources[source_index]
                        )
                        st.write(result["text"])

            except Exception as error:
                st.error(f"Answer generation error: {error}")
