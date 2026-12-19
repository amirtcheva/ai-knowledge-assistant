
import streamlit as st

st.set_page_config(
    page_title="Enterprise AI Knowledge Assistant",
    page_icon="🧠",
    layout="wide"
)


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

    # Check whether saved embeddings use the current model.
    if documents:
        test_embedding = create_embeddings([documents[0]])

        if (
            embeddings.ndim != 2
            or embeddings.shape[1] != test_embedding.shape[1]
        ):
            embeddings = create_embeddings(documents)
            save_documents(documents, sources, embeddings)

    st.session_state.documents = documents
    st.session_state.sources = sources
    st.session_state.embeddings = embeddings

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

/* Chat message readability */
.stChatMessage {
    color: #1f2937 !important;
}

.stChatMessage p,
.stChatMessage li,
.stChatMessage span {
    color: #1f2937 !important;
}

/* Final file uploader contrast fix */
[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] {
    background-color: #FFFFFF !important;
    color: #263B59 !important;
    border: 1px solid #D6DFEB !important;
    border-radius: 10px !important;
}

[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] * {
    background-color: transparent !important;
    color: #263B59 !important;
}

[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] {
    background-color: #FFFFFF !important;
    border: 1px dashed #9AACC5 !important;
    border-radius: 12px !important;
    outline: none !important;
}

[data-testid="stFileUploader"] button {
    background-color: #2457A7 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
}

[data-testid="stFileUploader"] button * {
    color: #FFFFFF !important;
}

/* Force uploaded file card text to be readable */
[data-testid="stFileUploaderFile"] {
    background: #FFFFFF !important;
    color: #263B59 !important;
}

[data-testid="stFileUploaderFile"] * {
    color: #263B59 !important;
    -webkit-text-fill-color: #263B59 !important;
}

[data-testid="stFileUploaderFile"] svg {
    color: #263B59 !important;
    fill: none !important;
}

/* Preserve the remove button styling */
[data-testid="stFileUploaderFile"] button {
    background-color: #FFFFFF !important;
}

/* Fix uploaded document filename */
[data-testid="stFileChipName"] {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    font-weight: 600 !important;
}

/* Fix uploaded document size and metadata */
[data-testid="stFileUploaderFile"] small,
[data-testid="stFileUploaderFile"] span {
    color: #263B59 !important;
    -webkit-text-fill-color: #263B59 !important;
}

/* Fix chat question input contrast */
[data-testid="stChatInputTextArea"] {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    background-color: #263B59 !important;
    caret-color: #FFFFFF !important;
}

[data-testid="stChatInputTextArea"]::placeholder {
    color: #CBD5E1 !important;
    -webkit-text-fill-color: #CBD5E1 !important;
    opacity: 1 !important;
}

/* Chat question input - light background */
[data-testid="stChatInputTextArea"] {
    background-color: #FFFFFF !important;
    color: #263B59 !important;
    -webkit-text-fill-color: #263B59 !important;
    caret-color: #263B59 !important;
}

[data-testid="stChatInputTextArea"]::placeholder {
    color: #718096 !important;
    -webkit-text-fill-color: #718096 !important;
    opacity: 1 !important;
}

/* Chat input surrounding container */
[data-testid="stChatInput"] {
    background-color: #FFFFFF !important;
    border: 1px solid #D6DFEB !important;
    border-radius: 12px !important;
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

# Initialize conversation history
if "messages" not in st.session_state:
    st.session_state.messages = []

if st.button("Clear conversation"):
    st.session_state.messages = []
    st.rerun()

# Question and answer interface
if "documents" in st.session_state:

    st.divider()


st.subheader("Ask your documents")

# Display previous conversation messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about your documents...")




if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.spinner("Searching documents and generating answer..."):
        try:
            results = search_documents(
                question,
                st.session_state.documents,
                st.session_state.embeddings,
                sources=st.session_state.sources,
                top_k=3
            )

            if not results:
                answer = "I cannot find sufficient evidence in the uploaded documents."
            else:
                answer = generate_answer(
                    question,
                    results,
                    st.session_state.messages[:-1]
                )

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

            st.rerun()

        except Exception as error:
            st.error(f"Answer generation error: {error}")


if "debug_results" in st.session_state:
    st.write("DEBUG — Retrieved results:", st.session_state["debug_results"])