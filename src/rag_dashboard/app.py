"""Streamlit application — interactive Q&A dashboard for FEHB plans."""

import streamlit as st
from openai import OpenAI

from rag_dashboard.config import get_api_key, get_chroma_dir
from rag_dashboard.rag import get_collection, generate_stream, retrieve


@st.cache_resource
def load_collection():
    """Load the ChromaDB collection once and cache across reruns."""
    return get_collection()


@st.cache_resource
def load_openai_client():
    """Create the OpenAI client once and cache across reruns."""
    return OpenAI(api_key=get_api_key())


def init_session():
    """Initialize session state for conversation history."""
    if "history" not in st.session_state:
        st.session_state.history = []


def display_result(entry: dict) -> None:
    """Render a single Q&A exchange from history."""
    st.markdown(f"**Q:** {entry['question']}")
    st.markdown(entry["answer"])

    sources = entry["sources"]
    citation_parts = [f"{s['plan'].replace('.pdf', '')} p.{s['page']}" for s in sources]
    st.caption(f"Sources: {', '.join(citation_parts)}")

    with st.expander("View retrieved context"):
        for i, chunk in enumerate(entry["chunks"], 1):
            source_label = chunk["source"].replace(".pdf", "")
            st.markdown(f"**Chunk {i}** — {source_label}, page {chunk['page']}")
            st.text(chunk["text"][:500])
            st.divider()


def main():
    """Run the Streamlit dashboard."""
    st.set_page_config(page_title="FEHB Plan Q&A", page_icon="🏥", layout="wide")

    st.title("FEHB Plan Q&A")
    st.markdown("Ask questions about Federal Employee Health Benefits plans. Answers are grounded in actual plan documents.")

    init_session()

    # Sidebar
    with st.sidebar:
        st.header("About")
        st.markdown(
            "This dashboard uses **Retrieval-Augmented Generation** (RAG) "
            "to answer questions from real FEHB plan brochures."
        )
        st.subheader("Plans Loaded")
        st.markdown("- Blue Cross Blue Shield Standard\n- Aetna Open Access\n- GEHA High Deductible")
        st.divider()
        if st.button("Clear History"):
            st.session_state.history = []
            st.rerun()

    # Load resources
    chroma_dir = get_chroma_dir()
    if not chroma_dir.exists():
        st.error(
            f"ChromaDB directory not found: {chroma_dir}\n\n"
            "Run the doc-qa-rag ingestion pipeline first, or set the "
            "CHROMA_DIR environment variable."
        )
        return

    collection = load_collection()
    client = load_openai_client()

    # Display past conversation history
    for entry in st.session_state.history:
        display_result(entry)

    # Question input
    question = st.chat_input("Ask a question about FEHB plans...")

    if question:
        st.markdown(f"**Q:** {question}")

        # Retrieve relevant chunks
        with st.spinner("Searching documents..."):
            retrieval = retrieve(question, collection, client)

        # Stream the LLM response
        answer = st.write_stream(generate_stream(question, retrieval["context"], client))

        # Show sources
        sources = retrieval["sources"]
        citation_parts = [f"{s['plan'].replace('.pdf', '')} p.{s['page']}" for s in sources]
        st.caption(f"Sources: {', '.join(citation_parts)}")

        with st.expander("View retrieved context"):
            for i, chunk in enumerate(retrieval["chunks"], 1):
                source_label = chunk["source"].replace(".pdf", "")
                st.markdown(f"**Chunk {i}** — {source_label}, page {chunk['page']}")
                st.text(chunk["text"][:500])
                st.divider()

        # Save to history
        st.session_state.history.append({
            "question": question,
            "answer": answer,
            "sources": sources,
            "chunks": retrieval["chunks"],
        })


if __name__ == "__main__":
    main()
