# FEHB Plan Q&A Dashboard

Interactive web dashboard for asking questions about Federal Employee Health Benefits plans. Built with Streamlit on top of a RAG pipeline — the same retrieval-augmented generation system from [doc-qa-rag](https://github.com/bbatch80/doc-qa-rag), now with a visual interface.

## What This Demonstrates

- **Streamlit**: Python-native web apps for AI demos and internal tools
- **RAG with a UI**: Making an AI pipeline accessible to non-technical users
- **Streaming responses**: Token-by-token LLM output via OpenAI streaming API
- **Session state**: Maintaining conversation history across interactions
- **Caching**: Expensive resources loaded once, not on every interaction
- **Transparency**: Showing retrieved sources alongside the answer

## Setup

    git clone <repo-url>
    cd rag-dashboard
    uv sync
    export OPENAI_API_KEY='your-key-here'

You need the ChromaDB vector store from doc-qa-rag already built. Set the path:

    export CHROMA_DIR='/path/to/doc-qa-rag/chroma_db'

Launch the dashboard:

    uv run streamlit run src/rag_dashboard/app.py

Opens in your browser at http://localhost:8501.

## Testing

    uv run pytest -v

## Project Structure

    src/rag_dashboard/
        config.py   - Settings and environment configuration
        rag.py      - RAG engine (embed, search, generate)
        app.py      - Streamlit application
    tests/          - Unit tests
