"""RAG engine — retrieves relevant chunks and generates answers."""

from openai import OpenAI

import chromadb

from .config import (
    CHAT_MODEL,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    MAX_TOKENS,
    N_RESULTS,
    SYSTEM_PROMPT,
    TEMPERATURE,
    get_api_key,
    get_chroma_dir,
)


def get_collection() -> chromadb.Collection:
    """Open the ChromaDB collection containing embedded FEHB documents."""
    client = chromadb.PersistentClient(path=str(get_chroma_dir()))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def retrieve(question: str, collection: chromadb.Collection, client: OpenAI) -> dict:
    """Embed the question and search for relevant document chunks.

    Args:
        question: The user's question about healthcare plans.
        collection: ChromaDB collection to search.
        client: OpenAI client for embeddings.

    Returns:
        Dict with 'sources', 'chunks', and 'context' string for the LLM.
    """
    embed_response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=[question],
    )
    query_embedding = embed_response.data[0].embedding

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=N_RESULTS,
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    # Build the context string
    context_parts = []
    for doc, meta in zip(documents, metadatas):
        source = meta["source"].replace(".pdf", "")
        context_parts.append(f"[{source}, page {meta['page']}]\n{doc}")
    context = "\n\n---\n\n".join(context_parts)

    # Deduplicated source citations
    seen = set()
    sources = []
    for meta in metadatas:
        key = (meta["source"], meta["page"])
        if key not in seen:
            seen.add(key)
            sources.append({"plan": meta["source"], "page": meta["page"]})

    # Raw chunks for the transparency panel
    chunks = [
        {"text": doc, "source": meta["source"], "page": meta["page"]}
        for doc, meta in zip(documents, metadatas)
    ]

    return {
        "context": context,
        "sources": sources,
        "chunks": chunks,
    }


def generate_stream(question: str, context: str, client: OpenAI):
    """Stream the LLM response using retrieved context.

    Args:
        question: The user's original question.
        context: Formatted context string from retrieve().
        client: OpenAI client for chat.

    Yields:
        Text chunks as they arrive from the API.
    """
    user_message = (
        f"Context from healthcare plan documents:\n\n"
        f"{context}\n\n"
        f"---\n\n"
        f"Question: {question}"
    )

    stream = client.chat.completions.create(
        model=CHAT_MODEL,
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        stream=True,
    )

    for chunk in stream:
        delta = chunk.choices[0].delta
        if delta.content:
            yield delta.content
