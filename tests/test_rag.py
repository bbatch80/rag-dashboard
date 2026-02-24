"""Tests for the RAG engine using mocked dependencies."""

from unittest.mock import MagicMock

from rag_dashboard.rag import retrieve


class TestRetrieve:
    def test_returns_context_sources_and_chunks(self):
        """Verify retrieve returns all three expected keys."""
        mock_client = MagicMock()

        # Mock embedding response
        embed_item = MagicMock()
        embed_item.embedding = [0.1, 0.2, 0.3]
        mock_client.embeddings.create.return_value.data = [embed_item]

        # Mock ChromaDB collection
        mock_collection = MagicMock()
        mock_collection.query.return_value = {
            "documents": [["Copay is $30 for specialists."]],
            "metadatas": [[{"source": "geha-standard-2025.pdf", "page": 42, "chunk_index": 0}]],
            "distances": [[0.15]],
        }

        result = retrieve("What is the copay?", mock_collection, mock_client)

        assert "context" in result
        assert "sources" in result
        assert "chunks" in result

    def test_sources_contain_plan_and_page(self):
        """Each source should have plan and page fields."""
        mock_client = MagicMock()
        embed_item = MagicMock()
        embed_item.embedding = [0.1]
        mock_client.embeddings.create.return_value.data = [embed_item]

        mock_collection = MagicMock()
        mock_collection.query.return_value = {
            "documents": [["Copay is $30 for specialists."]],
            "metadatas": [[{"source": "geha-standard-2025.pdf", "page": 42, "chunk_index": 0}]],
            "distances": [[0.15]],
        }

        result = retrieve("What is the copay?", mock_collection, mock_client)

        assert len(result["sources"]) == 1
        assert result["sources"][0]["plan"] == "geha-standard-2025.pdf"
        assert result["sources"][0]["page"] == 42

    def test_chunks_contain_text_source_and_page(self):
        """Each chunk should have text, source, and page fields."""
        mock_client = MagicMock()
        embed_item = MagicMock()
        embed_item.embedding = [0.1]
        mock_client.embeddings.create.return_value.data = [embed_item]

        mock_collection = MagicMock()
        mock_collection.query.return_value = {
            "documents": [["Copay is $30 for specialists."]],
            "metadatas": [[{"source": "geha-standard-2025.pdf", "page": 42, "chunk_index": 0}]],
            "distances": [[0.15]],
        }

        result = retrieve("What is the copay?", mock_collection, mock_client)

        assert len(result["chunks"]) == 1
        assert result["chunks"][0]["text"] == "Copay is $30 for specialists."
        assert result["chunks"][0]["source"] == "geha-standard-2025.pdf"
        assert result["chunks"][0]["page"] == 42

    def test_context_includes_source_labels(self):
        """The context string should include plan name and page references."""
        mock_client = MagicMock()
        embed_item = MagicMock()
        embed_item.embedding = [0.1]
        mock_client.embeddings.create.return_value.data = [embed_item]

        mock_collection = MagicMock()
        mock_collection.query.return_value = {
            "documents": [["Copay is $30 for specialists."]],
            "metadatas": [[{"source": "geha-standard-2025.pdf", "page": 42, "chunk_index": 0}]],
            "distances": [[0.15]],
        }

        result = retrieve("What is the copay?", mock_collection, mock_client)

        assert "geha-standard-2025" in result["context"]
        assert "page 42" in result["context"]

    def test_deduplicates_sources(self):
        """Two chunks from the same page should produce one source citation."""
        mock_client = MagicMock()
        embed_item = MagicMock()
        embed_item.embedding = [0.1]
        mock_client.embeddings.create.return_value.data = [embed_item]

        mock_collection = MagicMock()
        mock_collection.query.return_value = {
            "documents": [["chunk 1", "chunk 2"]],
            "metadatas": [[
                {"source": "plan.pdf", "page": 10, "chunk_index": 0},
                {"source": "plan.pdf", "page": 10, "chunk_index": 1},
            ]],
            "distances": [[0.1, 0.2]],
        }

        result = retrieve("question", mock_collection, mock_client)

        assert len(result["sources"]) == 1
        assert len(result["chunks"]) == 2

    def test_multiple_sources_preserved(self):
        """Chunks from different pages should each appear as separate sources."""
        mock_client = MagicMock()
        embed_item = MagicMock()
        embed_item.embedding = [0.1]
        mock_client.embeddings.create.return_value.data = [embed_item]

        mock_collection = MagicMock()
        mock_collection.query.return_value = {
            "documents": [["chunk 1", "chunk 2"]],
            "metadatas": [[
                {"source": "plan-a.pdf", "page": 5, "chunk_index": 0},
                {"source": "plan-b.pdf", "page": 12, "chunk_index": 0},
            ]],
            "distances": [[0.1, 0.2]],
        }

        result = retrieve("question", mock_collection, mock_client)

        assert len(result["sources"]) == 2
        assert len(result["chunks"]) == 2
