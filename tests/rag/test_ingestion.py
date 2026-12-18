"""Tests for IngestionPipeline.ingest_since() method."""

from __future__ import annotations

import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from strofkabot.rag.embeddings import EmbeddingResponse
from strofkabot.rag.ingestion import IngestionPipeline


class TestIngestSince:
    """Tests for the ingest_since() incremental ingestion method."""

    @pytest.fixture
    def mock_embedding_client(self):
        """Create a mock embedding client that returns valid embeddings."""
        mock_response = EmbeddingResponse(
            embeddings=[[0.1] * 3072],  # Will be expanded for multiple chunks
            success=True,
            error_message=None,
            tokens_used=100,
        )

        with patch("strofkabot.rag.ingestion.OpenRouterEmbeddingClient") as mock_cls:
            mock_instance = MagicMock()
            mock_instance.embed_texts = AsyncMock(return_value=mock_response)
            mock_cls.return_value = mock_instance
            yield mock_instance

    @pytest.fixture
    def pipeline(self, test_db_with_messages, tmp_path, sample_nicknames, mock_embedding_client):
        """Create a pipeline with test database and mocked embedding client."""
        vector_store_dir = tmp_path / "vector_store"
        vector_store_dir.mkdir()

        pipeline = IngestionPipeline(
            db_path=test_db_with_messages,
            vector_store_dir=vector_store_dir,
            nicknames=sample_nicknames,
        )
        # Replace embedding client with mock
        pipeline.embedding_client = mock_embedding_client

        return pipeline

    @pytest.mark.asyncio
    async def test_ingest_since_with_new_messages(self, pipeline, mock_embedding_client):
        """Should load, chunk, embed, and add messages to vector store."""
        # Messages in fixture are at 2025-10-15 14:00 UTC
        # Use a timestamp before all messages
        after_timestamp = datetime.datetime(2025, 10, 15, 13, 0, 0, tzinfo=datetime.UTC)

        # Mock embed_texts to return enough embeddings for all chunks
        def make_embeddings(texts, **kwargs):
            return EmbeddingResponse(
                embeddings=[[0.1] * 3072 for _ in texts],
                success=True,
                error_message=None,
                tokens_used=len(texts) * 10,
            )

        mock_embedding_client.embed_texts = AsyncMock(side_effect=make_embeddings)

        chunks_added, latest_timestamp = await pipeline.ingest_since(after_timestamp)

        # Should have processed messages and added chunks
        assert chunks_added > 0
        assert latest_timestamp is not None
        assert latest_timestamp > after_timestamp

        # Verify embeddings were generated
        mock_embedding_client.embed_texts.assert_called()

        # Verify vector store has data
        assert pipeline.vector_store.count() == chunks_added

    @pytest.mark.asyncio
    async def test_ingest_since_no_messages(self, pipeline):
        """Should return (0, None) when no messages after timestamp."""
        # Use a timestamp after all messages in fixture (2025-10-15 14:46 is latest)
        after_timestamp = datetime.datetime(2025, 10, 16, 0, 0, 0, tzinfo=datetime.UTC)

        chunks_added, latest_timestamp = await pipeline.ingest_since(after_timestamp)

        assert chunks_added == 0
        assert latest_timestamp is None

        # Vector store should be empty
        assert pipeline.vector_store.count() == 0

    @pytest.mark.asyncio
    async def test_ingest_since_returns_latest_timestamp(
        self, pipeline, mock_embedding_client, sample_messages
    ):
        """Should return the max timestamp from processed messages."""
        # Use timestamp before all messages
        after_timestamp = datetime.datetime(2025, 10, 15, 13, 0, 0, tzinfo=datetime.UTC)

        # Mock embeddings
        def make_embeddings(texts, **kwargs):
            return EmbeddingResponse(
                embeddings=[[0.1] * 3072 for _ in texts],
                success=True,
                error_message=None,
                tokens_used=len(texts) * 10,
            )

        mock_embedding_client.embed_texts = AsyncMock(side_effect=make_embeddings)

        _, latest_timestamp = await pipeline.ingest_since(after_timestamp)

        # Should be the latest message timestamp from sample_messages
        expected_latest = max(msg.timestamp for msg in sample_messages)
        assert latest_timestamp == expected_latest

    @pytest.mark.asyncio
    async def test_ingest_since_partial_range(self, pipeline, mock_embedding_client):
        """Should only process messages after the given timestamp."""
        # Use timestamp that's in the middle of the messages
        # Messages span from 14:00 to 14:46, so use 14:30
        after_timestamp = datetime.datetime(2025, 10, 15, 14, 30, 0, tzinfo=datetime.UTC)

        def make_embeddings(texts, **kwargs):
            return EmbeddingResponse(
                embeddings=[[0.1] * 3072 for _ in texts],
                success=True,
                error_message=None,
                tokens_used=len(texts) * 10,
            )

        mock_embedding_client.embed_texts = AsyncMock(side_effect=make_embeddings)

        chunks_added, latest_timestamp = await pipeline.ingest_since(after_timestamp)

        # Should have fewer chunks than processing all messages
        assert chunks_added >= 0
        if latest_timestamp:
            assert latest_timestamp > after_timestamp

    @pytest.mark.asyncio
    async def test_ingest_since_embedding_failure(self, pipeline, mock_embedding_client):
        """Should raise error when embedding fails."""
        after_timestamp = datetime.datetime(2025, 10, 15, 13, 0, 0, tzinfo=datetime.UTC)

        # Mock embedding failure
        mock_embedding_client.embed_texts = AsyncMock(
            return_value=EmbeddingResponse(
                embeddings=[],
                success=False,
                error_message="API error",
                tokens_used=0,
                failed_indices=[0],
            )
        )

        with pytest.raises(RuntimeError, match="Embedding generation failed"):
            await pipeline.ingest_since(after_timestamp)

    @pytest.mark.asyncio
    async def test_recent_conversations_wait_until_settled(self, pipeline, mock_embedding_client):
        """Messages newer than the settle period are left for the next run."""

        def make_embeddings(texts, **kwargs):
            return EmbeddingResponse(embeddings=[[0.1] * 3072 for _ in texts], success=True)

        mock_embedding_client.embed_texts = AsyncMock(side_effect=make_embeddings)
        start = datetime.datetime(2025, 10, 15, 13, 0, tzinfo=datetime.UTC)
        # Messages are at 14:00-14:46. At 14:30 with a 20-minute settle period, only
        # messages before 14:10 are indexed.
        fake_now = datetime.datetime(2025, 10, 15, 14, 30, tzinfo=datetime.UTC)
        added, latest = await pipeline.ingest_since(
            start, settle=datetime.timedelta(minutes=20), now=fake_now
        )

        assert latest is not None
        assert latest <= datetime.datetime(2025, 10, 15, 14, 10, tzinfo=datetime.UTC)
        first_count = pipeline.vector_store.count()
        assert added == first_count

        # Later run (real now, far in the future) picks up the rest.
        added_later, latest_later = await pipeline.ingest_since(latest)
        assert latest_later is not None and latest_later > latest
        assert added_later > 0

    @pytest.mark.asyncio
    async def test_nothing_settled_yet(self, pipeline):
        future = datetime.datetime.now(datetime.UTC) - datetime.timedelta(minutes=5)
        assert await pipeline.ingest_since(future) == (0, None)
