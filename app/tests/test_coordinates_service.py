"""Tests for CoordinatesService."""

import pytest

from src.application.cluster_labels import FALLBACK_LABEL
from src.application.coordinates_service import CoordinatesService
from src.domain.entities.coordinates import Cluster, PaperCoordinates
from src.domain.entities.paper import StoredPaper
from tests.conftest import (
    MockClusteringPort,
    MockCoordinatesStoragePort,
    MockDimensionalityReductionPort,
    MockVectorStorePort,
)


class TestCoordinatesService:
    """Test CoordinatesService functionality."""

    @pytest.fixture
    def mock_vector_store_with_papers(self, sample_chunks):
        """Create a mock vector store with paper data."""
        store = MockVectorStorePort(chunks=sample_chunks)

        # Override list_papers to return proper metadata
        async def mock_list_papers():
            return [
                StoredPaper(
                    paper_id="paper-001",
                    arxiv_id="1706.03762",
                    title="Attention Is All You Need",
                    chunk_count=3,
                ),
            ]

        store.list_papers = mock_list_papers
        return store

    @pytest.fixture
    def service(self, mock_vector_store_with_papers):
        """Create a CoordinatesService with mock adapters."""
        return CoordinatesService(
            vector_store=mock_vector_store_with_papers,
            dim_reducer=MockDimensionalityReductionPort(),
            clusterer=MockClusteringPort(),
        )

    @pytest.mark.asyncio
    async def test_is_computed_false_initially(self, service):
        """Test that is_computed is False before recompute."""
        assert service.is_computed is False
        assert service.computed_at is None

    @pytest.mark.asyncio
    async def test_get_paper_coordinates_empty_initially(self, service):
        """Test that coordinates are empty before recompute."""
        coords = await service.get_paper_coordinates()
        assert coords == []

    @pytest.mark.asyncio
    async def test_get_clusters_empty_initially(self, service):
        """Test that clusters are empty before recompute."""
        clusters = await service.get_clusters()
        assert clusters == []

    @pytest.mark.asyncio
    async def test_recompute_all_processes_papers(self, service):
        """Test that recompute_all processes papers correctly."""
        result = await service.recompute_all()

        assert result["papers_processed"] == 1
        assert "clusters_found" in result
        assert "time_ms" in result
        assert service.is_computed is True
        assert service.computed_at is not None

    @pytest.mark.asyncio
    async def test_recompute_all_creates_coordinates(self, service):
        """Test that recompute creates paper coordinates."""
        await service.recompute_all()

        coords = await service.get_paper_coordinates()
        assert len(coords) == 1

        coord = coords[0]
        assert coord.paper_id == "paper-001"
        assert coord.arxiv_id == "1706.03762"
        assert coord.title == "Attention Is All You Need"
        assert len(coord.coords) == 3
        assert coord.chunk_count == 3

    @pytest.mark.asyncio
    async def test_recompute_all_creates_clusters(self, service):
        """Test that recompute creates clusters."""
        await service.recompute_all()

        clusters = await service.get_clusters()
        # With one paper and mock clustering, we get clusters based on mock behavior
        assert isinstance(clusters, list)

    @pytest.mark.asyncio
    async def test_get_query_coordinates_requires_fitting(self, service):
        """Test that query coordinates require prior fitting."""
        # Before recompute, reducer is not fitted
        coords = await service.get_query_coordinates([0.5] * 384)
        assert coords is None

    @pytest.mark.asyncio
    async def test_get_query_coordinates_after_recompute(self, service):
        """Test query coordinates after recompute."""
        await service.recompute_all()

        coords = await service.get_query_coordinates([0.5] * 384)
        assert coords is not None
        assert len(coords) == 3

    @pytest.mark.asyncio
    async def test_clear_cache(self, service):
        """Test that clear_cache resets the service state."""
        await service.recompute_all()
        assert service.is_computed is True

        await service.clear_cache()

        assert service.is_computed is False
        assert service.computed_at is None
        coords = await service.get_paper_coordinates()
        assert coords == []

    @pytest.mark.asyncio
    async def test_recompute_with_empty_store(self):
        """Test recompute with empty vector store."""
        empty_store = MockVectorStorePort(chunks=[])
        service = CoordinatesService(
            vector_store=empty_store,
            dim_reducer=MockDimensionalityReductionPort(),
            clusterer=MockClusteringPort(),
        )

        result = await service.recompute_all()

        assert result["papers_processed"] == 0
        assert result["clusters_found"] == 0
        # is_computed is False when no papers (nothing to compute)
        assert service.is_computed is False
        # But computed_at is set to indicate computation was attempted
        assert service.computed_at is not None

    @pytest.mark.asyncio
    async def test_coordinates_are_copied_not_referenced(self, service):
        """Test that get_paper_coordinates returns a copy."""
        await service.recompute_all()

        coords1 = await service.get_paper_coordinates()
        coords2 = await service.get_paper_coordinates()

        # Should be equal but different objects
        assert coords1 == coords2
        assert coords1 is not coords2


class TestClusterLabelGeneration:
    """Cluster labels come from the papers' titles and abstracts."""

    @pytest.fixture
    def service(self, sample_chunks):
        """Create a CoordinatesService for testing."""
        store = MockVectorStorePort(chunks=sample_chunks)
        return CoordinatesService(
            vector_store=store,
            dim_reducer=MockDimensionalityReductionPort(),
            clusterer=MockClusteringPort(),
        )

    def test_clusters_are_named_from_titles_and_abstracts(self, service):
        metadata = {
            "a": StoredPaper(
                paper_id="a",
                title="Dense Passage Retrieval",
                abstract="Retrieval of passages for question answering.",
            ),
            "b": StoredPaper(
                paper_id="b",
                title="Retrieval-Augmented Generation",
                abstract="Generation conditioned on retrieved passages.",
            ),
            "c": StoredPaper(
                paper_id="c",
                title="Post-Training Quantization",
                abstract="Quantization of weights to 4 bits.",
            ),
            "d": StoredPaper(
                paper_id="d",
                title="QLoRA",
                abstract="Finetuning quantized weights with low-rank adapters.",
            ),
            "noise": StoredPaper(paper_id="noise", title="Something Else Entirely"),
        }

        clusters = service._build_clusters(
            [0, 0, 1, 1, -1], ["a", "b", "c", "d", "noise"], metadata
        )

        assert [c.id for c in clusters] == [0, 1]
        assert [c.paper_ids for c in clusters] == [["a", "b"], ["c", "d"]]
        assert "passage" in clusters[0].label.lower()
        assert "quantiz" in clusters[1].label.lower()

    def test_papers_without_metadata_still_get_a_cluster(self, service):
        clusters = service._build_clusters([0, 0], ["x", "y"], {})

        assert len(clusters) == 1
        assert clusters[0].paper_ids == ["x", "y"]
        # No words to name it by, so not the placeholder title "Unknown"
        assert clusters[0].label == FALLBACK_LABEL


class TestMultiplePapers:
    """Test with multiple papers."""

    @pytest.fixture
    def multi_paper_service(self, sample_chunks):
        """Create service with multiple papers."""
        from src.domain.entities.chunk import Chunk

        # Create chunks for multiple papers
        chunks = [
            Chunk(
                id=f"chunk-{i}",
                paper_id=f"paper-{i // 2}",
                content=f"Content for paper {i // 2}",
                chunk_index=i % 2,
            )
            for i in range(6)
        ]

        store = MockVectorStorePort(chunks=chunks)

        # Override list_papers
        async def mock_list_papers():
            return [
                StoredPaper(
                    paper_id="paper-0",
                    arxiv_id="2401.00001",
                    title="Machine Learning Basics",
                    chunk_count=2,
                ),
                StoredPaper(
                    paper_id="paper-1",
                    arxiv_id="2401.00002",
                    title="Deep Learning Advances",
                    chunk_count=2,
                ),
                StoredPaper(
                    paper_id="paper-2",
                    arxiv_id="2401.00003",
                    title="Neural Network Training",
                    chunk_count=2,
                ),
            ]

        store.list_papers = mock_list_papers

        # Override get_paper_embeddings
        async def mock_get_paper_embeddings():
            return [
                ("paper-0", [0.1] * 384),
                ("paper-1", [0.2] * 384),
                ("paper-2", [0.3] * 384),
            ]

        store.get_paper_embeddings = mock_get_paper_embeddings

        return CoordinatesService(
            vector_store=store,
            dim_reducer=MockDimensionalityReductionPort(),
            clusterer=MockClusteringPort(cluster_labels=[0, 0, 1]),  # 2 clusters
        )

    @pytest.mark.asyncio
    async def test_multiple_papers_processed(self, multi_paper_service):
        """Test processing multiple papers."""
        result = await multi_paper_service.recompute_all()

        assert result["papers_processed"] == 3

        coords = await multi_paper_service.get_paper_coordinates()
        assert len(coords) == 3

    @pytest.mark.asyncio
    async def test_clusters_group_papers(self, multi_paper_service):
        """Test that clusters group papers correctly."""
        await multi_paper_service.recompute_all()

        clusters = await multi_paper_service.get_clusters()

        # Should have 2 clusters based on mock labels [0, 0, 1]
        assert len(clusters) == 2

        # Find cluster 0 (should have paper-0 and paper-1)
        cluster_0 = next((c for c in clusters if c.id == 0), None)
        assert cluster_0 is not None
        assert len(cluster_0.paper_ids) == 2
        assert "paper-0" in cluster_0.paper_ids
        assert "paper-1" in cluster_0.paper_ids

        # Find cluster 1 (should have paper-2)
        cluster_1 = next((c for c in clusters if c.id == 1), None)
        assert cluster_1 is not None
        assert len(cluster_1.paper_ids) == 1
        assert "paper-2" in cluster_1.paper_ids


class TestCoordinatesServiceWithStorage:
    """Test CoordinatesService with storage integration."""

    @pytest.fixture
    def mock_vector_store_with_papers(self, sample_chunks):
        """Create a mock vector store with paper data."""
        store = MockVectorStorePort(chunks=sample_chunks)

        async def mock_list_papers():
            return [
                StoredPaper(
                    paper_id="paper-001",
                    arxiv_id="1706.03762",
                    title="Attention Is All You Need",
                    chunk_count=3,
                ),
            ]

        store.list_papers = mock_list_papers
        return store

    @pytest.fixture
    def mock_storage(self):
        """Create a mock coordinates storage."""
        return MockCoordinatesStoragePort()

    @pytest.fixture
    def service_with_storage(self, mock_vector_store_with_papers, mock_storage):
        """Create a CoordinatesService with mock adapters and storage."""
        return CoordinatesService(
            vector_store=mock_vector_store_with_papers,
            dim_reducer=MockDimensionalityReductionPort(),
            clusterer=MockClusteringPort(),
            storage=mock_storage,
        )

    @pytest.mark.asyncio
    async def test_initialize_loads_from_storage(self, mock_vector_store_with_papers):
        """Test that initialize loads coordinates from storage."""
        from datetime import UTC, datetime

        # Pre-populate storage with coordinates
        computed_at = datetime(2025, 1, 15, 12, 0, 0, tzinfo=UTC)
        initial_coords = [
            PaperCoordinates(
                paper_id="paper-001",
                arxiv_id="1706.03762",
                title="Attention Is All You Need",
                coords=(1.0, 2.0, 3.0),
                cluster_id=0,
                chunk_count=3,
            ),
        ]
        initial_clusters = [
            Cluster(id=0, label="Transformers", paper_ids=["paper-001"]),
        ]
        storage = MockCoordinatesStoragePort(
            initial_coordinates=initial_coords,
            initial_clusters=initial_clusters,
            initial_computed_at=computed_at,
        )

        service = CoordinatesService(
            vector_store=mock_vector_store_with_papers,
            dim_reducer=MockDimensionalityReductionPort(),
            clusterer=MockClusteringPort(),
            storage=storage,
        )

        await service.initialize()

        assert service.is_computed is True
        assert service.computed_at == computed_at
        coords = await service.get_paper_coordinates()
        assert len(coords) == 1
        assert coords[0].paper_id == "paper-001"
        clusters = await service.get_clusters()
        assert len(clusters) == 1
        assert storage.load_calls == 1

    @pytest.mark.asyncio
    async def test_initialize_handles_empty_storage(self, service_with_storage, mock_storage):
        """Test that initialize handles empty storage gracefully."""
        await service_with_storage.initialize()

        assert service_with_storage.is_computed is False
        coords = await service_with_storage.get_paper_coordinates()
        assert coords == []
        assert mock_storage.load_calls == 1

    @pytest.mark.asyncio
    async def test_recompute_saves_to_storage(self, service_with_storage, mock_storage):
        """Test that recompute_all saves to storage."""
        await service_with_storage.recompute_all()

        assert len(mock_storage.save_calls) == 1
        saved_coords, saved_clusters, saved_computed_at = mock_storage.save_calls[0]
        assert len(saved_coords) == 1
        assert saved_coords[0].paper_id == "paper-001"
        assert saved_computed_at is not None

    @pytest.mark.asyncio
    async def test_clear_cache_clears_storage(self, service_with_storage, mock_storage):
        """Test that clear_cache clears storage."""
        await service_with_storage.recompute_all()
        await service_with_storage.clear_cache()

        assert mock_storage.clear_calls == 1

    @pytest.mark.asyncio
    async def test_service_works_without_storage(self, mock_vector_store_with_papers):
        """Test that service works without storage (backward compatibility)."""
        service = CoordinatesService(
            vector_store=mock_vector_store_with_papers,
            dim_reducer=MockDimensionalityReductionPort(),
            clusterer=MockClusteringPort(),
            # No storage parameter
        )

        # Initialize should be a no-op
        await service.initialize()

        # Recompute should work normally
        result = await service.recompute_all()
        assert result["papers_processed"] == 1

        # Clear cache should work normally
        await service.clear_cache()
        assert service.is_computed is False


class TestEnsureComputed:
    """ensure_computed() lets startup self-heal an empty coordinates cache.

    Production stores the cache in ephemeral SQLite, so every deploy wipes
    it; without this the Research Atlas stays empty until an admin manually
    triggers a recompute.
    """

    def make_service(self, chunks) -> CoordinatesService:
        store = MockVectorStorePort(chunks=chunks)
        return CoordinatesService(
            vector_store=store,
            dim_reducer=MockDimensionalityReductionPort(),
            clusterer=MockClusteringPort(),
        )

    @pytest.mark.asyncio
    async def test_recomputes_when_cache_is_empty(self, sample_chunks):
        service = self.make_service(sample_chunks)
        assert service.is_computed is False

        await service.ensure_computed()

        assert service.is_computed is True
        coords = await service.get_paper_coordinates()
        assert len(coords) > 0

    @pytest.mark.asyncio
    async def test_skips_recompute_when_already_computed(self, sample_chunks):
        service = self.make_service(sample_chunks)
        await service.recompute_all()
        first_computed_at = service.computed_at

        await service.ensure_computed()

        assert service.computed_at is first_computed_at

    @pytest.mark.asyncio
    async def test_empty_corpus_leaves_cache_empty(self):
        service = self.make_service(chunks=[])

        await service.ensure_computed()

        assert service.is_computed is False
        assert await service.get_paper_coordinates() == []
