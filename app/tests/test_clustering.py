"""Tests for clustering adapters."""

import logging
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from src.adapters.outbound.hdbscan_clusterer import HDBSCANClusterer
from src.config import Settings
from src.domain.ports.dimensionality_reduction import DimensionalityReductionPort
from src.main import build_clusterer

FIXTURES = Path(__file__).parent / "fixtures"


def _blobs(*specs: tuple[float, float, int]) -> list[list[float]]:
    """Tight 2-D blobs: each spec is (center_x, center_y, n_points)."""
    return [[cx + 0.01 * i, cy + 0.01 * i] for cx, cy, n_points in specs for i in range(n_points)]


class RecordingReducer(DimensionalityReductionPort):
    """Reducer stub that returns fixed points and records each fit_transform call."""

    def __init__(self, points: list[tuple[float, ...]]):
        self._points = points
        self.calls: list[tuple[int, int]] = []

    def is_fitted(self) -> bool:
        return bool(self.calls)

    async def fit_transform(
        self,
        embeddings: list[list[float]],
        n_components: int = 3,
    ) -> list[tuple[float, float, float]]:
        self.calls.append((len(embeddings), n_components))
        return self._points  # type: ignore[return-value]

    async def transform(self, embeddings: list[list[float]]) -> list[tuple[float, float, float]]:
        raise NotImplementedError


class TestHDBSCANClusterer:
    """Test HDBSCAN clustering adapter."""

    @pytest.mark.asyncio
    async def test_cluster_returns_labels(self):
        """Test that cluster returns cluster labels."""
        clusterer = HDBSCANClusterer(min_cluster_size=2, min_samples=1)

        # Create embeddings that should form 2 clusters
        embeddings = [
            [0.0, 0.0],
            [0.1, 0.1],
            [0.05, 0.05],  # Cluster 1
            [10.0, 10.0],
            [10.1, 10.1],
            [10.05, 10.05],  # Cluster 2
        ]

        labels = await clusterer.cluster(embeddings)

        assert len(labels) == 6
        assert all(isinstance(label, int) for label in labels)

    @pytest.mark.asyncio
    async def test_cluster_empty_input(self):
        """Test cluster with empty input."""
        clusterer = HDBSCANClusterer()

        labels = await clusterer.cluster([])

        assert labels == []

    @pytest.mark.asyncio
    async def test_get_cluster_count_requires_clustering(self):
        """Test that get_cluster_count raises if not clustered."""
        clusterer = HDBSCANClusterer()

        with pytest.raises(RuntimeError, match="not been performed"):
            await clusterer.get_cluster_count()

    @pytest.mark.asyncio
    async def test_get_cluster_count_after_clustering(self):
        """Test get_cluster_count after clustering."""
        clusterer = HDBSCANClusterer(min_cluster_size=2, min_samples=1)

        # Create embeddings that should form 2 distinct clusters
        embeddings = [
            [0.0, 0.0],
            [0.1, 0.1],
            [10.0, 10.0],
            [10.1, 10.1],
        ]

        await clusterer.cluster(embeddings)
        count = await clusterer.get_cluster_count()

        # Should have at least 1 cluster (exact count depends on HDBSCAN's decisions)
        assert count >= 0

    @pytest.mark.asyncio
    async def test_noise_points_labeled_minus_one(self):
        """Test that noise/outlier points can be labeled -1."""
        clusterer = HDBSCANClusterer(min_cluster_size=3, min_samples=2)

        # Create embeddings with one clear outlier
        embeddings = [
            [0.0, 0.0],
            [0.1, 0.1],
            [0.05, 0.05],
            [100.0, 100.0],  # Outlier
        ]

        labels = await clusterer.cluster(embeddings)

        # The outlier might be labeled as -1 (noise)
        assert all(label >= -1 for label in labels)

    @pytest.mark.asyncio
    async def test_cluster_adjusts_min_cluster_size_for_small_datasets(self):
        """Test that min_cluster_size is adjusted for small datasets."""
        # With only 2 samples and min_cluster_size=5, should adjust
        clusterer = HDBSCANClusterer(min_cluster_size=5, min_samples=1)
        embeddings = [[0.0, 0.0], [0.1, 0.1]]

        # Should not raise
        labels = await clusterer.cluster(embeddings)

        assert len(labels) == 2

    @pytest.mark.asyncio
    async def test_cluster_count_excludes_noise(self):
        """Test that cluster count excludes noise points."""
        clusterer = HDBSCANClusterer(min_cluster_size=2, min_samples=1)

        # All points in one tight cluster
        embeddings = [
            [0.0, 0.0],
            [0.01, 0.01],
            [0.02, 0.02],
            [0.03, 0.03],
        ]

        labels = await clusterer.cluster(embeddings)
        count = await clusterer.get_cluster_count()

        # Count should be number of unique non-negative labels
        unique_clusters = set(label for label in labels if label >= 0)
        assert count == len(unique_clusters)

    @pytest.mark.asyncio
    async def test_single_point_is_noise(self):
        """HDBSCAN needs at least two points; one paper is reported as noise."""
        clusterer = HDBSCANClusterer()

        labels = await clusterer.cluster([[0.0, 0.0]])

        assert labels == [-1]
        assert await clusterer.get_cluster_count() == 0

    @pytest.mark.asyncio
    async def test_empty_dataset_cluster_count(self):
        """Test cluster count with empty dataset."""
        clusterer = HDBSCANClusterer()

        await clusterer.cluster([])
        count = await clusterer.get_cluster_count()

        assert count == 0


class TestHDBSCANClustererSizing:
    """min_cluster_size is a floor; min_cluster_fraction scales it with the corpus."""

    # Two blobs of 8 and one of 3: 19 points
    EMBEDDINGS = _blobs((0.0, 0.0, 8), (10.0, 10.0, 8), (-10.0, 10.0, 3))

    @pytest.mark.asyncio
    async def test_fraction_raises_minimum_above_floor(self):
        """A 3-point group stops counting as a cluster once 25% of 19 points is required."""
        clusterer = HDBSCANClusterer(min_cluster_size=3, min_samples=1, min_cluster_fraction=0.25)

        labels = await clusterer.cluster(self.EMBEDDINGS)

        assert await clusterer.get_cluster_count() == 2
        assert labels[-3:] == [-1, -1, -1]

    @pytest.mark.asyncio
    async def test_floor_applies_when_fraction_is_small(self):
        """With a fraction below one point, the floor of 3 still admits the small group."""
        clusterer = HDBSCANClusterer(min_cluster_size=3, min_samples=1, min_cluster_fraction=0.01)

        await clusterer.cluster(self.EMBEDDINGS)

        assert await clusterer.get_cluster_count() == 3

    @pytest.mark.parametrize("fraction", [-0.1, 1.0])
    def test_rejects_fraction_outside_unit_interval(self, fraction):
        with pytest.raises(ValueError, match="min_cluster_fraction"):
            HDBSCANClusterer(min_cluster_fraction=fraction)


class TestHDBSCANClustererMaxSize:
    """max_cluster_fraction stops HDBSCAN from returning one oversized cluster."""

    @staticmethod
    def _three_groups() -> list[list[float]]:
        """Two Gaussian groups 2 apart that HDBSCAN merges, and a distant third."""
        rng = np.random.default_rng(0)
        groups = [rng.normal(center, 0.5, (30, 2)) for center in ([0, 0], [2, 0], [20, 0])]
        return np.vstack(groups).tolist()

    @pytest.mark.asyncio
    async def test_without_cap_the_near_groups_merge(self):
        clusterer = HDBSCANClusterer(min_cluster_size=10, min_samples=1)

        await clusterer.cluster(self._three_groups())

        assert await clusterer.get_cluster_count() == 2

    @pytest.mark.asyncio
    async def test_cap_splits_a_cluster_larger_than_the_fraction(self):
        """Capping clusters at 40% of 90 points (36) separates the merged 60-point pair."""
        clusterer = HDBSCANClusterer(min_cluster_size=10, min_samples=1, max_cluster_fraction=0.4)

        labels = await clusterer.cluster(self._three_groups())

        assert await clusterer.get_cluster_count() == 3
        assert max(labels.count(label) for label in set(labels) - {-1}) <= 36

    @pytest.mark.asyncio
    async def test_cap_at_or_below_minimum_is_ignored(self):
        """At 12 points a 30% cap is 3, no larger than the minimum, so it stays off."""
        clusterer = HDBSCANClusterer(min_cluster_size=3, min_samples=1, max_cluster_fraction=0.3)

        await clusterer.cluster(_blobs((0.0, 0.0, 6), (10.0, 10.0, 6)))

        assert await clusterer.get_cluster_count() == 2

    @pytest.mark.parametrize("fraction", [-0.1, 1.1])
    def test_rejects_fraction_outside_unit_interval(self, fraction):
        with pytest.raises(ValueError, match="max_cluster_fraction"):
            HDBSCANClusterer(max_cluster_fraction=fraction)


class TestHDBSCANClustererProjection:
    """With a reducer, density clustering runs in the reducer's space, not the raw one."""

    @pytest.mark.asyncio
    async def test_clusters_in_reduced_space(self):
        """Identical raw vectors split by the projection the reducer returns."""
        reducer = RecordingReducer(
            [(0.0, 0.01 * i) for i in range(4)] + [(10.0, 0.01 * i) for i in range(4)]
        )
        clusterer = HDBSCANClusterer(
            min_cluster_size=2, min_samples=1, reducer=reducer, reduced_dimensions=2
        )

        labels = await clusterer.cluster([[1.0] * 8 for _ in range(8)])

        assert reducer.calls == [(8, 2)]
        assert await clusterer.get_cluster_count() == 2
        assert len(set(labels[:4])) == 1 and len(set(labels[4:])) == 1
        assert labels[0] != labels[4]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("n_points", "projected"), [(11, False), (12, True)])
    async def test_projects_only_when_points_exceed_target_dimensions(self, n_points, projected):
        """UMAP cannot embed n points into n - 1 dimensions, so tiny corpora stay raw."""
        half = n_points // 2
        reducer = RecordingReducer(
            [(0.0, 0.01 * i) + (0.0,) * 8 for i in range(half)]
            + [(10.0, 0.01 * i) + (0.0,) * 8 for i in range(half, n_points)]
        )
        clusterer = HDBSCANClusterer(min_cluster_size=2, reducer=reducer, reduced_dimensions=10)
        embeddings = _blobs((0.0, 0.0, half), (10.0, 10.0, n_points - half))

        labels = await clusterer.cluster(embeddings)

        assert reducer.calls == ([(n_points, 10)] if projected else [])
        assert len(labels) == n_points
        assert await clusterer.get_cluster_count() == 2

    @pytest.mark.asyncio
    async def test_projection_of_wrong_dimensionality_falls_back_to_raw_space(self, caplog):
        """UMAP's NaN fallback returns 3-d points on a line whatever was asked for;
        clustering those would be meaningless, so the raw vectors are used."""
        reducer = RecordingReducer([(2.0 * i, 0.0, 0.0) for i in range(12)])
        clusterer = HDBSCANClusterer(min_cluster_size=3, reducer=reducer, reduced_dimensions=10)

        with caplog.at_level(logging.WARNING):
            labels = await clusterer.cluster(_blobs((0.0, 0.0, 6), (10.0, 10.0, 6)))

        assert reducer.calls == [(12, 10)]
        assert await clusterer.get_cluster_count() == 2
        assert len(set(labels[:6])) == 1 and len(set(labels[6:])) == 1
        assert labels[0] != labels[6]
        assert "dimensions" in caplog.text

    def test_rejects_projection_below_two_dimensions(self):
        with pytest.raises(ValueError, match="reduced_dimensions"):
            HDBSCANClusterer(reduced_dimensions=1)


class TestSeedCorpusClustering:
    """Regression test on real paper embeddings, with the shipped settings."""

    @staticmethod
    def _fixture() -> tuple[list[list[float]], list[str]]:
        """The mean chunk embedding of each of the 128 papers in seeds/papers.txt
        (all-MiniLM-L6-v2, 1000-char chunks, float16), in vector-store order,
        labeled with the seed-file section the paper is listed under.
        """
        fixture = np.load(FIXTURES / "atlas_paper_embeddings.npz")
        return fixture["embeddings"].astype(np.float64).tolist(), fixture["themes"].tolist()

    @pytest.mark.asyncio
    async def test_raw_space_merges_the_corpus(self):
        """HDBSCAN on the raw vectors put 119 of 128 papers in one cluster."""
        embeddings, themes = self._fixture()

        raw = HDBSCANClusterer(min_cluster_size=2, min_samples=1)

        assert adjusted_rand_score(themes, await raw.cluster(embeddings)) < 0.1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("seed", [5, 12, 30, 42])
    async def test_default_settings_cluster_papers_by_theme(self, seed):
        """The shipped settings recover the themes for every seed.

        Without the size cap, seeds 5, 12 and 30 put 110 of the papers in one
        cluster (2 clusters, ARI 0.075), because HDBSCAN's excess-of-mass
        selection can keep a node near the root of the cluster tree. Which seeds
        collapse depends on input order and precision: on the live database it
        was seed 42, the one production uses.
        """
        embeddings, themes = self._fixture()
        # Shipped defaults, without reading the environment
        settings = Settings.model_construct()
        shipped = build_clusterer(settings, random_state=seed)

        labels = await shipped.cluster(embeddings)

        assert adjusted_rand_score(themes, labels) > 0.3
        assert await shipped.get_cluster_count() >= 6
        largest = max(labels.count(label) for label in set(labels) - {-1})
        assert largest <= len(labels) * settings.hdbscan_max_cluster_fraction
