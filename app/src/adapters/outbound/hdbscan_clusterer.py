"""HDBSCAN clustering adapter."""

import asyncio
import logging

import hdbscan
import numpy as np

from src.domain.ports.clustering import ClusteringPort
from src.domain.ports.dimensionality_reduction import DimensionalityReductionPort

logger = logging.getLogger(__name__)


class HDBSCANClusterer(ClusteringPort):
    """Clustering adapter using HDBSCAN, optionally on a lower-dimensional projection."""

    def __init__(
        self,
        min_cluster_size: int = 2,
        min_samples: int = 1,
        metric: str = "euclidean",
        cluster_selection_method: str = "eom",
        min_cluster_fraction: float = 0.0,
        max_cluster_fraction: float = 0.0,
        reducer: DimensionalityReductionPort | None = None,
        reduced_dimensions: int = 10,
    ):
        """Initialize the HDBSCAN clusterer.

        Args:
            min_cluster_size: Floor for the minimum number of samples in a cluster.
            min_samples: Number of samples in a neighborhood for core points.
            metric: Distance metric to use.
            cluster_selection_method: Method for cluster selection ('eom' or 'leaf').
            min_cluster_fraction: Minimum cluster size as a share of the input,
                so the threshold grows with the corpus; min_cluster_size is the floor.
            max_cluster_fraction: Largest cluster HDBSCAN may select, as a share of
                the input. Excess-of-mass selection can keep a node near the root of
                the cluster tree, which puts most of the corpus in one cluster.
                0 disables the cap, as does a cap no larger than the minimum size.
            reducer: Projects embeddings before clustering. Density clustering in
                the raw embedding space tends to find one cluster, because
                embeddings of related documents all sit near a shared centroid.
            reduced_dimensions: Target dimensionality for the reducer.
        """
        if not 0.0 <= min_cluster_fraction < 1.0:
            raise ValueError(f"min_cluster_fraction must be in [0, 1), got {min_cluster_fraction}")
        if not 0.0 <= max_cluster_fraction <= 1.0:
            raise ValueError(f"max_cluster_fraction must be in [0, 1], got {max_cluster_fraction}")
        if reduced_dimensions < 2:
            raise ValueError(f"reduced_dimensions must be at least 2, got {reduced_dimensions}")
        self._min_cluster_size = min_cluster_size
        self._min_samples = min_samples
        self._metric = metric
        self._cluster_selection_method = cluster_selection_method
        self._min_cluster_fraction = min_cluster_fraction
        self._max_cluster_fraction = max_cluster_fraction
        self._reducer = reducer
        self._reduced_dimensions = reduced_dimensions
        self._labels: np.ndarray | None = None
        self._cluster_count: int = 0

    async def cluster(
        self,
        embeddings: list[list[float]],
    ) -> list[int]:
        """Assign cluster labels to embeddings.

        Args:
            embeddings: List of embedding vectors to cluster.

        Returns:
            List of cluster labels, one per embedding.
            -1 indicates noise/outlier (not assigned to any cluster).
        """
        if len(embeddings) < 2:
            # HDBSCAN needs two points; a lone paper is noise, not a cluster
            self._labels = np.full(len(embeddings), -1)
            self._cluster_count = 0
            return self._labels.tolist()

        points = await self._clustering_space(embeddings)
        min_cluster_size = self._effective_min_cluster_size(len(points))

        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            max_cluster_size=self._max_cluster_size(len(points), min_cluster_size),
            min_samples=self._min_samples,
            metric=self._metric,
            cluster_selection_method=self._cluster_selection_method,
        )

        labels = await asyncio.to_thread(clusterer.fit_predict, np.array(points))
        self._labels = labels

        # Count unique clusters (excluding -1 which is noise)
        unique_labels = set(labels.tolist())
        unique_labels.discard(-1)
        self._cluster_count = len(unique_labels)

        return labels.tolist()

    async def _clustering_space(self, embeddings: list[list[float]]) -> list[list[float]]:
        """Project embeddings with the reducer, or return them unchanged.

        UMAP's spectral initialisation cannot embed n points into n - 1 or more
        dimensions, so inputs that small are clustered in the original space.
        """
        if self._reducer is None or len(embeddings) <= self._reduced_dimensions + 1:
            return embeddings
        projected = await self._reducer.fit_transform(
            embeddings, n_components=self._reduced_dimensions
        )
        if any(len(point) != self._reduced_dimensions for point in projected):
            # UMAPReducer's NaN fallback returns 3-d points on a line, whatever
            # was requested; density clustering on that would be meaningless
            logger.warning(
                "Reducer did not return %d dimensions; clustering the raw embeddings",
                self._reduced_dimensions,
            )
            return embeddings
        return [list(point) for point in projected]

    def _effective_min_cluster_size(self, n_points: int) -> int:
        """Scale the minimum with the input, never below the floor or HDBSCAN's 2."""
        scaled = int(n_points * self._min_cluster_fraction)
        return max(min(max(self._min_cluster_size, scaled), n_points), 2)

    def _max_cluster_size(self, n_points: int, min_cluster_size: int) -> int:
        """The cap in points, or 0 (HDBSCAN's "no limit") when it would not exceed the minimum."""
        cap = int(n_points * self._max_cluster_fraction)
        return cap if cap > min_cluster_size else 0

    async def get_cluster_count(self) -> int:
        """Get the number of clusters found (excluding noise).

        Returns:
            Number of distinct clusters.

        Raises:
            RuntimeError: If called before cluster().
        """
        if self._labels is None:
            raise RuntimeError("Clustering has not been performed. Call cluster() first.")

        return self._cluster_count
