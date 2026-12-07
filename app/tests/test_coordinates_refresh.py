"""The Research Atlas refreshes itself when the papers behind it change.

Only a recompute in this process updates the coordinates cache, and nothing
told the process to run one: the batch-ingest CLI writes to Postgres directly,
and a deploy loads whatever the previous code stored. On 2026-12-07 a deploy
kept serving clusters from the replaced clustering code, then a CLI ingest of
100 papers stayed invisible until an admin clicked Recompute.
"""

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime

import pytest
from httpx import ASGITransport, AsyncClient

from src.application.coordinates_service import CoordinatesService
from src.domain.entities.chunk import Chunk
from src.domain.entities.coordinates import Cluster, PaperCoordinates
from src.main import create_app
from tests.conftest import (
    MockClusteringPort,
    MockCoordinatesStoragePort,
    MockDimensionalityReductionPort,
    MockEmbeddingPort,
    MockEvaluationPort,
    MockFaithfulnessPort,
    MockLLMPort,
    MockQueryStoragePort,
    MockRerankerPort,
    MockVectorStorePort,
)

INTERVAL = 30.0


class FakeClock:
    """A wall clock the test moves by hand, backwards included."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class CountingStore(MockVectorStorePort):
    """Tells the cheap staleness query apart from the full embedding fetch."""

    def __init__(self, chunks: list[Chunk]):
        super().__init__(chunks=chunks)
        self.id_queries = 0
        self.embedding_fetches = 0
        self.id_query_error: Exception | None = None

    async def get_embedded_paper_ids(self) -> set[str]:
        self.id_queries += 1
        if self.id_query_error is not None:
            raise self.id_query_error
        return await super().get_embedded_paper_ids()

    async def get_paper_embeddings(self) -> list[tuple[str, list[float]]]:
        self.embedding_fetches += 1
        return await super().get_paper_embeddings()


class GatedReducer(MockDimensionalityReductionPort):
    """Holds every projection until the test releases it, and can fail on demand."""

    def __init__(self, *, released: bool = True):
        super().__init__()
        self.release = asyncio.Event()
        if released:
            self.release.set()
        self.error: Exception | None = None
        self.active = 0
        self.max_active = 0

    async def fit_transform(
        self,
        embeddings: list[list[float]],
        n_components: int = 3,
    ) -> list[tuple[float, float, float]]:
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await self.release.wait()
            if self.error is not None:
                raise self.error
            return await super().fit_transform(embeddings, n_components)
        finally:
            self.active -= 1

    @property
    def runs(self) -> int:
        return len(self._fit_transform_calls)


def paper_chunk(paper_id: str) -> Chunk:
    return Chunk(
        id=f"chunk-{paper_id}",
        paper_id=paper_id,
        content=f"Content of {paper_id}",
        chunk_index=0,
        metadata={"paper_title": f"Title of {paper_id}"},
    )


async def until(condition: Callable[[], bool], timeout: float = 2.0) -> None:
    """Yield to the event loop until a background task reaches the expected state."""
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def store() -> CountingStore:
    return CountingStore([paper_chunk("paper-a"), paper_chunk("paper-b")])


@pytest.fixture
def reducer() -> GatedReducer:
    return GatedReducer()


@pytest.fixture
def service(store: CountingStore, reducer: GatedReducer, clock: FakeClock) -> CoordinatesService:
    return CoordinatesService(
        vector_store=store,
        dim_reducer=reducer,
        clusterer=MockClusteringPort(),
        staleness_check_interval=INTERVAL,
        clock=clock,
    )


async def atlas_ids(service: CoordinatesService) -> set[str]:
    return {c.paper_id for c in await service.get_paper_coordinates()}


async def cluster_labels(service: CoordinatesService) -> set[str]:
    return {c.label for c in await service.get_clusters()}


STORED_AT = datetime(2026, 12, 7, 10, 30, tzinfo=UTC)


def stored_atlas() -> MockCoordinatesStoragePort:
    """An Atlas a previous process stored, for the papers in the store fixture."""
    return MockCoordinatesStoragePort(
        initial_coordinates=[
            PaperCoordinates(
                paper_id=pid, arxiv_id="", title=pid, coords=(0.0, 0.0, 0.0), cluster_id=0
            )
            for pid in ("paper-a", "paper-b")
        ],
        initial_clusters=[Cluster(id=0, label="Old Pipeline", paper_ids=["paper-a"])],
        initial_computed_at=STORED_AT,
    )


class TestFirstRefreshInAProcess:
    async def test_recomputes_even_when_the_stored_cache_matches_the_database(
        self, store: CountingStore, reducer: GatedReducer, clock: FakeClock
    ):
        """The cache cannot tell which code produced it.

        The 2026-12-07 deploy shipped new clustering and went on serving the
        5 clusters the old code had stored, for the very same 28 papers.
        """
        storage = stored_atlas()
        service = CoordinatesService(
            vector_store=store,
            dim_reducer=reducer,
            clusterer=MockClusteringPort(),
            storage=storage,
            staleness_check_interval=INTERVAL,
            clock=clock,
        )
        await service.initialize()

        assert await service.refresh_if_stale() is True

        assert store.embedding_fetches == 1
        assert "Old Pipeline" not in {c.label for c in await service.get_clusters()}
        assert len(storage.save_calls) == 1

    async def test_fills_an_empty_atlas_without_an_admin(self, service: CoordinatesService):
        assert await service.refresh_if_stale() is True

        assert await atlas_ids(service) == {"paper-a", "paper-b"}
        assert service.computed_at is not None


class TestPaperSetChanges:
    async def test_a_paper_ingested_by_another_process_triggers_a_recompute(
        self, service: CoordinatesService, store: CountingStore, clock: FakeClock
    ):
        """The batch-ingest CLI writes to Postgres without telling the app."""
        await service.refresh_if_stale()
        store.chunks.append(paper_chunk("paper-c"))
        clock.advance(INTERVAL)

        assert await service.refresh_if_stale() is True

        assert await atlas_ids(service) == {"paper-a", "paper-b", "paper-c"}

    async def test_a_deleted_paper_triggers_a_recompute(
        self, service: CoordinatesService, store: CountingStore, clock: FakeClock
    ):
        await service.refresh_if_stale()
        store.chunks = [c for c in store.chunks if c.paper_id != "paper-b"]
        clock.advance(INTERVAL)

        assert await service.refresh_if_stale() is True

        assert await atlas_ids(service) == {"paper-a"}

    async def test_an_unchanged_corpus_is_only_checked(
        self, service: CoordinatesService, store: CountingStore, clock: FakeClock
    ):
        """UMAP took 16 s on the production machine; a check is one indexed query."""
        await service.refresh_if_stale()
        computed_at = service.computed_at
        clock.advance(INTERVAL)

        assert await service.refresh_if_stale() is False

        assert store.id_queries == 1
        assert store.embedding_fetches == 1
        assert service.computed_at == computed_at

    async def test_an_empty_corpus_is_not_recomputed_on_every_check(
        self, reducer: GatedReducer, clock: FakeClock
    ):
        store = CountingStore([])
        service = CoordinatesService(
            vector_store=store,
            dim_reducer=reducer,
            clusterer=MockClusteringPort(),
            staleness_check_interval=INTERVAL,
            clock=clock,
        )
        await service.refresh_if_stale()
        clock.advance(INTERVAL)

        assert await service.refresh_if_stale() is False

        assert store.embedding_fetches == 1


class TestThrottling:
    async def test_checks_the_database_at_most_once_per_interval(
        self, service: CoordinatesService, store: CountingStore, clock: FakeClock
    ):
        """Atlas reads are unauthenticated; their database cost must not scale with traffic."""
        await service.refresh_if_stale()
        store.chunks.append(paper_chunk("paper-c"))

        assert await service.refresh_if_stale() is False
        clock.advance(INTERVAL - 1)
        assert await service.refresh_if_stale() is False
        assert store.id_queries == 0
        assert "paper-c" not in await atlas_ids(service)

        clock.advance(1)
        assert await service.refresh_if_stale() is True
        assert store.id_queries == 1

    async def test_an_admin_recompute_restarts_the_interval(
        self, service: CoordinatesService, store: CountingStore, clock: FakeClock
    ):
        await service.refresh_if_stale()
        clock.advance(INTERVAL)
        await service.recompute_all()

        assert await service.refresh_if_stale() is False
        assert store.id_queries == 0

    async def test_the_interval_runs_on_the_wall_clock(self):
        """Fly resumes a suspended machine from a memory snapshot, and the
        guest's monotonic clock need not count the time it slept. A check made
        seconds before the suspend would then hold off the first check after a
        night's sleep, and with it the papers ingested overnight.
        """
        service = CoordinatesService(
            vector_store=MockVectorStorePort(),
            dim_reducer=MockDimensionalityReductionPort(),
            clusterer=MockClusteringPort(),
        )

        assert service._clock is time.time

    async def test_a_clock_stepped_backwards_does_not_hold_off_checks(
        self, service: CoordinatesService, store: CountingStore, clock: FakeClock
    ):
        await service.refresh_if_stale()
        store.chunks.append(paper_chunk("paper-c"))
        clock.advance(-3600)

        assert await service.refresh_if_stale() is True

    async def test_clearing_the_cache_restarts_the_interval(
        self, service: CoordinatesService, store: CountingStore
    ):
        await service.refresh_if_stale()
        await service.clear_cache()

        assert await service.refresh_if_stale() is True
        assert await atlas_ids(service) == {"paper-a", "paper-b"}


class TestConcurrency:
    async def test_concurrent_reads_share_one_recompute(
        self, store: CountingStore, clock: FakeClock
    ):
        """The Atlas page asks for embeddings and clusters at the same moment."""
        reducer = GatedReducer(released=False)
        service = CoordinatesService(
            vector_store=store,
            dim_reducer=reducer,
            clusterer=MockClusteringPort(),
            staleness_check_interval=INTERVAL,
            clock=clock,
        )

        async def read() -> tuple[bool, set[str]]:
            refreshed = await service.refresh_if_stale()
            return refreshed, await atlas_ids(service)

        readers = [asyncio.create_task(read()) for _ in range(5)]
        await until(lambda: reducer.active == 1)
        reducer.release.set()
        results = await asyncio.gather(*readers)

        assert [refreshed for refreshed, _ in results].count(True) == 1
        assert all(ids == {"paper-a", "paper-b"} for _, ids in results), (
            "a reader that arrives during a recompute must wait for its result"
        )
        assert reducer.runs == 1
        assert store.embedding_fetches == 1

    async def test_an_admin_recompute_never_overlaps_an_automatic_one(
        self, store: CountingStore, clock: FakeClock
    ):
        """Recomputes share the reducer and clusterer, which keep per-run state."""
        reducer = GatedReducer(released=False)
        service = CoordinatesService(
            vector_store=store,
            dim_reducer=reducer,
            clusterer=MockClusteringPort(),
            staleness_check_interval=INTERVAL,
            clock=clock,
        )

        automatic = asyncio.create_task(service.refresh_if_stale())
        await until(lambda: reducer.active == 1)
        admin = asyncio.create_task(service.recompute_all())
        for _ in range(10):
            await asyncio.sleep(0)
        reducer.release.set()
        await asyncio.gather(automatic, admin)

        assert reducer.max_active == 1
        assert reducer.runs == 2


class TestReadsDuringARecompute:
    """A reader waits for a recompute only when there is no Atlas to show.

    Right after the 2026-12-07 deploy a recompute took 212 s on the
    production machine, and every Atlas read waited it out: the page showed
    a spinner for three and a half minutes.
    """

    async def test_a_read_gets_the_stored_atlas_while_it_is_recomputed(
        self, store: CountingStore, clock: FakeClock
    ):
        reducer = GatedReducer(released=False)
        service = CoordinatesService(
            vector_store=store,
            dim_reducer=reducer,
            clusterer=MockClusteringPort(),
            storage=stored_atlas(),
            staleness_check_interval=INTERVAL,
            clock=clock,
        )
        await service.initialize()
        service.start_refresh()
        await until(lambda: reducer.active == 1)

        async with asyncio.timeout(1):
            await service.refresh_for_read()

        assert await atlas_ids(service) == {"paper-a", "paper-b"}
        assert "Old Pipeline" in await cluster_labels(service)

        reducer.release.set()
        await until(lambda: service.computed_at != STORED_AT)
        assert "Old Pipeline" not in await cluster_labels(service)

    async def test_a_read_waits_when_there_is_no_atlas_to_show(self, store: CountingStore):
        reducer = GatedReducer(released=False)
        service = CoordinatesService(
            vector_store=store, dim_reducer=reducer, clusterer=MockClusteringPort()
        )

        reader = asyncio.create_task(service.refresh_for_read())
        await until(lambda: reducer.active == 1)
        assert not reader.done()

        reducer.release.set()
        await reader
        assert await atlas_ids(service) == {"paper-a", "paper-b"}

    async def test_a_read_refreshes_a_stale_atlas_behind_it(
        self,
        service: CoordinatesService,
        store: CountingStore,
        reducer: GatedReducer,
        clock: FakeClock,
    ):
        await service.refresh_if_stale()
        computed_at = service.computed_at
        store.chunks.append(paper_chunk("paper-c"))
        clock.advance(INTERVAL)
        reducer.release.clear()

        async with asyncio.timeout(1):
            await service.refresh_for_read()
        assert await atlas_ids(service) == {"paper-a", "paper-b"}, (
            "the read that notices the change still gets the Atlas it had"
        )

        await until(lambda: reducer.active == 1)
        reducer.release.set()
        await until(lambda: service.computed_at != computed_at)
        assert await atlas_ids(service) == {"paper-a", "paper-b", "paper-c"}

    async def test_reads_within_the_interval_start_no_refresh(
        self, service: CoordinatesService, store: CountingStore
    ):
        await service.refresh_if_stale()

        for _ in range(3):
            await service.refresh_for_read()
        for _ in range(10):
            await asyncio.sleep(0)

        assert store.id_queries == 0

    async def test_close_stops_a_background_refresh(self, store: CountingStore):
        reducer = GatedReducer(released=False)
        service = CoordinatesService(
            vector_store=store, dim_reducer=reducer, clusterer=MockClusteringPort()
        )
        service.start_refresh()
        await until(lambda: reducer.active == 1)

        async with asyncio.timeout(1):
            await service.close()

        assert reducer.active == 0


class TestFailures:
    async def test_a_failed_check_serves_the_cached_atlas(
        self,
        service: CoordinatesService,
        store: CountingStore,
        clock: FakeClock,
        caplog: pytest.LogCaptureFixture,
    ):
        """A paused database must not take the Atlas down with it."""
        await service.refresh_if_stale()
        store.id_query_error = ConnectionError("database unreachable")
        clock.advance(INTERVAL)

        with caplog.at_level(logging.ERROR):
            assert await service.refresh_if_stale() is False

        assert await atlas_ids(service) == {"paper-a", "paper-b"}
        assert any("Research Atlas" in r.getMessage() for r in caplog.records)

        assert await service.refresh_if_stale() is False
        assert store.id_queries == 1, "a failing database is retried once per interval"

    async def test_a_failed_recompute_keeps_the_atlas_and_retries_later(
        self,
        service: CoordinatesService,
        store: CountingStore,
        reducer: GatedReducer,
        clock: FakeClock,
    ):
        await service.refresh_if_stale()
        computed_at = service.computed_at
        store.chunks.append(paper_chunk("paper-c"))
        reducer.error = RuntimeError("UMAP failed")
        clock.advance(INTERVAL)

        assert await service.refresh_if_stale() is False
        assert await atlas_ids(service) == {"paper-a", "paper-b"}
        assert service.computed_at == computed_at

        reducer.error = None
        assert await service.refresh_if_stale() is False
        clock.advance(INTERVAL)
        assert await service.refresh_if_stale() is True
        assert "paper-c" in await atlas_ids(service)

    async def test_an_admin_recompute_still_reports_failures(
        self, service: CoordinatesService, reducer: GatedReducer
    ):
        """Only automatic refreshes absorb errors; the admin endpoint answers 500."""
        reducer.error = RuntimeError("UMAP failed")

        with pytest.raises(RuntimeError, match="UMAP failed"):
            await service.recompute_all()


def build_app(
    store: MockVectorStorePort,
    reducer: MockDimensionalityReductionPort,
    storage: MockCoordinatesStoragePort | None = None,
):
    return create_app(
        embedding=MockEmbeddingPort(),
        vector_store=store,
        llm=MockLLMPort(),
        faithfulness=MockFaithfulnessPort(),
        reranker=MockRerankerPort(),
        evaluator=MockEvaluationPort(),
        query_storage=MockQueryStoragePort(),
        coordinates_storage=storage or MockCoordinatesStoragePort(),
        dim_reducer=reducer,
        clusterer=MockClusteringPort(),
    )


class TestAtlasEndpoints:
    @pytest.fixture
    async def client(
        self, store: CountingStore, monkeypatch: pytest.MonkeyPatch
    ) -> AsyncIterator[AsyncClient]:
        monkeypatch.setenv("ATLAS_STALENESS_CHECK_INTERVAL_SECONDS", "0")
        app = build_app(store, GatedReducer())
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            yield client

    async def test_reflect_a_paper_ingested_by_another_process(
        self, client: AsyncClient, store: CountingStore
    ):
        first = (await client.get("/papers/embeddings")).json()
        assert {p["paper_id"] for p in first["papers"]} == {"paper-a", "paper-b"}

        store.chunks.append(paper_chunk("paper-c"))

        # The read that notices the change starts the refresh; a later one sees it
        async with asyncio.timeout(2):
            while True:
                papers = (await client.get("/papers/embeddings")).json()["papers"]
                if len(papers) == 3:
                    break
                await asyncio.sleep(0)
        clusters = (await client.get("/papers/clusters")).json()["clusters"]
        assert {p["paper_id"] for p in papers} == {"paper-a", "paper-b", "paper-c"}
        clustered = {pid for c in clusters for pid in c["paper_ids"]}
        assert "paper-c" in clustered | {p["paper_id"] for p in papers if p["cluster_id"] is None}


class TestStartup:
    async def test_startup_refreshes_the_atlas_without_waiting_for_it(self, store: CountingStore):
        """A recompute must not hold the server back from answering other requests."""
        reducer = GatedReducer(released=False)
        app = build_app(store, reducer)

        async with asyncio.timeout(2), app.router.lifespan_context(app):
            await until(lambda: reducer.active == 1)
            reducer.release.set()
            await until(lambda: reducer.runs == 1)

    async def test_reads_answer_from_the_stored_atlas_during_the_startup_recompute(
        self, store: CountingStore
    ):
        """What a visitor saw for 212 s after the 2026-12-07 deploy: a spinner."""
        reducer = GatedReducer(released=False)
        app = build_app(store, reducer, stored_atlas())

        async with (
            asyncio.timeout(2),
            app.router.lifespan_context(app),
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
        ):
            await until(lambda: reducer.active == 1)

            papers = (await client.get("/papers/embeddings")).json()["papers"]
            clusters = (await client.get("/papers/clusters")).json()["clusters"]

            assert {p["paper_id"] for p in papers} == {"paper-a", "paper-b"}
            assert [c["label"] for c in clusters] == ["Old Pipeline"]
            reducer.release.set()

    async def test_shutdown_cancels_a_refresh_still_in_progress(self, store: CountingStore):
        reducer = GatedReducer(released=False)
        app = build_app(store, reducer)

        async with asyncio.timeout(2), app.router.lifespan_context(app):
            await until(lambda: reducer.active == 1)

        assert reducer.active == 0
