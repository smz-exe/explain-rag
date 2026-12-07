"""Tests for MetadataBackfillService, which repairs papers stored without metadata.

Papers ingested before the store was handed the Paper itself were written with
empty authors, abstract, url and pdf_url. The Atlas names clusters from the
abstracts, so those papers labelled their clusters by title alone.
"""

import pytest

from src.application.metadata_backfill import (
    BACKFILL_FIELDS,
    FailedPaper,
    FilledPaper,
    MetadataBackfillService,
)
from src.domain.entities.chunk import Chunk
from src.domain.entities.paper import Paper, StoredPaper, StoreStats
from src.domain.ports.paper_source import PaperNotFoundError, PaperSourcePort
from src.domain.ports.vector_store import VectorStorePort

TITLE = "Attention Is All You Need"


def _stored(arxiv_id: str = "1706.03762v7", **fields) -> StoredPaper:
    """A stored paper; by default one the old ingest left without metadata."""
    return StoredPaper(
        paper_id=f"id-{arxiv_id}",
        arxiv_id=arxiv_id,
        title=fields.pop("title", TITLE),
        chunk_count=40,
        **fields,
    )


def _complete(arxiv_id: str = "2005.11401v4") -> StoredPaper:
    return _stored(
        arxiv_id,
        title="Retrieval-Augmented Generation",
        authors=["Lewis, P."],
        abstract="Stored abstract.",
        url=f"http://arxiv.org/abs/{arxiv_id}",
        pdf_url=f"http://arxiv.org/pdf/{arxiv_id}",
    )


def _record(arxiv_id: str = "1706.03762v7", **fields) -> Paper:
    """What the paper source returns for a fetch."""
    return Paper(
        id="minted-per-fetch",
        arxiv_id=arxiv_id,
        title=fields.pop("title", TITLE),
        authors=fields.pop("authors", ["Vaswani, A.", "Shazeer, N."]),
        abstract=fields.pop("abstract", "The dominant sequence transduction models..."),
        url=fields.pop("url", f"http://arxiv.org/abs/{arxiv_id}"),
        pdf_url=fields.pop("pdf_url", f"http://arxiv.org/pdf/{arxiv_id}"),
    )


class PaperShelf(VectorStorePort):
    """Vector store fake holding stored papers and recording metadata writes."""

    def __init__(
        self,
        papers: list[StoredPaper],
        vanished: frozenset[str] = frozenset(),
        unreachable: frozenset[str] = frozenset(),
    ):
        self._papers = {p.paper_id: p for p in papers}
        self._vanished = vanished
        self._unreachable = unreachable
        self.writes: list[StoredPaper] = []

    async def list_papers(self) -> list[StoredPaper]:
        return list(self._papers.values())

    async def update_paper_metadata(self, paper: StoredPaper) -> bool:
        if paper.paper_id in self._unreachable:
            raise ConnectionError("connection was closed in the middle of operation")
        self.writes.append(paper)
        if paper.paper_id not in self._papers or paper.paper_id in self._vanished:
            return False
        self._papers = {**self._papers, paper.paper_id: paper}
        return True

    async def add_chunks(
        self, paper: Paper, chunks: list[Chunk], embeddings: list[list[float]]
    ) -> None:
        raise AssertionError("a metadata backfill must not write chunks")

    async def search(
        self, query_embedding: list[float], top_k: int = 10, paper_ids: list[str] | None = None
    ) -> list[tuple[Chunk, float]]:
        return []

    async def get_stats(self) -> StoreStats:
        return StoreStats(chunk_count=0, paper_count=len(self._papers))

    async def delete_paper(self, paper_id: str) -> int | None:
        raise AssertionError("a metadata backfill must not delete papers")

    async def get_paper_embeddings(self) -> list[tuple[str, list[float]]]:
        return []

    async def get_embedded_paper_ids(self) -> set[str]:
        return set()


def _base(arxiv_id: str) -> str:
    return arxiv_id.rsplit("v", 1)[0]


class ArxivRecords(PaperSourcePort):
    """Paper source answering fetches from fixed records.

    Like the arXiv adapter, it ignores the requested version and answers with
    the record it holds. `answers` pins the record for a requested id, and
    `down` lists ids whose fetch raises something other than "not found".
    """

    def __init__(
        self,
        records: list[Paper],
        answers: dict[str, Paper] | None = None,
        down: frozenset[str] = frozenset(),
    ):
        self._records = {_base(r.arxiv_id): r for r in records}
        self._answers = answers or {}
        self._down = down
        self.fetched: list[str] = []

    async def fetch_by_id(self, arxiv_id: str) -> Paper:
        self.fetched.append(arxiv_id)
        if arxiv_id in self._down:
            raise RuntimeError("arXiv returned HTTP 503")
        if arxiv_id in self._answers:
            return self._answers[arxiv_id]
        if _base(arxiv_id) not in self._records:
            raise PaperNotFoundError(f"Paper not found: {arxiv_id}")
        return self._records[_base(arxiv_id)]

    async def search(self, query: str, max_results: int = 5) -> list[Paper]:
        return []

    async def extract_chunks(self, paper: Paper, chunk_size: int, chunk_overlap: int):
        raise AssertionError("a metadata backfill must not download PDFs")


def _service(store: PaperShelf, source: ArxivRecords) -> MetadataBackfillService:
    return MetadataBackfillService(vector_store=store, paper_source=source)


class TestFilling:
    """Which fields get written, and with what."""

    @pytest.mark.asyncio
    async def test_fills_every_empty_field_from_the_source(self):
        """A paper stored with nothing gets all four fields, keyed on its own id."""
        store = PaperShelf([_stored()])
        record = _record()

        result = await _service(store, ArxivRecords([record])).backfill()

        assert result.filled == (FilledPaper("1706.03762v7", BACKFILL_FIELDS, "1706.03762v7"),)
        (written,) = store.writes
        assert written.paper_id == "id-1706.03762v7"
        assert written.title == TITLE
        assert written.authors == record.authors
        assert written.abstract == record.abstract
        assert written.url == record.url
        assert written.pdf_url == record.pdf_url

    @pytest.mark.asyncio
    async def test_keeps_fields_that_already_have_a_value(self):
        """Only empty fields are filled; a stored value wins over the source's."""
        store = PaperShelf([_stored(url="http://stored/url")])

        result = await _service(store, ArxivRecords([_record()])).backfill()

        assert result.filled == (
            FilledPaper("1706.03762v7", ("authors", "abstract", "pdf_url"), "1706.03762v7"),
        )
        assert store.writes[0].url == "http://stored/url"

    @pytest.mark.asyncio
    async def test_blank_values_count_as_missing(self):
        """Whitespace or an author list of blanks is no better than nothing."""
        store = PaperShelf([_stored(abstract="  \n", authors=[" "], url="u", pdf_url="p")])

        result = await _service(store, ArxivRecords([_record()])).backfill()

        assert result.filled == (
            FilledPaper("1706.03762v7", ("authors", "abstract"), "1706.03762v7"),
        )

    @pytest.mark.asyncio
    async def test_asks_for_the_stored_id(self):
        """The fetch uses the stored arXiv id as is; the source decides the version."""
        source = ArxivRecords([_record()])

        await _service(PaperShelf([_stored()]), source).backfill()

        assert source.fetched == ["1706.03762v7"]

    @pytest.mark.asyncio
    async def test_records_which_version_the_values_came_from(self):
        """A later version is the same paper, but the report must say so."""
        store = PaperShelf([_stored("1706.03762v5")])

        result = await _service(store, ArxivRecords([_record("1706.03762v7")])).backfill()

        assert result.filled == (FilledPaper("1706.03762v5", BACKFILL_FIELDS, "1706.03762v7"),)
        assert store.writes[0].arxiv_id == "1706.03762v5"

    @pytest.mark.asyncio
    async def test_fills_what_the_source_has_and_leaves_the_rest(self):
        """A field the source cannot supply stays empty for a later run."""
        store = PaperShelf([_stored()])

        result = await _service(store, ArxivRecords([_record(pdf_url="")])).backfill()

        assert result.filled == (
            FilledPaper("1706.03762v7", ("authors", "abstract", "url"), "1706.03762v7"),
        )
        assert store.writes[0].pdf_url == ""


class TestScope:
    """Which papers are touched at all."""

    @pytest.mark.asyncio
    async def test_complete_papers_are_neither_fetched_nor_written(self):
        """A paper with every field is counted, not re-fetched."""
        store = PaperShelf([_complete(), _stored()])
        source = ArxivRecords([_record()])

        result = await _service(store, source).backfill()

        assert result.complete == 1
        assert source.fetched == ["1706.03762v7"]
        assert [w.paper_id for w in store.writes] == ["id-1706.03762v7"]

    @pytest.mark.asyncio
    async def test_a_second_run_changes_nothing(self):
        """Once filled, a paper is complete, so the backfill is safe to repeat."""
        store = PaperShelf([_stored()])
        source = ArxivRecords([_record()])
        await _service(store, source).backfill()

        again = await _service(store, source).backfill()

        assert again.filled == ()
        assert again.complete == 1
        assert len(store.writes) == 1
        assert source.fetched == ["1706.03762v7"]

    @pytest.mark.asyncio
    async def test_dry_run_reports_without_writing(self):
        """A dry run still asks the source, so it shows what a real run would fill."""
        store = PaperShelf([_stored()])
        source = ArxivRecords([_record()])

        result = await _service(store, source).backfill(dry_run=True)

        assert result.filled == (FilledPaper("1706.03762v7", BACKFILL_FIELDS, "1706.03762v7"),)
        assert source.fetched == ["1706.03762v7"]
        assert store.writes == []


class TestFailures:
    """Papers that cannot be repaired are reported, and do not stop the rest."""

    @pytest.mark.asyncio
    async def test_a_paper_the_source_cannot_find_is_reported(self):
        store = PaperShelf([_stored("0000.00000v1"), _stored()])

        result = await _service(store, ArxivRecords([_record()])).backfill()

        assert result.failed == (FailedPaper("0000.00000v1", "Paper not found: 0000.00000v1"),)
        assert result.filled == (FilledPaper("1706.03762v7", BACKFILL_FIELDS, "1706.03762v7"),)

    @pytest.mark.asyncio
    async def test_a_record_with_another_title_is_not_written(self):
        """A fetch that returns a different paper must not overwrite this one."""
        store = PaperShelf([_stored()])
        source = ArxivRecords([_record(title="Some Other Paper")])

        result = await _service(store, source).backfill()

        assert store.writes == []
        assert result.filled == ()
        (failure,) = result.failed
        assert failure.arxiv_id == "1706.03762v7"
        assert "Some Other Paper" in failure.reason

    @pytest.mark.asyncio
    async def test_title_comparison_ignores_case_and_line_breaks(self):
        """arXiv titles wrap with newlines and runs of spaces."""
        store = PaperShelf([_stored()])
        source = ArxivRecords([_record(title="Attention is all\n  you need")])

        result = await _service(store, source).backfill()

        assert result.failed == ()
        assert store.writes[0].title == TITLE, "the stored title is kept, not the record's"

    @pytest.mark.asyncio
    async def test_a_record_for_another_arxiv_id_is_not_written(self):
        """Matching titles are not enough when the source answered for another paper."""
        store = PaperShelf([_stored()])
        source = ArxivRecords([], answers={"1706.03762v7": _record("2005.11401v4")})

        result = await _service(store, source).backfill()

        assert store.writes == []
        (failure,) = result.failed
        assert "2005.11401v4" in failure.reason

    @pytest.mark.asyncio
    async def test_a_paper_without_a_stored_title_is_not_written(self):
        """With no title to compare, nothing confirms the record is this paper."""
        store = PaperShelf([_stored(title="")])
        source = ArxivRecords([_record(title="")])

        result = await _service(store, source).backfill()

        assert store.writes == []
        assert [f.arxiv_id for f in result.failed] == ["1706.03762v7"]

    @pytest.mark.asyncio
    async def test_a_source_outage_fails_that_paper_only(self):
        """An error other than "not found" is reported, and the next paper still runs."""
        store = PaperShelf([_stored("2005.11401v4"), _stored()])
        source = ArxivRecords([_record()], down=frozenset({"2005.11401v4"}))

        result = await _service(store, source).backfill()

        assert result.failed == (
            FailedPaper("2005.11401v4", "RuntimeError: arXiv returned HTTP 503"),
        )
        assert [f.arxiv_id for f in result.filled] == ["1706.03762v7"]

    @pytest.mark.asyncio
    async def test_a_failed_write_fails_that_paper_only(self):
        """A dropped connection on one write must not lose the report of the others."""
        broken = _stored("2005.11401v4")
        store = PaperShelf([broken, _stored()], unreachable=frozenset({broken.paper_id}))
        source = ArxivRecords([_record(), _record("2005.11401v4")])

        result = await _service(store, source).backfill()

        (failure,) = result.failed
        assert failure.arxiv_id == "2005.11401v4"
        assert failure.reason.startswith("ConnectionError:")
        assert [f.arxiv_id for f in result.filled] == ["1706.03762v7"]
        assert [w.paper_id for w in store.writes] == ["id-1706.03762v7"]

    @pytest.mark.asyncio
    async def test_a_source_with_nothing_to_offer_is_a_failure(self):
        """Nothing written, and the paper is not mistaken for repaired."""
        store = PaperShelf([_stored()])
        empty = _record(authors=[], abstract="", url="", pdf_url="")

        result = await _service(store, ArxivRecords([empty])).backfill()

        assert store.writes == []
        assert result.filled == ()
        assert [f.arxiv_id for f in result.failed] == ["1706.03762v7"]

    @pytest.mark.asyncio
    async def test_a_paper_deleted_mid_run_is_a_failure(self):
        """The store reports the row gone; that is not a repair."""
        store = PaperShelf([_stored()], vanished=frozenset({"id-1706.03762v7"}))

        result = await _service(store, ArxivRecords([_record()])).backfill()

        assert result.filled == ()
        assert [f.arxiv_id for f in result.failed] == ["1706.03762v7"]
