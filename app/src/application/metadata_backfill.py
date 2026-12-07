"""Repair papers that were stored without their authors, abstract or links.

Until 2026-08-26 the ingestion service handed the vector store only chunks,
and the store looked for the paper's authors, abstract and links in chunk
metadata that never carried them. Every paper ingested before then was stored
with those four fields empty, and re-ingesting would replace its chunks. This
fills the empty fields from the paper source and leaves the chunks alone.
"""

import logging
import re
from dataclasses import dataclass

from src.domain.entities.paper import Paper, StoredPaper
from src.domain.ports.paper_source import PaperNotFoundError, PaperSourcePort
from src.domain.ports.vector_store import VectorStorePort

logger = logging.getLogger(__name__)

# The fields a backfill may write, in the order reports list them. The title
# is not among them: every stored paper has one, and citations carry it.
BACKFILL_FIELDS: tuple[str, ...] = ("authors", "abstract", "url", "pdf_url")


@dataclass(frozen=True)
class FilledPaper:
    """A paper whose empty fields were filled (or would be, in a dry run).

    source_arxiv_id is the id of the record the values came from. The source
    may answer with a later version than the one stored, whose chunks were
    cut from the earlier PDF; reports show the difference.
    """

    arxiv_id: str
    fields: tuple[str, ...]
    source_arxiv_id: str


@dataclass(frozen=True)
class FailedPaper:
    """A paper the backfill could not repair, and why."""

    arxiv_id: str
    reason: str


@dataclass(frozen=True)
class MetadataBackfillResult:
    """Outcome of one backfill run over the whole store."""

    filled: tuple[FilledPaper, ...]
    failed: tuple[FailedPaper, ...]
    complete: int  # papers that already had every field


def _has_value(value: str | list[str]) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    return any(item.strip() for item in value)


def _missing_fields(paper: StoredPaper | Paper) -> tuple[str, ...]:
    return tuple(name for name in BACKFILL_FIELDS if not _has_value(getattr(paper, name)))


def _base_id(arxiv_id: str) -> str:
    """The arXiv id without its version suffix (solv-int/9801001 keeps its 'v')."""
    return re.sub(r"v\d+$", "", arxiv_id.strip()).casefold()


def _same_title(a: str, b: str) -> bool:
    """arXiv wraps long titles with a newline and indentation."""
    return " ".join(a.split()).casefold() == " ".join(b.split()).casefold()


def _mismatch(paper: StoredPaper, record: Paper) -> str | None:
    """Why the record cannot be this paper's, or None if it is."""
    if _base_id(record.arxiv_id) != _base_id(paper.arxiv_id):
        return f"source returned another paper: {record.arxiv_id!r}"
    if not paper.title.strip():
        return "stored paper has no title to check the record against"
    if not _same_title(record.title, paper.title):
        return f"source returned another title: {record.title!r}"
    return None


class MetadataBackfillService:
    """Fills stored papers' empty metadata fields from the paper source."""

    def __init__(self, vector_store: VectorStorePort, paper_source: PaperSourcePort):
        """Initialize the backfill service.

        Args:
            vector_store: Adapter holding the stored papers.
            paper_source: Adapter to fetch each paper's metadata from.
        """
        self._vector_store = vector_store
        self._paper_source = paper_source

    async def backfill(self, dry_run: bool = False) -> MetadataBackfillResult:
        """Fill every stored paper's empty authors, abstract and links.

        A field that already has a value is kept, so a second run changes
        nothing. Papers are fetched one at a time: the source is rate limited.

        Args:
            dry_run: Fetch and report, but write nothing.

        Returns:
            The papers filled, the papers that failed, and how many needed nothing.
        """
        papers = await self._vector_store.list_papers()
        incomplete = [p for p in papers if _missing_fields(p)]

        filled: list[FilledPaper] = []
        failed: list[FailedPaper] = []
        for paper in incomplete:
            outcome = await self._repair(paper, dry_run)
            if isinstance(outcome, FilledPaper):
                filled.append(outcome)
            else:
                logger.warning(f"Metadata backfill failed for {outcome.arxiv_id}: {outcome.reason}")
                failed.append(outcome)

        return MetadataBackfillResult(
            filled=tuple(filled),
            failed=tuple(failed),
            complete=len(papers) - len(incomplete),
        )

    async def _repair(self, paper: StoredPaper, dry_run: bool) -> FilledPaper | FailedPaper:
        """Repair one paper; any error becomes a failure, so the run goes on."""
        try:
            return await self._fill(paper, dry_run)
        except PaperNotFoundError as e:
            return FailedPaper(paper.arxiv_id, str(e))
        except Exception as e:
            # A dropped connection or a source outage fails this paper only.
            # The papers already written still get reported.
            logger.exception(f"Metadata backfill raised for {paper.arxiv_id}")
            return FailedPaper(paper.arxiv_id, f"{type(e).__name__}: {e}")

    async def _fill(self, paper: StoredPaper, dry_run: bool) -> FilledPaper | FailedPaper:
        """Fetch one paper's record and write the fields it was missing."""
        record = await self._paper_source.fetch_by_id(paper.arxiv_id)

        mismatch = _mismatch(paper, record)
        if mismatch is not None:
            return FailedPaper(paper.arxiv_id, mismatch)

        offered = set(BACKFILL_FIELDS) - set(_missing_fields(record))
        fields = tuple(name for name in _missing_fields(paper) if name in offered)
        if not fields:
            return FailedPaper(paper.arxiv_id, "source has none of the missing fields")

        if not dry_run:
            repaired = paper.model_copy(update={name: getattr(record, name) for name in fields})
            if not await self._vector_store.update_paper_metadata(repaired):
                return FailedPaper(paper.arxiv_id, "paper is no longer stored")

        return FilledPaper(paper.arxiv_id, fields, record.arxiv_id)
