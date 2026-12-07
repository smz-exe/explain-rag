"""CLI for filling in authors, abstracts and links missing from stored papers.

Papers ingested before 2026-08-26 were stored with these fields empty. This
fetches each such paper from arXiv and writes only the empty fields; chunks and
embeddings are not touched, so retrieval does not change. Papers that already
have every field are skipped, so the command is safe to repeat:

    uv run python -m src.adapters.inbound.cli.backfill_metadata --dry-run
    uv run python -m src.adapters.inbound.cli.backfill_metadata --env-file .env.production

The Atlas names its clusters from the abstracts. A running API recomputes the
Atlas only when its set of papers changes or the process restarts, so after a
backfill use the admin Recompute (or deploy) to see the new names.
"""

import argparse
import asyncio
import logging
import sys

from src.adapters.outbound.arxiv_client import ArxivPaperSource
from src.adapters.outbound.postgres_vector_store import PostgresVectorStore
from src.application.metadata_backfill import MetadataBackfillResult, MetadataBackfillService
from src.config import Settings

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the backfill CLI."""
    parser = argparse.ArgumentParser(
        prog="backfill_metadata",
        description="Fill in authors, abstracts and links missing from stored papers.",
    )
    parser.add_argument(
        "--env-file",
        default=".env",
        help="Env file with DATABASE_URL etc. (default: .env; use .env.production for prod)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch from arXiv and show what would be filled, without writing anything",
    )
    return parser


def print_report(result: MetadataBackfillResult, dry_run: bool) -> int:
    """Print what the run filled and what failed. Returns a process exit code."""
    verb = "would fill:" if dry_run else "filled:    "
    for paper in result.filled:
        # arXiv answers with the latest version, which may postdate the stored one
        source = (
            "" if paper.source_arxiv_id == paper.arxiv_id else f"  (from {paper.source_arxiv_id})"
        )
        print(f"{verb} {paper.arxiv_id}  {', '.join(paper.fields)}{source}")
    for failure in result.failed:
        print(f"error:      {failure.arxiv_id}  {failure.reason}", file=sys.stderr)

    counts = f"{len(result.failed)} failed, {result.complete} already complete."
    if dry_run:
        print(f"Dry run, nothing written: {len(result.filled)} would be filled, {counts}")
    else:
        print(f"Done: {len(result.filled)} filled, {counts}")
    return 1 if result.failed else 0


async def run(args: argparse.Namespace) -> int:
    """Execute the backfill. Returns a process exit code."""
    # pydantic-settings accepts _env_file at runtime but does not type it
    settings = Settings(_env_file=args.env_file)  # type: ignore[call-arg]

    vector_store = PostgresVectorStore(
        database_url=settings.database_url,
        pool_min_size=1,
        pool_max_size=2,
    )
    service = MetadataBackfillService(
        vector_store=vector_store,
        paper_source=ArxivPaperSource(),
    )

    try:
        result = await service.backfill(dry_run=args.dry_run)
        return print_report(result, dry_run=args.dry_run)
    finally:
        await vector_store.close()


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    args = build_parser().parse_args(argv)
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
