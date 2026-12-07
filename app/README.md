# ExplainRAG Backend

Explainable Retrieval-Augmented Generation for academic papers.

## Setup

```bash
cd app
uv sync
cp .env.example .env
# Edit .env with your API keys
```

## Running

```bash
# Start FastAPI server
uv run uvicorn src.main:app --reload --port 8000

# Run tests
uv run pytest tests/ -v
```

## Batch Paper Ingestion (CLI)

Ingest arXiv papers from the command line without going through the HTTP API.
The pipeline (arXiv fetch → PDF chunking → local embedding → pgvector insert)
runs on your machine; `--env-file` selects the target database, so pointing it
at `.env.production` writes to the production Supabase instance. Papers already
in the store are skipped automatically.

```bash
# Specific papers into the local database
uv run python -m src.adapters.inbound.cli.ingest 2005.11401 1810.04805

# Curated seed corpus into production
uv run python -m src.adapters.inbound.cli.ingest --file seeds/papers.txt --env-file .env.production

# Search arXiv and ingest the top matches
uv run python -m src.adapters.inbound.cli.ingest --search "retrieval augmented generation" --max-results 5

# Preview what would be ingested without writing anything
uv run python -m src.adapters.inbound.cli.ingest --file seeds/papers.txt --dry-run
```

The Research Atlas picks up new papers by itself: its endpoints compare the papers
in the database with the cached coordinates (at most every
`ATLAS_STALENESS_CHECK_INTERVAL_SECONDS`, default 30) and recompute when they differ.
The next Atlas view after an ingest waits for that recompute. The admin page's
recompute button is only needed to force a fresh layout.

### Backfilling paper metadata

Papers ingested before 2026-08-26 were stored without authors, abstract or
links. This command fetches each such paper from arXiv and fills only the empty
fields, leaving chunks and embeddings untouched. Papers that already have every
field are skipped, so it is safe to repeat.

```bash
# Show what would be filled, without writing anything
uv run python -m src.adapters.inbound.cli.backfill_metadata --env-file .env.production --dry-run

# Fill the missing fields in production
uv run python -m src.adapters.inbound.cli.backfill_metadata --env-file .env.production
```

The Atlas names its clusters from the abstracts, but a metadata change does not
change the set of papers, so the running API keeps its current names until the
admin page's recompute button is pressed or the API restarts (a deploy does this).

## API Documentation

Once running, visit http://localhost:8000/docs for the OpenAPI documentation.
