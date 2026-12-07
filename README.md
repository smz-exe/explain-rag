# ExplainRAG

[![CI](https://github.com/smz-exe/explain-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/smz-exe/explain-rag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Explainable Retrieval-Augmented Generation over arXiv papers. Every answer carries inline citations, a claim-level faithfulness report, and a per-stage timing trace; the corpus itself is browsable as a 3D map.

**Live demo:** <https://explain-rag.vercel.app>

![Research Atlas with a query: connection lines to retrieved papers, a cited answer, and the faithfulness report](assets/query-flow.png)

## Features

- **Cited answers** — bracket citations map every claim in the answer to the retrieved chunks it came from
- **Claim-level faithfulness verification** — the answer is decomposed into claims and each is checked against the retrieved context, with verdict, evidence chunks, and reasoning. Verification runs as a background task, so the answer returns in ~9s instead of ~42s and the report fills in while you read
- **Cross-encoder reranking** — optional; each chunk displays its vector rank next to its reranked rank
- **Research Atlas** — UMAP projection of all paper embeddings into 3D, grouped by HDBSCAN clusters found in a separate 10-dimensional UMAP space. Each cluster is numbered and named by the terms that set it apart from the others (class-based TF-IDF over titles and abstracts); pointing at a cluster in the list or the view fades the rest. Queries are projected into the same 3D space with connections to the retrieved papers
- **Timing trace** — measured latency for every pipeline stage

<img src="assets/faithfulness-detail.png" width="360" alt="Faithfulness report: per-claim verdicts with evidence and reasoning">

## Architecture

Hexagonal (ports & adapters). The domain and application layers import no SDKs; every external system sits behind a port ABC and is injected in `main.py`.

These boundaries are enforced by tests, not by convention. `test_port_conformance.py` walks the AST of every module and fails the build if the domain imports a driver or framework, the application reaches into an adapter, an SDK escapes an outbound adapter, or an HTTP router takes more than one port instead of delegating to a service.

```mermaid
flowchart LR
    subgraph Inbound
        HTTP[FastAPI routers]
        CLI[ingest / eval CLIs]
    end
    subgraph Application
        SVC[Query · Ingestion · Paper<br>Evaluation · Stats · Coordinates]
    end
    subgraph Ports
        P[12 port ABCs]
    end
    subgraph Adapters
        LLM[Anthropic SDK<br>generate · verify · judge]
        VEC[PostgreSQL + pgvector]
        EMB[FastEmbed ONNX<br>embed · rerank]
        ARX[arXiv client]
    end
    HTTP --> SVC
    CLI --> SVC
    SVC --> P
    P --> LLM
    P --> VEC
    P --> EMB
    P --> ARX
```

Query pipeline, with measured median latencies (28-question harness run on `claude-sonnet-5`, against the earlier 28-paper corpus):

```mermaid
flowchart LR
    Q[question] --> E[embed<br>9ms] --> R[pgvector top-k<br>168ms] --> RR[rerank<br>124ms] --> G[generate + cite<br>8.6s] --> A[answer returned]
    A -. background task .-> V[verify claims<br>34.0s] -. poll .-> F[faithfulness report]
```

Verification dominates end-to-end latency, so it is deferred: the API responds after generation with `faithfulness_status: "pending"` and the client polls `GET /query/{id}/faithfulness`.

Reading a stored query takes more than knowing its id. `POST /query` returns a short-lived capability token scoped to that single query, and the read endpoints (explanation, faithfulness, export) accept either that token or an admin session. The token is sent in the `Authorization` header rather than the URL, so it stays out of browser history and server logs.

## Evaluation

`app/eval/` contains a quality harness: a committed 28-question set generated one-per-paper from abstracts, so each question has its source paper as retrieval ground truth by construction — no LLM judge in the retrieval metrics. Committed results: source-paper hit rate 0.82 @ top-10; reranking improves hit@1 from 0.46 to 0.61 within the retrieved window. These figures are identical across the `claude-sonnet-4-5` and `claude-sonnet-5` runs, which is the expected consequence of keeping the LLM out of the retrieval metrics: only the local embedding and reranking models decide them. All figures here, latencies included, were measured on the 28-paper corpus. The corpus is now 128 papers and the harness has not been re-run on it, so read them as results for the smaller corpus. Method and caveats: [app/eval/README.md](app/eval/README.md).

## Stack

| Layer | Technology |
|---|---|
| Backend | Python 3.12, FastAPI, anthropic SDK (Claude), FastEmbed (ONNX), asyncpg + pgvector |
| Frontend | Next.js 16, TypeScript, Tailwind, shadcn/ui, Three.js, orval-generated API client |
| Data | Supabase (PostgreSQL + pgvector), arXiv API |
| Deploy | Fly.io (API), Vercel (frontend), GitHub Actions CI/CD |

## Quality

- 416 backend tests with an enforced 80% coverage gate; mypy and ruff in CI
- 68 Playwright E2E checks covering the query flow, deferred verification, admin auth and ingest, error handling, and responsive layout
- Reproducible builds: Docker installs from `uv.lock`, the generated API client is committed, pnpm is pinned via `packageManager`
- CI deploys to Fly.io only after every gate passes

## Development

Requires a PostgreSQL database with pgvector (locally: `supabase start`) and the env vars in [app/.env.example](app/.env.example).

```bash
# backend (from app/)
uv sync --extra dev
uv run uvicorn src.main:app --reload --port 8000
uv run pytest tests/ --cov=src

# frontend (from frontend/)
pnpm install
pnpm dev
pnpm test:e2e
```

```
app/
  src/domain/        # entities + port ABCs (stdlib and pydantic only)
  src/application/   # services
  src/adapters/      # inbound HTTP/CLI, outbound integrations
  eval/              # quality harness: question set, results, methodology
frontend/
  src/api/           # generated by orval (do not edit)
  src/components/    # UI
  e2e/               # Playwright specs
```
