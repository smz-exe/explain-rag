# ExplainRAG

[![CI](https://github.com/smz-exe/explain-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/smz-exe/explain-rag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Question answering over arXiv papers that shows its work. Answers cite the passages they draw on, every claim is checked against those passages, and each pipeline stage is timed. The corpus can be explored as a 3D map.

**Live demo:** <https://explain-rag.vercel.app>

![Research Atlas with a query: a cited answer, the faithfulness report, and the reranked chunks](assets/query-flow.png)

## Features

- **Cited answers.** Bracketed citations link each claim to the retrieved chunk behind it.
- **Claim-level fact checks.** The answer is split into claims, and each one gets a verdict, the evidence, and the reasoning. Checking runs in the background, so the answer arrives in about 9 s instead of 42 s.
- **Reranking.** An optional cross-encoder reorders the retrieved chunks, and each chunk shows how far it moved.
- **Research Atlas.** A 3D UMAP map of every paper. HDBSCAN finds clusters in a separate 10-D projection, and each cluster is named by the terms that set it apart (class-based TF-IDF). Queries appear on the map, linked to the papers they retrieved.
- **Timing trace.** Measured latency for each stage.

<img src="assets/faithfulness-detail.png" width="360" alt="Faithfulness report: per-claim verdicts with evidence and reasoning">

## Architecture

Hexagonal (ports and adapters). The domain and application layers import no SDKs. Every external system sits behind a port and is wired up in `main.py`.

Tests enforce these boundaries. `test_port_conformance.py` parses every module and fails the build if the domain imports a framework, a service reaches into an adapter, an SDK leaks out of an outbound adapter, or an HTTP router takes more than one port.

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

The query pipeline, with median latencies from the evaluation run (28 papers, `claude-sonnet-5`):

```mermaid
flowchart LR
    Q[question] --> E[embed<br>9ms] --> R[pgvector top-k<br>168ms] --> RR[rerank<br>124ms] --> G[generate + cite<br>8.6s] --> A[answer returned]
    A -. background task .-> V[verify claims<br>34.0s] -. poll .-> F[faithfulness report]
```

The API responds as soon as the answer is generated, with `faithfulness_status: "pending"`, and the client polls `GET /query/{id}/faithfulness` for the report.

Stored queries are private. `POST /query` returns a short-lived token scoped to that one query. The read endpoints accept it, or an admin session, in the `Authorization` header, so it never shows up in URLs or logs.

## Evaluation

`app/eval/` holds a regression harness, not a benchmark. Each of its 28 questions was generated from one paper's abstract, so the source paper is the ground truth for retrieval and no LLM judge is involved.

On the original 28-paper corpus, the source paper appears in the top 10 for 82% of questions, and reranking those 10 chunks raises hit@1 from 0.46 to 0.61. Only the local embedding and reranking models affect these numbers; they were identical under `claude-sonnet-4-5` and `claude-sonnet-5`. The corpus has since grown to 128 papers, and the harness has not been re-run on it. Method and caveats: [app/eval/README.md](app/eval/README.md).

## Stack

| Layer | Technology |
|---|---|
| Backend | Python 3.12, FastAPI, anthropic SDK (Claude), FastEmbed (ONNX), asyncpg + pgvector |
| Frontend | Next.js 16, TypeScript, Tailwind, shadcn/ui, Three.js, orval-generated API client |
| Data | Supabase (PostgreSQL + pgvector), arXiv API |
| Deploy | Fly.io (API), Vercel (frontend), GitHub Actions CI/CD |

## Quality

- 491 backend tests, an 80% coverage gate, mypy, and ruff in CI
- 49 Playwright specs run at desktop and mobile sizes: queries, deferred verification, admin login and ingest, error states, and layout
- Reproducible builds: Docker installs from `uv.lock`, the generated API client is committed, and pnpm is pinned
- CI deploys to Fly.io only after every check passes

## Development

Requires PostgreSQL with pgvector (locally: `supabase start`) and the variables in [app/.env.example](app/.env.example).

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
