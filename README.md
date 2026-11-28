# Research Paper RAG

[![CI](https://github.com/ronketer/research-paper-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/ronketer/research-paper-rag/actions/workflows/ci.yml)

A local-first **Retrieval-Augmented Generation (RAG)** application for asking questions across academic PDFs, comparing papers, and returning answers grounded in retrieved evidence with page-level citations.

The project is designed as a production-style modular Python application rather than a notebook demo: it includes an installable `src/` package, dependency-injected application services, persistent vector storage, deterministic routing, reproducible retrieval evaluation, and automated tests.

> **Deployment status:** the API is **not deployed**. The Docker image is built in CI and has been run locally; the [AWS EC2 section](#deploying-to-aws-ec2) lists documented steps that have not been carried out against a live instance.

## Highlights

- **End-to-end RAG pipeline** — PDF ingestion → chunking → embeddings → ChromaDB retrieval → LLM generation
- **Single-paper Q&A and two-paper comparison** with source-page metadata
- **Modular application architecture** with a composition root and dependency-injected `RAGService`
- **Two chunking strategies** evaluated under the same controlled benchmark
- **Deterministic 30-question retrieval benchmark** requiring no API key or LLM judge
- **Read-only HTTP API** (FastAPI) with `POST /query` behind a shared-secret header and a dependency-free `GET /health`
- **Containerized:** CPU-only image with the index and embedding model baked in, run by Docker Compose, built in CI on every push
- **84 automated tests** across API, UI, application, ingestion, routing, retrieval, generation, and persistence
- **Local-first by default:** local runs (UI, CLI, API from source) default to Ollama (`ollama:qwen3:4b`). The Docker image instead defaults to a hosted model (`openai:gpt-4.1-mini`), because the CPU-only instance it targets cannot run a local LLM at usable speed. Both are one `PAPER_QA_MODEL` setting.

> **Measured result:** the naive chunking baseline achieved **0.299 source-page F1@K**, compared with **0.260** for the current section-aware implementation. The project keeps the weaker experiment instead of hiding it because the benchmark provides evidence for the next retrieval iteration.

---

## What It Does

1. Upload an academic PDF.
2. Choose a chunking strategy.
3. Ask a question about one paper, compare two papers, or let the router choose automatically.
4. Retrieve relevant evidence from ChromaDB.
5. Generate an answer constrained to the retrieved context.
6. Display page-level sources alongside the answer.

Example questions:

> “Why are in-batch negatives efficient for training DPR?”

> “Compare the passage collections used by DPR and RAG.”

---

## Architecture

The project uses a **modular monolith**. The UI does not directly orchestrate loaders, chunkers, ChromaDB, routing, and generation. Instead, it calls a small application-facing API, while `bootstrap.py` acts as the composition root that wires concrete implementations into `RAGService`.

```mermaid
flowchart TD
    CLIENT["HTTP client<br/>curl / frontend"]
    API["FastAPI<br/>paper_qa/api.py<br/>X-API-Key auth"]
    UI["Gradio UI (local dev)<br/>app.py"]
    BOOT["Composition Root<br/>paper_qa/bootstrap.py"]
    APP["Application Service<br/>RAGService"]

    INGEST["Ingestion<br/>loader + chunker"]
    ROUTE["Routing<br/>deterministic classifier"]
    GEN["Generation<br/>LLM chains + prompts"]
    RET["Retrieval Policy<br/>question/comparison retrieval"]
    STORE["Infrastructure<br/>ChromaDB + embeddings"]

    CLIENT --> API
    API --> BOOT
    UI --> BOOT
    BOOT --> APP

    BOOT -. injects .-> INGEST
    BOOT -. injects .-> ROUTE
    BOOT -. injects .-> GEN
    BOOT -. injects .-> STORE

    APP --> INGEST
    APP --> ROUTE
    APP --> GEN
    APP --> STORE

    GEN --> RET
    RET --> STORE
    GEN --> LLM["Chat model<br/>Ollama locally / OpenAI in the image"]
```

### Deployment (planned, not yet deployed)

```mermaid
flowchart LR
    DEV["git push"] --> CI["GitHub Actions<br/>ruff, pytest, docker build"]
    subgraph EC2["AWS EC2 instance"]
        subgraph C["Docker Compose: api service"]
            UV["uvicorn, 1 worker<br/>:8000"]
            IDX[("Chroma index<br/>baked into image")]
            EMB["MiniLM embeddings<br/>baked into image"]
        end
        ENV[".env (chmod 600)<br/>API keys"]
    end
    USER["Client"] -->|"POST /query + X-API-Key"| UV
    ENV -.->|env_file| UV
    UV --> IDX
    UV --> EMB
    UV -->|HTTPS| OPENAI["OpenAI API"]
```

### Why this structure?

- **Presentation stays thin:** Gradio owns UI state, formatting, and user-facing errors.
- **Application logic is testable:** `RAGService` receives dependencies instead of constructing infrastructure internally.
- **Retrieval policy is separate from generation:** retrieval limits and future ranking/budgeting changes do not belong inside prompt/LLM code.
- **Infrastructure is replaceable:** ChromaDB and embedding choices are concrete implementation details.
- **The composition root is explicit:** concrete dependencies are wired in one place rather than scattered throughout the codebase.

### Query flow

```mermaid
sequenceDiagram
    participant U as User
    participant UI as Gradio
    participant APP as RAGService
    participant R as Router
    participant G as Generation
    participant RET as Retrieval Policy
    participant DB as ChromaDB
    participant LLM as Chat Model

    U->>UI: Ask question
    UI->>APP: run_query(question, selected_papers)

    alt no manual paper selection
        APP->>R: classify_query(...)
        R-->>APP: single-paper or comparison
    end

    APP->>G: answer_question(...) / compare_papers(...)
    G->>RET: retrieve evidence
    RET->>DB: similarity search + metadata filter
    DB-->>RET: relevant chunks
    RET-->>G: evidence documents
    G->>LLM: prompt + retrieved context
    LLM-->>G: grounded answer
    G-->>APP: answer + sources
    APP-->>UI: QueryResult
    UI-->>U: answer + source viewer
```

---

## Controlled Chunking Experiment

The project evaluates a concrete retrieval hypothesis:

> **Does preserving academic section boundaries improve retrieval compared with a standard recursive character splitter?**

Two strategies are available:

- **Naive:** LangChain `RecursiveCharacterTextSplitter`
- **Section-aware:** detects academic section boundaries first, then size-splits long sections

The section-aware implementation recognizes patterns such as numbered headings, Markdown headings, LaTeX sections, and named sections such as `Abstract`, `Conclusion`, and `References`.

Every chunk carries:

```text
paper_title
section
page_number
chunk_index
```

### Latest benchmark

Both strategies are evaluated against the same 30 annotated questions over the bundled DPR, RAG, and REALM papers.

| Metric | Naive | Section-aware | Δ |
|---|---:|---:|---:|
| Source-page Hit@K | 0.700 | 0.633 | -0.067 |
| Source-page Recall@K | 0.517 | 0.456 | -0.061 |
| Source-page Precision@K | 0.223 | 0.193 | -0.030 |
| Source-page F1@K | **0.299** | 0.260 | -0.039 |
| Source-paper Recall | 1.000 | 1.000 | +0.000 |
| Citation Presence | 1.000 | 1.000 | +0.000 |
| Citation Validity | 1.000 | 1.000 | +0.000 |

The current section-aware implementation **did not beat the baseline**. That result is intentionally documented rather than hidden.

Likely contributing factors include:

- heading-detection false positives in PDF-extracted text
- more short chunks competing for a fixed retrieval budget
- page-level scoring limitations for cross-page chunks
- a deliberately small three-paper benchmark

This experiment is useful because it turns a design assumption into something measurable.

---

## Evaluation

The evaluation runner tests the **same production retrieval policy** used by the application rather than duplicating retrieval constants inside the benchmark.

The benchmark contains:

| Question type | Count |
|---|---:|
| Factual | 10 |
| Reasoning | 10 |
| Comparison | 10 |

Metrics include:

- Source-page Hit@K
- Source-page Precision / Recall / F1@K
- Source-paper Recall
- Citation Presence
- Citation Validity

The benchmark evaluates retrieval and citation provenance, not semantic answer correctness.

Run the deterministic metric smoke test:

```bash
uv run python eval/evaluate.py --smoke-test
```

Rebuild both indexes and compare chunkers:

```bash
uv run python eval/evaluate.py --ingest --chunker both
```

See [`eval/results.md`](eval/results.md) for the committed benchmark output and interpretation.

---

## Tech Stack

| Area | Technology |
|---|---|
| Language | Python 3.13 |
| PDF extraction | PyMuPDF |
| Chunking | LangChain text splitters + custom section detection |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector store | ChromaDB |
| LLM orchestration | LangChain / LCEL |
| Model runtime | Ollama (local default), OpenAI (Docker image default) |
| HTTP API | FastAPI + uvicorn |
| UI (local) | Gradio Blocks |
| Container | Docker (multi-stage, CPU-only torch), Docker Compose |
| CI | GitHub Actions |
| Lint | Ruff |
| Package management | uv |
| Testing | pytest + pytest-mock + FastAPI TestClient |

---

## Project Structure

```text
research-paper-rag/
├── app.py                 # local Gradio demo
├── Dockerfile             # API image
├── compose.yaml
├── .github/workflows/ci.yml
├── pyproject.toml
├── README.md
│
├── src/
│   └── paper_qa/
│       ├── __init__.py
│       ├── api.py         # FastAPI app
│       ├── bootstrap.py
│       ├── ingest.py      # builds the Chroma index
│       │
│       ├── application/
│       │   └── rag_service.py
│       │
│       ├── config/
│       │   ├── model_config.py
│       │   └── settings.py
│       │
│       ├── generation/
│       │   ├── prompts.py
│       │   └── service.py
│       │
│       ├── infrastructure/
│       │   └── vectorstore.py
│       │
│       ├── ingestion/
│       │   ├── chunker.py
│       │   ├── loader.py
│       │   └── models.py
│       │
│       ├── retrieval/
│       │   └── service.py
│       │
│       └── routing/
│           └── router.py
│
├── eval/
│   ├── benchmark.json
│   ├── evaluate.py
│   └── results.md
│
├── papers/
│   ├── dpr_karpukhin_2020.pdf
│   ├── rag_lewis_2020.pdf
│   └── realm_guu_2020.pdf
│
└── tests/
    ├── test_api.py
    ├── test_app.py
    ├── test_chains.py
    ├── test_chunker.py
    ├── test_ingest.py
    ├── test_loader.py
    ├── test_rag_service.py
    ├── test_retrieval.py
    ├── test_router.py
    └── test_vectorstore.py
```

---

## Design Decisions

### Modular monolith instead of microservices

The workload does not justify distributed infrastructure. Keeping the system in one deployable Python application makes the architecture easier to understand, test, and run locally while still enforcing meaningful module boundaries.

### Dependency injection without a framework

`RAGService` receives plain Python callables for loading, chunking, persistence, routing, and generation. This gives the application layer testable dependency boundaries without introducing a DI container or unnecessary interface hierarchy.

### Separate retrieval policy from generation

Generation code should not decide how many candidates to retrieve or how the vector database is queried. Retrieval behavior lives behind a dedicated retrieval module so context budgeting, deduplication, or reranking can be added independently.

### Deterministic routing instead of LLM routing

The current router uses paper-name detection and comparison keywords. It is fast, free, deterministic, and easy to test. LLM calls are reserved for answer generation where they provide more value.

### Local-first model and storage, hosted model in the image

Running from source defaults to Ollama and persistent ChromaDB, so the complete pipeline can run locally without sending paper contents to a hosted model provider.

The Docker image sets `PAPER_QA_MODEL=openai:gpt-4.1-mini` instead. It targets a small CPU-only instance, which can serve MiniLM embeddings but cannot run a local LLM at usable latency. The generation layer stays provider-agnostic through LangChain's chat-model initialization, so switching is configuration only.

### API refuses to start without its key; 503 versus 401

The FastAPI lifespan hook raises if `PAPER_QA_API_KEY` is unset or empty, so a misconfigured deployment fails at startup instead of serving an open `/query`. The per-request check keeps a second guard: if the key is missing at request time it returns `503` (a server configuration problem), while a missing or wrong client key returns `401` (a client problem). Keeping them distinct means a client is never told to fix a key when the server is at fault.

### Constant-time key comparison

The `X-API-Key` header is compared with `secrets.compare_digest`, so response timing does not reveal how many leading characters of a guess were correct.

### Generic 502 on query failures

Any exception from routing, retrieval or the model provider is logged server-side with its traceback and returned as a fixed `502` message. Provider error text can include account details or request internals, so it never reaches the client.

### Warm-up in the lifespan hook

Startup loads the embedding model and opens Chroma before the server accepts traffic. This removes a slow first request and avoids two concurrent first requests both initializing the unlocked lazy singletons in `vectorstore.py`.

### Index baked into the image

The builder stage runs `paper_qa.ingest` over `papers/` with the naive chunker (the benchmark winner) and downloads the embedding model into the image. At runtime the Hub is forced offline and the API is read-only, so there is no ingest endpoint, no volume and no startup dependency on Hugging Face. The trade-off is that changing the corpus means rebuilding the image.

### A single uvicorn worker

Each uvicorn worker is a separate process with its own copy of the embedding model, so extra workers multiply memory on a small instance. The `/query` handler is synchronous, so FastAPI runs it in its thread pool and blocking embedding and LLM calls do not stall the event loop.

### `/health` never touches Chroma

`GET /health` returns a constant without calling Chroma, the embedding model or the LLM. It reports process liveness for the Docker `HEALTHCHECK`, so a slow or failing model provider does not mark the container unhealthy. Readiness of Chroma and the model is established once by the warm-up instead.

### Measure experiments instead of assuming they help

The section-aware chunker remains in the project even though it currently loses to the naive baseline. Keeping the benchmark, result, and analysis demonstrates evidence-driven iteration rather than selecting architecture based only on intuition.

---

## Setup

### Prerequisites

- Python 3.13+
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) when using the default local model

### Install

```bash
git clone https://github.com/ronketer/research-paper-rag.git
cd research-paper-rag

uv sync
```

Create local configuration:

```bash
cp .env.example .env
```

On PowerShell:

```powershell
Copy-Item .env.example .env
```

### Default local model

`.env`:

```dotenv
PAPER_QA_MODEL=ollama:qwen3:4b
```

Install the model:

```bash
ollama pull qwen3:4b
```

Run the application:

```bash
uv run python app.py
```

Then open:

```text
http://localhost:7860
```

Optional temporary Gradio share link:

```bash
uv run python app.py --share
```

### Hosted model

Set `PAPER_QA_MODEL` using LangChain's `provider:model` format and provide the provider's normal credentials.

Example:

```dotenv
PAPER_QA_MODEL=openai:gpt-4.1-mini
OPENAI_API_KEY=your-key
```

The UI intentionally does not expose a model picker. Model choice is deployment configuration, not per-question application state.

---

## HTTP API

The API is read-only: it answers questions over the papers indexed at build time.

| Route | Auth | Purpose |
|---|---|---|
| `GET /health` | none | Liveness. Never touches Chroma or the models. |
| `POST /query` | `X-API-Key` header | Single-paper Q&A, two-paper comparison, or automatic routing. |

Configuration (environment variables):

| Variable | Required | Meaning |
|---|---|---|
| `PAPER_QA_API_KEY` | yes | Shared secret for `/query`. The API refuses to start without it. |
| `OPENAI_API_KEY` | yes, for answers | Read by `langchain-openai`. |
| `PAPER_QA_MODEL` | no | `provider:model`. The image defaults to `openai:gpt-4.1-mini`. |
| `PAPER_QA_CHROMA_DIR` | no | Chroma directory. The image uses `/app/data/chroma_db`. |
| `PAPER_QA_MODEL_CACHE_DIR` | no | Embedding model cache. The image uses `/app/data/models`. |

Run it locally without Docker (builds the index first):

```bash
uv run python -m paper_qa.ingest --papers-dir papers --chunker naive --reset
PAPER_QA_API_KEY=dev uv run uvicorn paper_qa.api:app --port 8000
```

Example request:

```bash
curl -s http://localhost:8000/query \
  -H "X-API-Key: $PAPER_QA_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"question": "Why are in-batch negatives efficient for training DPR?", "papers": []}'
```

`papers` takes zero titles (automatic routing), one (single-paper Q&A) or two (comparison). The response contains `answer`, `sources` (paper, page, section, text) and `source_heading`. Errors: `401` bad key, `422` invalid input, `502` model or retrieval failure (details are logged server-side only).

Interactive docs are served at `/docs`.

---

## Run with Docker Compose

The image bakes in the naive-chunker index over `papers/` and the embedding model, installs CPU-only torch, excludes Gradio, runs as a non-root user, and has a `HEALTHCHECK`.

```bash
cp .env.example .env     # set PAPER_QA_API_KEY, OPENAI_API_KEY, PAPER_QA_MODEL=openai:...
docker compose up -d --build
docker compose ps        # STATUS should become "(healthy)"
curl http://localhost:8000/health
```

Measured locally: image about 2.7 GB, about 470 MiB RAM after warm-up, ready in under 10 seconds.

---

## Deploying to AWS EC2

Notes for a single small instance. These are documented steps only: they are not automated, and the API has not been deployed with them yet.

1. **Instance:** 2 GB RAM or more (for example `t3.small`), 20 GB or more of disk, a recent Amazon Linux or Ubuntu image.
2. **Security group:** allow SSH (22) from your IP only, and the API port (8000, or 80/443 behind a reverse proxy).
3. **Swap:** add 1 to 2 GB of swap so a memory spike during build or warm-up doesn't trigger the OOM killer.
4. **Docker:** install Docker Engine and the Compose plugin.
5. **Code and secrets:** clone the repo, create `.env` next to `compose.yaml` with `chmod 600 .env`. Never commit it or bake it into the image.
6. **Run:** `docker compose up -d --build`, then `curl localhost:8000/health`.
   Building on a 2 GB instance is slow. An alternative is to build locally and copy the image with `docker save research-paper-rag-api:latest | ssh <host> docker load`, then `docker compose up -d --no-build`.
7. **Updates:** `git pull && docker compose up -d --build`.

Each `/query` calls a paid model, so keep the API key secret and consider rate limiting before sharing the URL publicly.

---

## CI

GitHub Actions (`.github/workflows/ci.yml`) runs on every push and pull request:

1. `uv sync --locked`, `ruff check .` and `pytest` (no secrets; all LLM calls are mocked and the Hugging Face Hub is forced offline).
2. `docker compose config` and a `docker build` of the API image (no push).

---

## Tests

Run:

```bash
uv run ruff check .
uv run pytest -q
```

Current suite:

```text
84 passed
```

Coverage is split by architectural responsibility:

| Test module | Responsibility |
|---|---|
| `test_api.py` | HTTP API: auth, validation, error handling, health |
| `test_app.py` | Gradio presentation handlers |
| `test_ingest.py` | index build script |
| `test_rag_service.py` | application orchestration and dependency injection |
| `test_loader.py` | PDF extraction |
| `test_chunker.py` | chunking and section detection |
| `test_router.py` | query classification |
| `test_retrieval.py` | retrieval policy |
| `test_chains.py` | generation behavior with mocked retrieval/LLM |
| `test_vectorstore.py` | Chroma persistence and filtering |

Also verify the installable package:

```bash
uv build
```

---

## Current Limitations / Next Iterations

The current system deliberately keeps several areas simple:

- retrieval uses fixed top-K similarity search
- no reranker yet
- no explicit context budget or duplicate-chunk removal yet
- routing is deterministic rather than semantic
- conversational memory is not implemented
- the benchmark covers three papers and 30 questions

Planned retrieval work is driven by benchmark evidence:

```text
retrieve candidates
        ↓
deduplicate
        ↓
apply context budget
        ↓
rerank
        ↓
generation
```

---

## License

MIT
