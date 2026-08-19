# Research Paper RAG

A local-first **Retrieval-Augmented Generation (RAG)** application for asking questions across academic PDFs, comparing papers, and returning answers grounded in retrieved evidence with page-level citations.

The project is designed as a production-style modular Python application rather than a notebook demo: it includes an installable `src/` package, dependency-injected application services, persistent vector storage, deterministic routing, reproducible retrieval evaluation, and automated tests.

## Highlights

- **End-to-end RAG pipeline** — PDF ingestion → chunking → embeddings → ChromaDB retrieval → LLM generation
- **Single-paper Q&A and two-paper comparison** with source-page metadata
- **Modular application architecture** with a composition root and dependency-injected `RAGService`
- **Two chunking strategies** evaluated under the same controlled benchmark
- **Deterministic 30-question retrieval benchmark** requiring no API key or LLM judge
- **67 automated tests** across UI, application, ingestion, routing, retrieval, generation, and persistence
- **Local-first by default** with Ollama, while supporting hosted LangChain chat-model providers through configuration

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
    UI["Gradio UI<br/>app.py"]
    BOOT["Composition Root<br/>paper_qa/bootstrap.py"]
    APP["Application Service<br/>RAGService"]

    INGEST["Ingestion<br/>loader + chunker"]
    ROUTE["Routing<br/>deterministic classifier"]
    GEN["Generation<br/>LLM chains + prompts"]
    RET["Retrieval Policy<br/>question/comparison retrieval"]
    STORE["Infrastructure<br/>ChromaDB + embeddings"]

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
| Default model runtime | Ollama |
| UI | Gradio Blocks |
| Package management | uv |
| Testing | pytest + pytest-mock |

---

## Project Structure

```text
research-paper-rag/
├── app.py
├── pyproject.toml
├── README.md
│
├── src/
│   └── paper_qa/
│       ├── __init__.py
│       ├── bootstrap.py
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
    ├── test_app.py
    ├── test_chains.py
    ├── test_chunker.py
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

### Local-first model and storage

The default configuration uses Ollama and persistent ChromaDB so the complete pipeline can run locally without sending paper contents to a hosted model provider.

The generation layer remains provider-agnostic through LangChain's chat-model initialization, so a hosted provider can be configured without changing application logic.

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

## Tests

Run:

```bash
uv run pytest tests/ -v
```

Current suite:

```text
67 passed
```

Coverage is split by architectural responsibility:

| Test module | Responsibility |
|---|---|
| `test_app.py` | Gradio presentation handlers |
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
