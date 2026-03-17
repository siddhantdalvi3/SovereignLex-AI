# SovereignLex AI

SovereignLex AI is a local Retrieval-Augmented Generation (RAG) project for EU legal and compliance analysis.
The architecture is designed so that documents, vectors, and model inference stay inside a sovereign local environment.

## Phase 1 Scope

- Professional project scaffold for modular growth.
- Local infrastructure with Qdrant via Docker Compose and Ollama via host runtime or optional container profile.
- Python environment setup using uv (with requirements.txt compatibility).
- Minimal typed Streamlit app to validate local service connectivity.

## Phase 2 Scope

- PDF ingestion pipeline for text and table extraction.
- Semantic chunking with LlamaIndex SemanticSplitterNodeParser.
- Embedding generation via local Ollama embeddings model.
- Metadata-rich upsert to local Qdrant (source and page_number).

## Phase 3 Scope

- Staged retrieval with vector similarity search (Top-K).
- Lexical BM25-style scoring over retrieved candidates.
- Cross-encoder reranking for higher citation relevance.
- Optional local LLM judge stage (Ollama) for final chunk selection.
- Retrieval debug script for citation checks before UI integration.

## Folder Structure

```text
SovereignLex_AI/
├── data/
│   ├── raw/              # Original source documents (PDFs, legal texts)
│   ├── processed/        # Cleaned/chunked artifacts for indexing
│   └── uploads/          # User-uploaded files from the UI
├── src/
│   └── sovereignlex/
│       ├── __init__.py
│       ├── config.py     # Typed runtime settings and local path setup
│       ├── qdrant_setup.py
│       ├── main.py       # Streamlit entrypoint for service checks
│       ├── retrieval/
│       │   ├── models.py
│       │   ├── similarity.py
│       │   ├── reranker.py
│       │   └── pipeline.py
│       └── ingestion/
│           ├── models.py
│           ├── pdf_loader.py
│           ├── semantic_chunking.py
│           └── pipeline.py
├── tests/
│   └── test_config.py
├── notebooks/            # Optional exploratory experiments
├── scripts/
│   ├── init_qdrant.py    # Initializes the Qdrant collection
│   ├── ingest_pdf.py     # Ingest one or many PDFs into Qdrant
│   └── retrieval_debug.py # Print retrieved chunks + citation metadata
├── docker-compose.yml    # Local Qdrant service + optional Ollama profile
├── Dockerfile            # Container image for Streamlit app
├── pyproject.toml        # uv-first project metadata and dependencies
├── requirements.txt      # pip-compatible dependency snapshot
├── setup.sh              # Fast local bootstrap script
└── .env.example          # Environment variable template
```

## Quick Start

### 1) Copy environment template

```bash
cp .env.example .env
```

### 2) Start local vector DB

```bash
docker compose up -d qdrant
```

If you prefer containerized Ollama instead of your host installation:

```bash
docker compose --profile ollama up -d ollama
```

### 3) Install dependencies with uv

```bash
uv sync --dev
```

### 4) Pull default local model (optional but recommended)

```bash
OLLAMA_MODEL=mistral ./setup.sh --pull-model
```

### 5) Pull local embedding model for semantic chunking

```bash
./setup.sh --pull-embed-model
```

### 6) Initialize the Qdrant collection

```bash
uv run python scripts/init_qdrant.py
```

### 7) Ingest PDF files (Phase 2)

```bash
uv run python scripts/ingest_pdf.py --file data/raw/your_document.pdf
uv run python scripts/ingest_pdf.py --directory data/raw --recursive
```

### 8) Launch Streamlit app

```bash
uv run streamlit run src/sovereignlex/main.py
```

The app now includes a Phase 3 Retrieval Workbench section where you can run
similarity retrieval (Top-K), lexical scoring, cross-encoder reranking, and an
optional LLM judge stage while inspecting citation metadata before generation.

### 9) Run retrieval debug (Phase 3)

```bash
uv run python scripts/retrieval_debug.py \
	--query "What are obligations for high-risk AI systems?" \
	--similarity-top-k 10 \
	--lexical-top-k 5 \
	--rerank-top-k 3
```

To enable local Stage 3 LLM judging:

```bash
uv run python scripts/retrieval_debug.py \
	--query "Welche Aufgaben nennt Art. 57 DSGVO?" \
	--source CELEX_32016R0679_DE_TXT.pdf \
	--similarity-top-k 12 \
	--lexical-top-k 6 \
	--rerank-top-k 4 \
	--enable-llm-judge \
	--judge-top-k 3
```

To restrict retrieval to one source PDF (recommended for citation checks):

```bash
uv run python scripts/retrieval_debug.py \
	--query "What tasks are listed in Regulation (EU)?" \
	--source englisch_bdsg.pdf \
	--similarity-top-k 10 \
	--rerank-top-k 3
```

## One-Command Bootstrap Options

```bash
./setup.sh --start-services
./setup.sh --start-services --with-ollama-container
./setup.sh --pull-model
./setup.sh --pull-embed-model
```

You can combine flags as needed.

## Sovereignty Notes

- Qdrant runs locally in Docker.
- Ollama runs locally on the host by default (or in Docker if profile-enabled).
- No cloud vector DB or hosted LLM endpoint is configured by default.
- Data directories are local and excluded from version control.

## Phase 2 Metadata Contract

Each semantic chunk is indexed with metadata keys used for later citation support:

- source
- source_path
- page_number
- chunking_strategy

## Phase 3 Retrieval Outputs

The retrieval debug script prints:

- Stage 1 similarity candidates with source and page_number
- Stage 1b lexical selection with lexical scores
- Stage 2 reranked selection with cross-encoder scores
- Stage 3 LLM judge selection when enabled
- Final selection used for answer generation

The Streamlit Retrieval Workbench also supports optional source filters so you
can force retrieval from selected PDFs (for example, `englisch_bdsg.pdf`).

## Delivery Cadence Plan

For a transparent recurring micro-update workflow and March retrospective
summary, see:

- docs/transparent-delivery-plan-2026.md
- docs/weekly-update-template.md
