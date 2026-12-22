# SovereignLex AI

Ask questions about EU and German data protection law and get answers that cite the page they came from. Documents, vectors and models stay on your machine: Qdrant runs in Docker and Ollama runs locally, with no hosted API.

The sources used during development are the GDPR, the EU AI Act and the German Federal Data Protection Act (BDSG), each in German and English. PDFs are not included in the repo; put your own in `data/raw/`.

## How it works

**Ingestion**

1. `pdfplumber` extracts the text and tables of each page.
2. LlamaIndex's semantic splitter cuts the text where the meaning changes, using `mxbai-embed-large` embeddings from Ollama.
3. Each chunk is stored in Qdrant with its file name and page number.

**Retrieval**

1. **Vector search** returns the 10 chunks closest to the question, optionally limited to chosen PDFs.
2. **Lexical scoring** gives each candidate a BM25-style keyword score.
3. **Cross-encoder reranking** (`ms-marco-MiniLM-L-6-v2`) reorders the candidates and keeps the best 3.
4. **LLM judge** (optional): a local Ollama model picks the final chunks from the reranked and keyword-scored candidates. If its output can't be parsed, the reranked chunks are used.
5. **Source balance**: when you filter by two or more PDFs, the final selection includes each of them where possible.

**Answering**

An Ollama model writes the answer only from the final chunks. Every bullet has to cite a chunk, and the sources list each chunk's file and page. If the chunks don't contain the answer, it says so. Answers are written in German, whatever the language of the question.

## Quick start

Requires Docker, [Ollama](https://ollama.com) and [uv](https://docs.astral.sh/uv/).

```bash
cp .env.example .env
docker compose up -d qdrant
uv sync --dev
./setup.sh --pull-model --pull-embed-model   # mistral and mxbai-embed-large

uv run python scripts/init_qdrant.py
uv run python scripts/ingest_pdf.py --directory data/raw --recursive
uv run streamlit run streamlit_app.py
```

To run Ollama in Docker instead of on the host: `docker compose --profile ollama up -d ollama`.

## Checking retrieval from the command line

`scripts/retrieval_debug.py` prints every stage with its scores, source file and page:

```bash
uv run python scripts/retrieval_debug.py \
  --query "Welche Aufgaben nennt Art. 57 DSGVO?" \
  --source CELEX_32016R0679_DE_TXT.pdf \
  --rerank-top-k 4 \
  --enable-llm-judge --judge-top-k 3
```

## Configuration

Settings are read from `.env` (see `.env.example`). The main ones:

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_MODEL` | `mistral` | Model that writes the answers |
| `OLLAMA_EMBED_MODEL` | `mxbai-embed-large` | Embeddings for chunking and search |
| `RETRIEVAL_SIMILARITY_TOP_K` | `10` | Candidates from vector search |
| `RETRIEVAL_RERANK_TOP_K` | `3` | Chunks kept after reranking |
| `RETRIEVAL_ENABLE_LLM_JUDGE` | `false` | Turn on the LLM judge |
| `RETRIEVAL_ENFORCE_SOURCE_BALANCE` | `true` | Balance chunks across filtered PDFs |

## Project layout

```text
src/sovereignlex/
├── config.py               # Settings from .env
├── qdrant_setup.py         # Collection creation
├── main.py                 # Streamlit app
├── ingestion/
│   ├── pdf_loader.py       # Text and table extraction per page
│   ├── semantic_chunking.py
│   └── pipeline.py         # Chunk, embed and upsert to Qdrant
└── retrieval/
    ├── similarity.py       # Vector search
    ├── lexical.py          # Keyword scoring
    ├── reranker.py         # Cross-encoder
    ├── judge.py            # Optional LLM judge
    ├── pipeline.py         # Runs the stages
    └── answering.py        # Grounded answer with citations
scripts/                    # init_qdrant, ingest_pdf, retrieval_debug
tests/                      # Unit tests (no services needed)
```

## Development

```bash
uv run pytest
uv run ruff check .
```

The tests mock Qdrant and Ollama, so they run without either service.
