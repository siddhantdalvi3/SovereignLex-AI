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
3. **Cross-encoder reranking** (`BAAI/bge-reranker-v2-m3`, multilingual) reorders the candidates and keeps the best 3.
4. **LLM judge** (optional): a local Ollama model picks the final chunks from the reranked and keyword-scored candidates. If its output can't be parsed, the reranked chunks are used.
5. **Source balance**: when you filter by two or more PDFs, the final selection includes each of them where possible.

**Answering**

An Ollama model writes the answer only from the final chunks. The chunks are numbered, every bullet has to cite one, and the code appends the list of sources with file and page. If the chunks don't contain the answer, it says so. Answers are written in German, whatever the language of the question.

## Example

Question: *Within how many hours must a controller notify a personal data breach to the supervisory authority?*

Answer from `mistral` (7B) with the LLM judge on, unedited:

```markdown
### Antwort
- Der Controller muss der Überwachungsbehörde innerhalb von 72 Stunden nachdem er sich über den Datenschutzverletzung bewusst geworden ist, über die Datenschutzverletzung informieren. [1]
- Wenn eine Datenschutzverletzung einen erheblichen Risiko für die rechtlich geschützten Interessen von natürlichen Personen darstellt, muss der Controller der betroffenen Person über die Datenschutzverletzung ohne Verzögerung informieren. [2]
- Wenn es nicht möglich ist, die Information gleichzeitig zu geben, kann sie in Phasen ohne unzureichende Verzögerung bereitgestellt werden. [1]
- Der Controller muss jede Datenschutzverletzung dokumentieren, wobei die Dokumentation die Fakten zur Datenschutzverletzung, ihre Auswirkungen und die ergriffenen Maßnahmen umfasst, die die Überwachungsbehörde auf die Einhaltung dieses Artikels überprüfen können. [1]
- Wenn die Datenschutzverletzung einem hohen Risiko für die Rechte und Freiheiten von natürlichen Personen entspricht, muss der Controller der betroffenen Person über die Datenschutzverletzung ohne Verzögerung informieren. [3]

### Quellen
- [1] CELEX_32016R0679_EN_TXT.pdf, Seite 17
- [2] englisch_bdsg.pdf, Seite 35
- [3] CELEX_32016R0679_EN_TXT.pdf, Seite 52
```

Page 17 is GDPR recital 85 and page 52 is Article 33. A 7B model's German is stiff, but each statement can be checked against the cited page.

## Retrieval evaluation

`eval/questions.json` holds 20 questions: 8 on the GDPR, 7 on the AI Act and 3 on the BDSG in English, plus 2 in German. Each one lists the pages of the article or section that answers it. A question counts as answered when one of the top 3 chunks comes from one of those pages; for the GDPR and the AI Act the German and English PDFs share page numbers, so both count.

| Setup | Vector search | After reranking | After LLM judge |
|---|---:|---:|---:|
| `ms-marco-MiniLM-L-6-v2` reranker (English) | 17/20 | 14/20 | 14/20 |
| `bge-reranker-v2-m3` reranker (multilingual) | 17/20 | 17/20 | **18/20** |

The English reranker often prefers recitals, the explanatory preamble, over the article itself, and cannot read German questions. The multilingual one also answers 17, but not the same 17: it wins a German question on high-risk AI systems and loses one on the right to erasure, which the judge wins back. Two questions fail in every setup: AI Act Article 99 on fines, and a German question on the tasks of the supervisory authority that doesn't name the GDPR. Twenty questions are a small sample, so treat one question as a 5-point swing.

Run it yourself after ingesting the PDFs (results are written to `eval/`):

```bash
uv run python scripts/evaluate_retrieval.py --enable-llm-judge
uv run python scripts/evaluate_retrieval.py --reranker cross-encoder/ms-marco-MiniLM-L-6-v2
```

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
scripts/                    # init_qdrant, ingest_pdf, retrieval_debug, evaluate_retrieval
eval/                       # Evaluation questions and results
tests/                      # Unit tests (no services needed)
```

## Development

```bash
uv run pytest
uv run ruff check .
```

The tests mock Qdrant and Ollama, so they run without either service.
