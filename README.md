# TEVEL Agents

**Offline-first, multi-agent knowledge system.** Runs entirely on your machine using a local LLM.

## Quick Start

```bash
cd "lean3 project/tevel_agents"

# 1. Create virtual env (Python 3.11+)
python -m venv .venv && source .venv/bin/activate    # macOS/Linux
# .venv\Scripts\activate                              # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure (copy and edit env vars)
cp .env.example .env
# Edit .env: set TEVEL_LLM_PROVIDER=ollama, TEVEL_LLM_MODEL=llama3.1 (or your model)

# 4. Ensure Ollama is running
ollama serve &
ollama pull llama3.1   # or whichever model you configured

# 5. Start the API
uvicorn apps.api.main:app --reload --host 127.0.0.1 --port 8000

# 6. Open the UI
open http://localhost:8000
```

---

## CLI

```bash
# Install the CLI entrypoint
pip install -e .

# Ingest a document
tevel ingest path/to/paper.pdf
tevel ingest path/to/notes.txt

# Ask a question
tevel ask "What percentage did Akkermansia muciniphila decrease in elderly participants?"

# System status
tevel status

# Reindex an existing document (after model updates)
tevel reindex <doc_id>
```

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/ingest/file` | Upload a `.txt` or `.pdf` file |
| `POST` | `/api/ingest/text` | Ingest raw text `{"text":"..."}` |
| `POST` | `/api/query/ask` | Ask a question `{"query":"..."}` |
| `GET` | `/api/status/` | System stats (docs, entities, claims, vectors) |
| `GET` | `/api/status/documents` | List all ingested documents |
| `GET` | `/api/status/runs/{run_id}` | Get run trace |
| `GET` | `/docs` | Interactive Swagger UI |

---

## Architecture: 10 Agents

```
INPUT (file/text)
     │
     ▼
1  ConductorAgent          Orchestrates pipeline, retries, trace
2  IngestionAgent          sha256 dedup, pdf/txt parsing, provenance
3  NormalizationChunkingAgent  Clean text, sliding-window chunks (512 chars, 64 overlap)
4  EntitySchemaExtractorAgent  LLM → entity mentions with chunk-relative offsets
5  CanonicalizationDedupAgent  LLM → merge duplicates with justification
6  RelationEventBuilderAgent   LLM → typed relations + events with evidence pointers
7  ClaimsEvidenceIndexerAgent  LLM → verifiable claims with mandatory evidence
     │
     ▼ (query time)
8  RetrievalGroundingAgent  BM25 + ChromaDB vector, hybrid fusion → EvidenceBundle
9  AnalystSynthesisAgent    LLM → answer from EvidenceBundle ONLY (fail-closed)
10 QAVerifierAgent          Validates citations, evidence coverage, contradictions
```

### Anti-Hallucination Guarantees

- **Fail-closed**: if `EvidenceBundle` is empty → `insufficient_data=true`, no answer generated
- **Citation enforcement**: every claim tagged `[C#]` citing a real chunk; QAVerifier checks all `chunk_id` values
- **Schema validation**: every LLM output is validated against a JSONSchema; up to 2 fix-retries before raising error
- **Evidence pointers**: every entity mention, relation, event, and claim stores `doc_id + chunk_id + start/end_offset + snippet`

---

## LLM Configuration

| Env Var | Default | Description |
|---------|---------|-------------|
| `TEVEL_LLM_PROVIDER` | `ollama` | `ollama` or `openai_compat` |
| `TEVEL_LLM_MODEL` | `llama3.1` | Model name |
| `TEVEL_LLM_BASE_URL` | `http://localhost:11434` | LLM endpoint |
| `TEVEL_LLM_TIMEOUT` | `300` | Request timeout (seconds) |
| `TEVEL_LLM_MAX_RETRIES` | `2` | JSON fix retries |

### Using llama.cpp server

```bash
# Start llama.cpp in OpenAI-compat mode
./server -m model.gguf --port 8080

# Configure TEVEL
TEVEL_LLM_PROVIDER=openai_compat
TEVEL_LLM_BASE_URL=http://localhost:8080
```

---

## Data Storage

```
tevel.db        SQLite database (9 tables)
chroma_store/   ChromaDB persistent vector store
```

### SQLite Tables

| Table | Description |
|-------|-------------|
| `documents` | Source provenance, sha256 dedup |
| `document_text` | Normalized full text |
| `chunks` | Fixed-size sliding window chunks with offsets |
| `entities` | Canonical entity registry |
| `entity_mentions` | Mentions with doc/chunk/offset evidence |
| `relations` | Typed entity-to-entity relations with evidence |
| `events` | Events with participants and time ranges |
| `claims` | Verifiable claims with polarity and evidence |
| `runs` | Pipeline run traces |

---

## Tests

```bash
# Unit tests (no LLM required)
pytest tests/test_models.py tests/test_integration.py -v

# LLM-dependent integration test (requires Ollama running)
TEVEL_SKIP_LLM_TESTS=0 pytest tests/test_integration.py::test_answer_query_no_hallucination -v
```

---

## Repository Structure

```
tevel_agents/
├── apps/
│   ├── api/
│   │   ├── main.py              FastAPI application
│   │   └── routers/
│   │       ├── ingest.py        POST /api/ingest/{file,text}
│   │       ├── query.py         POST /api/query/ask
│   │       └── status.py        GET  /api/status/...
│   └── ui/static/index.html     Single-file premium dark UI
├── tevel_core/
│   ├── config.py                Pydantic settings from env
│   ├── db/
│   │   ├── schema.py            SQLite DDL
│   │   └── models.py            Pydantic v2 data models
│   ├── llm/
│   │   ├── client.py            Base LLM client + JSON retry loop
│   │   ├── ollama.py            Ollama adapter
│   │   └── openai_compat.py     OpenAI-compat (llama.cpp etc.)
│   ├── storage/
│   │   ├── database.py          SQLite CRUD layer
│   │   └── vector_store.py      ChromaDB + TF-IDF fallback
│   ├── retrieval/
│   │   ├── bm25.py              BM25 lexical retrieval
│   │   └── hybrid.py            Hybrid BM25+vector fusion
│   ├── agents/                  All 10 agents
│   ├── orchestration/
│   │   └── pipelines.py         ingest_and_index, answer_query, reindex
│   └── prompts/                 Agent system prompts
├── scripts/cli.py               CLI (tevel ingest/ask/status/reindex)
├── tests/
│   ├── fixtures/sample.txt      Sample research corpus
│   ├── test_models.py           Unit tests
│   └── test_integration.py      Integration tests
├── requirements.txt
├── pyproject.toml
└── .env.example
```

---

## Notes

- **Offline-first**: ChromaDB and SQLite are fully local. No cloud calls.
- **Weak model support**: prompts are compact; LLM is always given a specific JSONSchema target.
- **TF-IDF fallback**: if ChromaDB is unavailable, vector retrieval falls back to TF-IDF cosine similarity.
- **PDF support**: uses `pypdf` — no external OCR services needed.
