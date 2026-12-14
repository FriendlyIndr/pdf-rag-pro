# Document RAG API

A portfolio-grade, multi-PDF Retrieval-Augmented Generation backend built with
FastAPI, PyMuPDF, Sentence Transformers, FAISS, SQLite, and optional Groq.

## Features

- Upload and index multiple text-based PDFs.
- Extract text with page-level metadata.
- Split text into overlapping chunks without crossing page boundaries.
- Generate normalized embeddings with Sentence Transformers.
- Retrieve semantically similar chunks using FAISS inner-product search
  (equivalent to cosine similarity for normalized vectors).
- Persist document metadata, chunks, and embeddings in SQLite.
- Rebuild the FAISS index from SQLite on application startup.
- Query all documents or restrict retrieval to one document.
- Return source filename, page number, chunk ID, and similarity score.
- Optionally generate grounded answers using Groq.
- Delete documents and their indexed chunks.
- Automated tests for PDF extraction and chunking.

## Architecture

```text
                 POST /documents
                       |
                       v
                  FastAPI API
                       |
              +--------+---------+
              |                  |
              v                  v
          PyMuPDF          Text Chunking
                                 |
                                 v
                         Sentence Transformers
                                 |
                      +----------+----------+
                      |                     |
                      v                     v
                Embeddings             Chunk metadata
                      |                     |
                      +----------+----------+
                                 |
                                 v
                              SQLite
                                 |
                           Index rebuild
                                 |
                                 v
                               FAISS

                 POST /query
                       |
                       v
              Embed user question
                       |
                       v
                 FAISS search
                       |
                       v
               Retrieve top-k chunks
                       |
              +--------+---------+
              |                  |
              v                  v
          Source data       Optional Groq
              |                  |
              +--------+---------+
                       |
                       v
             Answer + page citations
```

## Requirements

- Python 3.10 or newer (Python 3.11 recommended).
- Internet access on first run to download the embedding model.
- Groq API key is optional. Without it, `/query` returns retrieved sources and `answer: null`.

## Local setup

Create and activate a virtual environment.

**Linux/macOS**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create your environment file:
```bash
cp .env.example .env
```
On Windows, use `Copy-Item .env.example .env`.

Add `GROQ_API_KEY` to `.env` if you want LLM-generated answers.

Start the API:
```bash
uvicorn app.main:app --reload
```

Open the interactive API documentation at `http://127.0.0.1:8000/docs`.

## API examples

### 1. Health check
```bash
curl http://127.0.0.1:8000/health
```

### 2. Upload a PDF
```bash
curl -X POST "http://127.0.0.1:8000/documents" \
  -F "file=@./sample.pdf"
```

The response includes a `document_id`. Save it for document-specific queries.

### 3. List indexed documents
```bash
curl http://127.0.0.1:8000/documents
```

### 4. Ask a question across all PDFs
```bash
curl -X POST "http://127.0.0.1:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question":"What are the main findings?","top_k":5}'
```

### 5. Query one PDF
```bash
curl -X POST "http://127.0.0.1:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question":"Summarize the methodology","document_id":"YOUR_DOCUMENT_ID","top_k":5}'
```

### 6. Retrieval only (no LLM)
```bash
curl -X POST "http://127.0.0.1:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question":"What is the conclusion?","generate_answer":false}'
```

### 7. Delete a document
```bash
curl -X DELETE "http://127.0.0.1:8000/documents/YOUR_DOCUMENT_ID"
```

## Run tests

```bash
pytest -q
```

The tests cover chunking/page metadata and extraction from a generated PDF.
They do not require the embedding model or Groq API.

## Docker

Create `.env` first (the file may contain an empty Groq key), then:

```bash
docker compose up --build
```

Data is persisted in the local `./data` directory.

## Design decisions

- **SQLite is the source of truth.** It stores metadata, chunk text, and embedding
  vectors. FAISS is an in-memory search index rebuilt from SQLite at startup.
  This keeps the starter understandable and makes index recovery straightforward.
- **Normalized vectors + inner product.** Embeddings are normalized before storage,
  so FAISS inner product ranking is equivalent to cosine similarity ranking.
- **Page-aware chunking.** Chunks retain their source page, allowing the API to return
  evidence locations.
- **Optional generation.** Retrieval is independent of the LLM provider. The API can
  still demonstrate semantic retrieval without a Groq key.

## Known limitations / production hardening

- Scanned PDFs require OCR; this project currently extracts selectable text only.
- The embedding model is loaded in-process and may require several GB of RAM during
  first download/model initialization depending on the environment.
- The FAISS index is rebuilt at startup; this is appropriate for a small portfolio
  dataset, not a large multi-million-chunk corpus.
- SQLite is suitable for a single-process demo. Multi-worker deployments need a
  coordinated database and index strategy.
- Add authentication, rate limiting, file malware scanning, stricter PDF validation,
  request-size limits at the reverse proxy, and background ingestion before public deployment.
- For larger workloads, move ingestion to a job queue and use PostgreSQL plus a
  persistent vector database.

## Suggested next steps

1. Add integration tests for upload, query, and delete endpoints.
2. Add a lightweight frontend or Streamlit client.
3. Add OCR support for scanned documents.
4. Evaluate retrieval with a small question/ground-truth dataset and report Recall@k.
5. Add structured logging and ingestion status tracking.
