from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4
import json

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse

from app.config import UPLOAD_DIR, MAX_UPLOAD_MB
from app.database import init_db, get_connection
from app.pdf import extract_pdf
from app.chunking import chunk_pages
from app.embeddings import encode_texts, encode_query
from app.vector_store import VectorStore
from app.schemas import QueryRequest, QueryResponse, Source
from app.llm import generate_answer

vector_store = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global vector_store
    init_db()
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    vector_store = VectorStore()
    yield

app = FastAPI(
    title="Document RAG API",
    description="Multi-PDF semantic search and grounded question answering.",
    version="1.0.0",
    lifespan=lifespan,
)

@app.get("/health")
def health():
    return {"status": "ok", "index_loaded": vector_store is not None}

@app.post("/documents", status_code=201)
async def upload_document(file: UploadFile = File(...)):
    if not file.filename or Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(400, "Only PDF files are supported.")

    content = await file.read()
    if not content:
        raise HTTPException(400, "The uploaded file is empty.")
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"PDF exceeds the {MAX_UPLOAD_MB} MB limit.")

    document_id = str(uuid4())
    stored_path = UPLOAD_DIR / f"{document_id}.pdf"
    stored_path.write_bytes(content)

    try:
        pages, page_count = extract_pdf(stored_path)
        if not pages:
            raise HTTPException(
                422,
                "No selectable text was found. Scanned PDFs need OCR, which is not included.",
            )
        chunks = chunk_pages(pages)
        if not chunks:
            raise HTTPException(422, "No text chunks could be created.")

        vectors = encode_texts([chunk["text"] for chunk in chunks])

        with get_connection() as conn:
            conn.execute(
                """INSERT INTO documents
                   (id, filename, stored_path, page_count, chunk_count)
                   VALUES (?, ?, ?, ?, ?)""",
                (document_id, file.filename, str(stored_path), page_count, len(chunks)),
            )
            conn.executemany(
                """INSERT INTO chunks
                   (document_id, page_number, chunk_index, text, embedding)
                   VALUES (?, ?, ?, ?, ?)""",
                [
                    (
                        document_id,
                        chunk["page_number"],
                        index,
                        chunk["text"],
                        vectors[index].tobytes(),
                    )
                    for index, chunk in enumerate(chunks)
                ],
            )

        vector_store.rebuild()
        return {
            "document_id": document_id,
            "filename": file.filename,
            "page_count": page_count,
            "chunk_count": len(chunks),
            "status": "indexed",
        }
    except HTTPException:
        stored_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        stored_path.unlink(missing_ok=True)
        raise HTTPException(500, f"Document ingestion failed: {exc}") from exc

@app.get("/documents")
def list_documents():
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT id, filename, page_count, chunk_count, created_at
               FROM documents ORDER BY created_at DESC"""
        ).fetchall()
    return [dict(row) for row in rows]

@app.delete("/documents/{document_id}")
def delete_document(document_id: str):
    with get_connection() as conn:
        row = conn.execute(
            "SELECT stored_path FROM documents WHERE id = ?", (document_id,)
        ).fetchone()
        if row is None:
            raise HTTPException(404, "Document not found.")
        conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        # Foreign-key cascade removes associated chunks.
        stored_path = row["stored_path"]

    Path(stored_path).unlink(missing_ok=True)
    vector_store.rebuild()
    return {"document_id": document_id, "status": "deleted"}

@app.post("/query", response_model=QueryResponse)
def query_documents(request: QueryRequest):
    with get_connection() as conn:
        if request.document_id:
            doc = conn.execute(
                "SELECT id FROM documents WHERE id = ?", (request.document_id,)
            ).fetchone()
            if doc is None:
                raise HTTPException(404, "Document not found.")
            allowed_ids = [request.document_id]
        else:
            allowed_ids = None

    query_vector = encode_query(request.question)
    matches = vector_store.search(query_vector, request.top_k, allowed_ids)
    if not matches:
        raise HTTPException(404, "No indexed passages found. Upload a PDF first.")

    chunk_ids = [item[0] for item in matches]
    placeholders = ",".join("?" for _ in chunk_ids)
    with get_connection() as conn:
        rows = conn.execute(
            f"""SELECT c.id, c.document_id, c.page_number, c.text, d.filename
                FROM chunks c JOIN documents d ON d.id = c.document_id
                WHERE c.id IN ({placeholders})""",
            chunk_ids,
        ).fetchall()

    row_map = {int(row["id"]): dict(row) for row in rows}
    sources = []
    for chunk_id, score in matches:
        row = row_map.get(chunk_id)
        if row:
            sources.append({
                "document_id": row["document_id"],
                "filename": row["filename"],
                "page_number": row["page_number"],
                "chunk_id": chunk_id,
                "score": round(score, 4),
                "text": row["text"],
            })

    answer = None
    if request.generate_answer:
        try:
            answer = generate_answer(request.question, sources)
        except Exception as exc:
            raise HTTPException(502, f"LLM provider error: {exc}") from exc

    return QueryResponse(
        answer=answer,
        question=request.question,
        sources=[Source(**source) for source in sources],
    )
