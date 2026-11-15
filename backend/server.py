"""
FastAPI Production Backend for Indian Legal RAG Assistant.

Run locally with:
    uvicorn backend.server:app --reload --port 8000
"""

import json
import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend.schemas import ChatStreamRequest, CreateSessionRequest
from backend.service import LegalRAGService
from config import EVAL_REPORT_PATH, EVAL_SUITE_PATH, GROQ_MODEL, OLLAMA_MODEL
from langfuse_tracer import tracer


service = LegalRAGService()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    service.startup_load()
    yield


app = FastAPI(
    title="Indian Legal RAG API",
    description="Parent-Child Hybrid Legal RAG with Qdrant Hard Filtering, Groq->Ollama Fallback, and PDF Deep-Linking",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------
# HEALTH & DIAGNOSTICS
# ---------------------------------------------------------------------
@app.get("/api/health")
def health_check():
    stats = service.indexer.db.get_corpus_stats()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    groq_ready = bool(groq_key and groq_key != "your_groq_api_key_here")
    return {
        "status": "ok",
        "corpus": stats,
        "llm": {
            "primary_provider": "groq" if groq_ready else "ollama (groq key pending)",
            "groq_configured": groq_ready,
            "groq_model": GROQ_MODEL,
            "ollama_fallback_model": OLLAMA_MODEL,
        },
        "observability": {
            "langfuse_enabled": tracer.enabled,
        },
    }


# ---------------------------------------------------------------------
# DOCUMENTS, HEADER SEARCH & PDF STREAMING
# ---------------------------------------------------------------------
@app.get("/api/documents")
def get_documents(
    q: Optional[str] = Query(default=None, description="Search by document name, code, or PDF header"),
    doc_type: Optional[str] = Query(default=None, description="'statute', 'judgment', 'general', or 'all'"),
):
    if q and q.strip():
        matches = service.search_documents(q.strip(), limit=12)
        return {"query": q.strip(), "matches": matches, "documents": service.list_documents(doc_type)}
    return {"query": None, "matches": [], "documents": service.list_documents(doc_type)}


@app.post("/api/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")
    try:
        summary = service.ingest_uploaded_pdf(file.filename, file_bytes)
        return {"status": "indexed", "document": summary}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to ingest PDF: {exc}") from exc


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str):
    removed = service.delete_document(doc_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"status": "deleted", "doc_id": doc_id}


@app.get("/api/documents/{doc_id}/pdf")
def serve_pdf(doc_id: str):
    """Serves the raw PDF inline so browser & React viewer can deep-link to `#page=N`."""
    pdf_path = service.get_pdf_file_path(doc_id)
    if not pdf_path:
        raise HTTPException(status_code=404, detail="PDF file not found on server.")
    safe_name = os.path.basename(pdf_path)
    return FileResponse(
        path=pdf_path,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{safe_name}"'},
    )


@app.get("/api/documents/{doc_id}/sections")
def get_document_sections(doc_id: str, limit: int = Query(default=50, ge=1, le=200)):
    doc = service.indexer.db.get_document_by_id(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    sections = service.indexer.db.get_parent_chunks_by_doc(doc_id, limit=limit)
    return {"document": doc, "sections": sections}


# ---------------------------------------------------------------------
# CHAT SESSIONS (SQLITE PERSISTENCE)
# ---------------------------------------------------------------------
@app.get("/api/sessions")
def list_sessions():
    sessions = service.indexer.db.list_sessions()
    if not sessions:
        created = service.indexer.db.create_session("Welcome Consultation")
        sessions = [created]
    return {"sessions": sessions}


@app.post("/api/sessions")
def create_session(payload: CreateSessionRequest):
    session = service.indexer.db.create_session(title=payload.title)
    return {"session": session}


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str):
    session = service.indexer.db.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"session": session}


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str):
    deleted = service.indexer.db.delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found.")
    remaining = service.indexer.db.list_sessions()
    if not remaining:
        remaining = [service.indexer.db.create_session("New Consultation")]
    return {"status": "deleted", "next_session_id": remaining[0]["session_id"]}


# ---------------------------------------------------------------------
# STREAMING RAG CHAT (SSE)
# ---------------------------------------------------------------------
@app.post("/api/chat/stream")
def chat_stream(req: ChatStreamRequest):
    stream = service.stream_chat_turn(
        session_id=req.session_id,
        user_query=req.query.strip(),
        top_k=req.top_k,
        top_n=req.top_n,
        filters=req.filters.model_dump(),
    )
    return StreamingResponse(
        stream,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------
# EVALUATION REPORT & GOLDEN SUITE VIEWER
# ---------------------------------------------------------------------
@app.get("/api/evaluation/report")
def get_evaluation_report():
    report_md = ""
    if os.path.exists(EVAL_REPORT_PATH):
        with open(EVAL_REPORT_PATH, "r", encoding="utf-8") as f:
            report_md = f.read()

    suite = []
    if os.path.exists(EVAL_SUITE_PATH):
        with open(EVAL_SUITE_PATH, "r", encoding="utf-8") as f:
            suite = json.load(f)

    return {
        "report_markdown": report_md,
        "total_test_cases": len(suite),
        "test_cases": suite,
    }


# Serve built React static files when `frontend/dist` exists (production mode)
_FRONTEND_DIST = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend", "dist")
if os.path.isdir(_FRONTEND_DIST):
    app.mount("/", StaticFiles(directory=_FRONTEND_DIST, html=True), name="frontend")
