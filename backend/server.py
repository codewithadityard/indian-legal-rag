"""
FastAPI Production Backend for Indian Legal RAG Assistant.

Run locally with:
    uvicorn backend.server:app --reload --port 8000
"""

import json
import os
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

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
        "http://localhost:8501",
        "http://127.0.0.1:8501",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "*",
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
            "primary_provider": "groq" if groq_ready else "groq (key pending)",
            "groq_configured": groq_ready,
            "groq_model": GROQ_MODEL,
            "ollama_fallback_model": "disabled",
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
def serve_pdf(
    doc_id: str,
    highlight: Optional[str] = Query(default=None, description="Section number or text phrase to highlight in yellow"),
    page: Optional[int] = Query(default=None, description="Target 1-indexed page number for highlight"),
):
    """Serves the PDF inline (with optional dynamic yellow PyMuPDF highlighting) so browser can deep-link to `#page=N`."""
    from fastapi.responses import Response

    pdf_path = service.get_pdf_file_path(doc_id)
    if not pdf_path:
        raise HTTPException(status_code=404, detail="PDF file not found on server.")
    safe_name = os.path.basename(pdf_path)

    if highlight and highlight.strip():
        highlighted_bytes = service.get_highlighted_pdf_bytes(
            pdf_path=pdf_path,
            page_number=page,
            highlight_query=highlight.strip(),
        )
        if highlighted_bytes:
            return Response(
                content=highlighted_bytes,
                media_type="application/pdf",
                headers={
                    "Content-Disposition": f'inline; filename="{safe_name}"',
                    "Cache-Control": "no-store",
                },
            )

    return FileResponse(
        path=pdf_path,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'inline; filename="{safe_name}"',
            "Cache-Control": "no-store",
        },
    )


@app.get("/api/documents/{doc_id}/sections")
def get_document_sections(
    doc_id: str,
    q: Optional[str] = Query(default=None, description="Search sections by number, title, or keyword"),
    limit: int = Query(default=50, ge=1, le=200),
):
    doc = service.indexer.db.get_document_by_id(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    sections = service.indexer.db.get_parent_chunks_by_doc(doc_id, limit=limit, query=q)
    return {"document": doc, "sections": sections}


# ---------------------------------------------------------------------
# CHAT SESSIONS (SQLITE PERSISTENCE) & OFFICIAL PDF MEMO EXPORT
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


@app.get("/api/sessions/{session_id}/memo")
def export_session_memo(session_id: str):
    memo_md = service.export_session_memo(session_id)
    if memo_md is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"session_id": session_id, "memo_markdown": memo_md}


@app.get("/api/sessions/{session_id}/memo.pdf")
def export_session_memo_pdf(session_id: str):
    """Feature #6: Returns an Official A4 PDF Legal Research Memorandum for a session."""
    from fastapi.responses import Response

    pdf_bytes = service.export_session_memo_pdf(session_id)
    if pdf_bytes is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    safe_fn = f"Legal_Memo_{session_id}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{safe_fn}"'},
    )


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
# STREAMING RAG CHAT (SSE), VOICE TRANSCRIPTION & CONTRACT AUDITOR
# ---------------------------------------------------------------------
@app.post("/api/chat/transcribe")
async def transcribe_voice_query(file: UploadFile = File(...)):
    """Feature #7: Transcribes spoken Hindi, Hinglish, or English legal queries via Groq Whisper."""
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Audio recording is empty.")
    try:
        result = service.transcribe_audio(file.filename or "voice_query.wav", audio_bytes)
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Voice transcription failed: {exc}") from exc


@app.post("/api/contracts/audit")
async def audit_contract_document(
    file: Optional[UploadFile] = File(default=None),
    document_name: Optional[str] = Query(default="Uploaded Agreement"),
    raw_text: Optional[str] = Query(default=None),
    max_clauses: int = Query(default=8, ge=1, le=20),
):
    """Feature #3: Audits an uploaded contract PDF or text agreement against Indian Bare Acts."""
    try:
        pdf_bytes = None
        doc_title = document_name or "Uploaded Agreement"
        if file is not None:
            pdf_bytes = await file.read()
            if file.filename:
                doc_title = file.filename
        audit_res = service.audit_contract(
            document_name=doc_title,
            raw_text=raw_text,
            pdf_bytes=pdf_bytes,
            max_clauses=max_clauses,
        )
        return audit_res
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Contract audit failed: {exc}") from exc


@app.post("/api/contracts/audit/text")
def audit_contract_text(payload: Dict[str, Any]):
    """Feature #3: JSON endpoint to audit pasted or sample contract text against Indian Bare Acts."""
    try:
        doc_title = payload.get("document_name") or "Indian Contract Agreement"
        raw_text = payload.get("raw_text")
        max_clauses = int(payload.get("max_clauses", 8))
        return service.audit_contract(
            document_name=doc_title,
            raw_text=raw_text,
            pdf_bytes=None,
            max_clauses=max_clauses,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Contract audit failed: {exc}") from exc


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


@app.post("/api/evaluation/run")
def run_live_evaluation(payload: Dict[str, Any]):
    sample_size = int(payload.get("sample_size", 5))
    generate_answers = bool(payload.get("generate_answers", True))

    suite = []
    if os.path.exists(EVAL_SUITE_PATH):
        with open(EVAL_SUITE_PATH, "r", encoding="utf-8") as f:
            suite = json.load(f)

    if not suite:
        raise HTTPException(status_code=404, detail="Golden test suite not found.")

    from evaluator import LegalRAGEvaluator
    matcher = LegalRAGEvaluator(indexer=service.indexer)

    subset = suite[:sample_size]
    hits_3 = 0
    hits_5 = 0
    reciprocal_ranks = []
    faithfulness_list = []
    hallucination_count = 0
    results_list = []
    start_time = time.time()

    for idx, item in enumerate(subset):
        q = item["question"]
        exp_act = item.get("expected_act")
        exp_sec = item.get("expected_section")
        cat = item.get("category", "General")
        is_neg = "negative" in cat.lower()

        # Step 1: Hybrid Retrieval + Cross-Encoder Reranking
        raw_candidates = service.retriever.retrieve(q, top_k=5)
        reranked_docs = service.reranker.rerank(q, raw_candidates, top_k=3, preserve_rank_order=True) if raw_candidates else []

        # Step 2: Hit@3, Hit@5 & MRR Calculation via canonical statutory matcher
        found_rank = None
        for r_idx, doc in enumerate(reranked_docs, start=1):
            if matcher.is_match(doc, exp_act, exp_sec):
                found_rank = r_idx
                break

        found_in_top5 = found_rank is not None
        if not found_in_top5:
            for r_idx, doc in enumerate(raw_candidates[:5], start=1):
                if matcher.is_match(doc, exp_act, exp_sec):
                    found_in_top5 = True
                    if found_rank is None and r_idx > 3:
                        found_rank = r_idx
                    break

        if found_rank is not None and found_rank <= 3:
            hits_3 += 1
        if found_in_top5:
            hits_5 += 1

        rr = (1.0 / found_rank) if found_rank else 0.0
        reciprocal_ranks.append(rr)

        # Step 3: Optional LLM Generation & Grounding Audit
        gen_answer = "N/A (Generation disabled)"
        f_score = 1.0
        is_halluc = False
        f_reason = "Retrieval verified"

        if generate_answers:
            if not reranked_docs:
                gen_answer = "I could not find relevant legal provisions."
                f_score = 1.0 if is_neg else 0.2
                is_halluc = not is_neg
                f_reason = "Correct Denial" if is_neg else "Missing context"
            else:
                ctx_str = service.generator.format_context(reranked_docs)
                messages = service.generator.build_prompt(ctx_str, q)
                try:
                    llm_res = service.generator.generate_answer(messages, max_tokens=150)
                    gen_answer = llm_res.content
                except Exception as e:
                    gen_answer = f"Error generating answer: {e}"

                audit = service.generator.verify_citations_against_context(gen_answer, reranked_docs)
                f_score = 1.0 if audit["grounded"] else 0.5
                is_halluc = not audit["grounded"]
                f_reason = "Grounded in Law" if audit["grounded"] else f"Unverified citations: {audit.get('unverified_sections')}"

            faithfulness_list.append(f_score)
            if is_halluc:
                hallucination_count += 1

        results_list.append({
            "id": item["id"],
            "question": q,
            "category": cat,
            "expected_act": exp_act,
            "expected_section": exp_sec,
            "ground_truth": item.get("ground_truth"),
            "found_rank": found_rank,
            "generated_answer": gen_answer,
            "faithfulness_score": f_score,
            "is_hallucinated": is_halluc,
            "reason": f_reason,
            "reranked_docs": reranked_docs,
        })

    total = len(subset)
    elapsed_sec = time.time() - start_time
    metrics = {
        "total_evaluated": total,
        "hit_rate_at_3": round((hits_3 / total) * 100, 1) if total > 0 else 0.0,
        "hit_rate_at_5": round((hits_5 / total) * 100, 1) if total > 0 else 0.0,
        "mrr": round(sum(reciprocal_ranks) / total, 4) if total > 0 else 0.0,
        "avg_faithfulness": round((sum(faithfulness_list) / len(faithfulness_list)) * 100, 1) if faithfulness_list else 100.0,
        "grounded_ratio": round(((total - hallucination_count) / total) * 100, 1) if total > 0 else 100.0,
        "elapsed_sec": round(elapsed_sec, 2),
    }

    return {"metrics": metrics, "results": results_list}


# Serve built React static files when `frontend/dist` exists (production mode)
_FRONTEND_DIST = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend", "dist")
if os.path.isdir(_FRONTEND_DIST):
    app.mount("/", StaticFiles(directory=_FRONTEND_DIST, html=True), name="frontend")
