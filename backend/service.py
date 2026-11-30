"""
Core Legal RAG Application Service Layer.

Decouples business orchestration from HTTP transport (FastAPI) so the same
pipeline is directly testable and reusable across CLI, API, and evaluation runners.
"""

import json
import os
import re
import time
from typing import Any, Dict, Generator, List, Optional

from config import BASE_PDF_DIR
from generator import Generator as AnswerGenerator
from guarded_hyde import GuardedHyDERetriever
from indexing import HybridIndexer
from injection import Ingestion
from langfuse_tracer import tracer
from llm_client import LLMRouter
from query_condenser import condense_query
from reranker import DocumentReranker
from retriever import HybridRetriever
from self_rag import SelfRAGEngine, generate_legal_memo_markdown


def _sse_event(event_name: str, payload: Dict[str, Any]) -> str:
    """Formats a Server-Sent Event frame."""
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


class LegalRAGService:
    """Coordinates Retrieval, Direct PDF Lookup, Guarded HyDE, Generation, and SQLite Storage."""

    def __init__(
        self,
        indexer: Optional[HybridIndexer] = None,
        retriever: Optional[HybridRetriever] = None,
        reranker: Optional[DocumentReranker] = None,
        llm_router: Optional[LLMRouter] = None,
        ingestor: Optional[Ingestion] = None,
        pdf_dir: str = BASE_PDF_DIR,
    ):
        self.pdf_dir = pdf_dir
        os.makedirs(self.pdf_dir, exist_ok=True)

        self.ingestor = ingestor or Ingestion()
        self.indexer = indexer or HybridIndexer()
        self.retriever = retriever or HybridRetriever(self.indexer)
        self.reranker = reranker or DocumentReranker()
        self.llm_router = llm_router or LLMRouter()
        self.generator = AnswerGenerator(llm_router=self.llm_router)
        self.self_rag = SelfRAGEngine(llm_router=self.llm_router)
        self.pipeline = GuardedHyDERetriever(
            retriever=self.retriever,
            reranker=self.reranker,
            concept_generator=self.llm_router.as_concept_generator(),
            min_relevance_threshold=0.0,
            self_rag_engine=self.self_rag,
        )

    def startup_load(self) -> None:
        """Loads BM25 snapshot, fast dense vector cache, and pre-warms encoder & reranker models."""
        loaded = self.indexer.load_indexes()
        if not loaded:
            print("Info: No existing BM25 snapshot found. Run build_unified_index.py or upload PDFs.", flush=True)
        try:
            t_warm = time.perf_counter()
            _ = self.indexer.dense_encoder
            _ = self.reranker.reranker
            print(f"Embedding & Reranker models pre-warmed in {time.perf_counter() - t_warm:.2f}s.", flush=True)
        except Exception as exc:
            print(f"Warning: Could not pre-warm ML models at startup ({exc}).", flush=True)

    # -----------------------------------------------------------------
    # DOCUMENT MANAGEMENT & DIRECT HEADER LOOKUP
    # -----------------------------------------------------------------
    def list_documents(self, doc_type: Optional[str] = None) -> List[Dict[str, Any]]:
        docs = self.indexer.db.list_documents(doc_type=doc_type)
        for d in docs:
            fn = str(d.get("file_name") or "")
            raw_path = d.get("file_path")
            candidate = os.path.abspath(os.path.join(self.pdf_dir, os.path.basename(fn))) if fn else ""
            has_physical_pdf = bool(
                fn.lower().endswith(".pdf")
                and ((raw_path and os.path.isfile(raw_path)) or (candidate and os.path.isfile(candidate)))
            )
            d["has_pdf"] = has_physical_pdf
            d["pdf_url"] = self.retriever.build_pdf_url(d["doc_id"], 1)
        return docs

    def search_documents(self, query: str, limit: int = 8) -> List[Dict[str, Any]]:
        return self.retriever.resolve_document_or_header(query=query, limit=limit, min_score=0.50)

    def _generate_virtual_pdf(self, doc: Dict[str, Any]) -> Optional[str]:
        """
        Generates and caches a clean, paginated PDF using PyMuPDF (`fitz`) for documents
        that originated from pre-chunked Qdrant collections (`law_Notes_local`) or
        Supreme Court judgment datasets (`SC_Case_*`) where no physical PDF existed on disk.
        """
        try:
            import fitz  # PyMuPDF
        except ImportError:
            return None

        gen_dir = os.path.abspath(os.path.join("data", "generated_pdfs"))
        os.makedirs(gen_dir, exist_ok=True)

        doc_id = doc["doc_id"]
        cached_pdf = os.path.join(gen_dir, f"{doc_id}.pdf")
        if os.path.isfile(cached_pdf) and os.path.getsize(cached_pdf) > 0:
            return cached_pdf

        sections = self.indexer.db.get_parent_chunks_by_doc(doc_id, limit=5000)
        if not sections:
            return None

        # Sort sections by start_page so #page=N jumps straight to the exact section!
        sections.sort(key=lambda s: int(s.get("start_page") or s.get("metadata", {}).get("page_number") or 1))

        pdf_doc = fitz.open()
        title = doc.get("display_name") or doc.get("act_name") or doc.get("file_name") or "Legal Document"
        court = doc.get("court") or "Indian Legal Corpus"
        year = doc.get("year") or "N/A"

        for idx, sec in enumerate(sections, start=1):
            page = pdf_doc.new_page(width=595, height=842)  # Standard A4
            sec_num = sec.get("section_number") or sec.get("metadata", {}).get("Section") or str(idx)
            topic = sec.get("topic") or sec.get("metadata", {}).get("Topic") or ""
            chapter = sec.get("chapter") or sec.get("metadata", {}).get("Chapter") or ""
            body_text = (sec.get("text") or "").strip()

            # Header banner
            header_rect = fitz.Rect(36, 28, 559, 86)
            page.draw_rect(header_rect, color=(0.18, 0.24, 0.35), fill=(0.94, 0.96, 0.99))
            header_text = (
                f"{title}\n"
                f"Chapter / Law: {chapter[:80]}   |   Section: {sec_num}   |   Court: {court} ({year})   |   Page {idx}"
            )
            page.insert_textbox(
                fitz.Rect(44, 34, 551, 82),
                header_text,
                fontsize=9.5,
                fontname="helv",
                color=(0.08, 0.14, 0.25),
            )

            if topic:
                page.insert_textbox(
                    fitz.Rect(36, 96, 559, 122),
                    f"Section {sec_num}: {topic}",
                    fontsize=11.5,
                    fontname="hebo",
                    color=(0.1, 0.1, 0.1),
                )
                body_top = 126
            else:
                body_top = 100

            # Body text box
            page.insert_textbox(
                fitz.Rect(36, body_top, 559, 806),
                body_text[:4500],
                fontsize=10.0,
                fontname="helv",
                color=(0.12, 0.12, 0.12),
            )

        pdf_doc.save(cached_pdf)
        pdf_doc.close()
        return cached_pdf

    def get_pdf_file_path(self, doc_id: str) -> Optional[str]:
        """Safely resolves the on-disk PDF path for a `doc_id` or filename, auto-generating a PDF for text-only docs."""
        doc = self.indexer.db.get_document_by_id(doc_id)
        if not doc:
            for d in self.indexer.db.list_documents():
                if d.get("file_name") == doc_id or d.get("doc_id") == doc_id:
                    doc = d
                    break

        if doc:
            raw_path = doc.get("file_path")
            if raw_path and os.path.isfile(raw_path):
                return os.path.abspath(raw_path)
            safe_name = os.path.basename(doc.get("file_name", ""))
            candidate = os.path.abspath(os.path.join(self.pdf_dir, safe_name))
            if os.path.isfile(candidate):
                return candidate
            # Auto-generate a real navigable PDF for Law Notes / Supreme Court text chunks
            generated = self._generate_virtual_pdf(doc)
            if generated:
                return generated

        safe_name = os.path.basename(doc_id)
        candidate = os.path.abspath(os.path.join(self.pdf_dir, safe_name))
        base_abs = os.path.abspath(self.pdf_dir)
        try:
            if os.path.commonpath([base_abs, candidate]) == base_abs and os.path.isfile(candidate):
                return candidate
        except Exception:
            pass
        return None

    def ingest_uploaded_pdf(self, file_name: str, file_bytes: bytes) -> Dict[str, Any]:
        """Saves an uploaded PDF to `law books/` and incrementally indexes it."""
        safe_name = os.path.basename(file_name)
        if not safe_name.lower().endswith(".pdf"):
            raise ValueError("Only PDF files are supported.")

        dest_path = os.path.join(self.pdf_dir, safe_name)
        with open(dest_path, "wb") as f:
            f.write(file_bytes)

        bundle = self.ingestor.parse_single_pdf(dest_path)
        summary = self.indexer.add_document_bundle(bundle)
        summary["pdf_url"] = self.retriever.build_pdf_url(summary["doc_id"], 1)
        summary["display_name"] = bundle["document"]["display_name"]
        summary["doc_type"] = bundle["document"]["doc_type"]
        summary["page_count"] = bundle["document"]["page_count"]
        return summary

    def delete_document(self, doc_id: str) -> bool:
        return self.indexer.delete_document(doc_id)

    # -----------------------------------------------------------------
    # CITATION FORMATTING & CHAT STREAMING
    # -----------------------------------------------------------------
    def _format_citations(self, docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        citations = []
        for doc in docs:
            meta = doc.get("metadata", {})
            doc_id = doc.get("doc_id") or meta.get("doc_id")
            start_page = meta.get("start_page") or meta.get("page_number") or 1
            sec_str = str(meta.get("Section") or "N/A")
            snippet = doc.get("matched_child_snippet") or doc.get("text", "")[:320]
            highlight_term = sec_str if sec_str != "N/A" else (meta.get("Topic") or "")
            citations.append({
                "parent_id": doc.get("id"),
                "doc_id": doc_id,
                "act": meta.get("display_name") or meta.get("Act_Name", "Legal Document"),
                "file_name": meta.get("File_Name", "N/A"),
                "chapter": meta.get("Chapter") or "N/A",
                "topic": meta.get("Topic") or "",
                "section": sec_str,
                "page": start_page,
                "end_page": meta.get("end_page") or start_page,
                "court": meta.get("Court") or "N/A",
                "year": meta.get("Year") or "N/A",
                "score": doc.get("score"),
                "snippet": snippet,
                "text": doc.get("text", ""),
                "pdf_url": doc.get("pdf_url") or (
                    self.retriever.build_pdf_url(doc_id, start_page, highlight=highlight_term) if doc_id else ""
                ),
            })
        return citations

    def stream_chat_turn(
        self,
        session_id: str,
        user_query: str,
        top_k: int = 10,
        top_n: int = 3,
        filters: Optional[Dict[str, Any]] = None,
    ) -> Generator[str, None, None]:
        """
        Executes a full RAG turn and yields SSE events:
        - `metadata`: matched PDFs, citations, applied hard filters, condensed query
        - `token`: streamed answer chunks (Groq -> Ollama fallback)
        - `done`: provider metadata, citation grounding audit, and trace URL
        """
        db = self.indexer.db
        session = db.get_session(session_id)
        if not session:
            session = db.create_session("New Legal Consultation")
            session_id = session["session_id"]

        history = session.get("messages", [])
        db.add_message(session_id=session_id, role="user", content=user_query)

        if session.get("title") in ["New Legal Consultation", "Welcome Consultation"]:
            db.update_session_title(session_id, user_query)

        t0 = time.perf_counter()
        # 1. Multi-turn query condensation
        search_query = condense_query(user_query, history[-4:], llm_router=self.llm_router)
        t_condense = time.perf_counter() - t0
        filters = filters or {}

        with tracer.trace_turn(query=user_query, session_id=session_id, filters=filters) as root_span:
            # 2. Direct Doc Lookup + Hard-Filtered Guarded HyDE + Reranking
            t1 = time.perf_counter()
            try:
                result = self.pipeline.search_and_verify(
                    query=search_query,
                    top_k=top_k,
                    top_n=top_n,
                    source_filter=filters.get("source_filter", "all"),
                    act_filter=filters.get("act_filter"),
                    court_filter=filters.get("court_filter"),
                    year_filter=filters.get("year_filter"),
                    section_filter=filters.get("section_filter"),
                    doc_ids=filters.get("doc_ids"),
                )
            except Exception as exc:
                import traceback
                traceback.print_exc()
                yield _sse_event("error", {"error": f"Retrieval pipeline failed: {exc}"})
                return
            t_retrieve = time.perf_counter() - t1
            print(
                f"[TIMING] condense={t_condense:.2f}s | retrieve+rerank={t_retrieve:.2f}s | hyde={result.get('used_hyde', False)}",
                flush=True,
            )
            matched_docs = result.get("matched_docs", [])
            reranked_docs = result.get("documents", [])
            citations = self._format_citations(reranked_docs)
            self_rag_retrieval = result.get("self_rag", {})

            tracer.trace_retriever(search_query, reranked_docs, result.get("applied_filters"))
            tracer.trace_reranker(search_query, reranked_docs)

            yield _sse_event(
                "metadata",
                {
                    "session_id": session_id,
                    "condensed_query": search_query if search_query != user_query else None,
                    "mode": result.get("mode"),
                    "denied": result.get("denied", False),
                    "used_hyde": result.get("used_hyde", False),
                    "applied_filters": result.get("applied_filters", {}),
                    "matched_docs": matched_docs,
                    "citations": citations,
                    "self_rag": self_rag_retrieval,
                },
            )

            # 3. Direct Document Lookup fast-path (when no extra substantive question or no LLM needed)
            if result.get("denied"):
                denial_msg = result.get("answer") or "I could not find relevant legal provisions in the database."
                if root_span:
                    root_span.update(output=denial_msg)
                yield _sse_event("token", {"token": denial_msg})
                denial_self_rag = {
                    **self_rag_retrieval,
                    "issup_token": "[ISSUP: Fully Supported (Safe Abstention)]",
                    "isuse_token": "[ISUSE: 5/5]",
                    "support_score": 1.0,
                    "grounded": True,
                    "cited_sections": [],
                    "verified_sections": [],
                    "unverified_sections": [],
                    "self_corrected": False,
                }
                db.add_message(
                    session_id=session_id,
                    role="assistant",
                    content=denial_msg,
                    citations=[],
                    matched_docs=matched_docs,
                    provider="denial_gate",
                    trace_url=tracer.get_current_trace_url(),
                    self_rag=denial_self_rag,
                )
                yield _sse_event(
                    "done",
                    {
                        "provider": "denial_gate",
                        "model": "cross-encoder-gate",
                        "fallback_triggered": False,
                        "citation_audit": {"grounded": True, "cited_sections": [], "unverified_sections": []},
                        "self_rag": denial_self_rag,
                        "trace_url": tracer.get_current_trace_url(),
                    },
                )
                return

            # 4. If user only typed a document name / header (e.g., "Mh-02 online src")
            if result.get("mode") == "direct_document_lookup" and not reranked_docs:
                top_doc = matched_docs[0]
                direct_msg = (
                    f"Found matching PDF in database: **{top_doc['display_name']}** "
                    f"(`{top_doc['file_name']}`, Page {top_doc.get('matched_page', 1)}). "
                    "Click the document card to open the PDF directly in the side viewer."
                )
                yield _sse_event("token", {"token": direct_msg})
                direct_self_rag = {
                    **self_rag_retrieval,
                    "issup_token": "[ISSUP: Fully Supported]",
                    "isuse_token": "[ISUSE: 5/5]",
                    "support_score": 1.0,
                    "grounded": True,
                    "cited_sections": [],
                    "verified_sections": [],
                    "unverified_sections": [],
                    "self_corrected": False,
                }
                db.add_message(
                    session_id=session_id,
                    role="assistant",
                    content=direct_msg,
                    citations=[],
                    matched_docs=matched_docs,
                    provider="direct_lookup",
                    trace_url=tracer.get_current_trace_url(),
                    self_rag=direct_self_rag,
                )
                yield _sse_event(
                    "done",
                    {
                        "provider": "direct_lookup",
                        "model": "sqlite-header-resolver",
                        "fallback_triggered": False,
                        "citation_audit": {"grounded": True, "cited_sections": [], "unverified_sections": []},
                        "self_rag": direct_self_rag,
                        "trace_url": tracer.get_current_trace_url(),
                    },
                )
                return

            # 5. Grounded Answer Generation (Groq -> Ollama Fallback)
            context_str = self.generator.format_context(reranked_docs)
            messages = self.generator.build_prompt(
                context=context_str,
                user_query=user_query,
                matched_docs=matched_docs,
            )

            full_answer_parts: List[str] = []
            provider_meta: Dict[str, Any] = {"provider": "groq", "model": "", "fallback_triggered": False}

            t2 = time.perf_counter()
            try:
                token_gen, provider_meta = self.generator.stream_answer(messages)
                observed_gen = tracer.trace_streaming_generation(
                    stream_generator=token_gen,
                    system_prompt=messages[0]["content"],
                    user_query=user_query,
                    model=provider_meta.get("model", "groq"),
                    provider=provider_meta.get("provider", "groq"),
                )
                for tok in observed_gen:
                    full_answer_parts.append(tok)
                    yield _sse_event("token", {"token": tok})
            except Exception as exc:
                fallback_err = (
                    "Matched source documents are attached above, but live LLM generation failed "
                    f"({exc}). Please inspect the verified PDF citations in the side panel."
                )
                full_answer_parts = [fallback_err]
                provider_meta = {
                    "provider": "retrieval_only",
                    "model": "none",
                    "fallback_triggered": True,
                    "fallback_reason": str(exc),
                }
                yield _sse_event("token", {"token": fallback_err})
            t_gen = time.perf_counter() - t2

            full_answer = "".join(full_answer_parts)

            # 6. Self-RAG Gate 3 & 4: [ISSUP] Grounding Audit, [ISUSE] & Self-Correction Loop
            t3 = time.perf_counter()
            support_audit = self.self_rag.evaluate_support_and_utility(full_answer, reranked_docs)
            if support_audit.get("needs_correction"):
                corrected_answer, support_audit = self.self_rag.self_correct_answer(
                    user_query=user_query,
                    draft_answer=full_answer,
                    retrieved_chunks=reranked_docs,
                    support_audit=support_audit,
                    formatted_context=context_str,
                )
                if support_audit.get("self_corrected") and corrected_answer != full_answer:
                    full_answer = corrected_answer
                    correction_notice = (
                        "\n\n---\n*🧠 **Self-RAG Self-Correction Applied:** Unverified statutory reference(s) "
                        "removed; response constrained strictly to retrieved Bare Act clauses.*"
                    )
                    yield _sse_event("token", {"token": correction_notice})
            t_self_rag = time.perf_counter() - t3
            print(
                f"[TIMING] llm_gen={t_gen:.2f}s (provider={provider_meta.get('provider')}, "
                f"model={provider_meta.get('model')}, fallback={provider_meta.get('fallback_triggered')}) "
                f"| self_rag={t_self_rag:.2f}s | total={time.perf_counter() - t0:.2f}s",
                flush=True,
            )

            citation_audit = self.generator.verify_citations_against_context(full_answer, reranked_docs)
            self_rag_report = {
                **self_rag_retrieval,
                **support_audit,
            }
            trace_url = tracer.get_current_trace_url()

            if root_span:
                root_span.update(
                    output=full_answer,
                    metadata={
                        "provider": provider_meta.get("provider"),
                        "fallback_triggered": provider_meta.get("fallback_triggered"),
                        "citation_grounded": citation_audit["grounded"],
                        "self_rag_issup": self_rag_report.get("issup_token"),
                        "self_rag_rewrite": self_rag_report.get("rewrite_triggered"),
                    },
                )

            db.add_message(
                session_id=session_id,
                role="assistant",
                content=full_answer,
                citations=citations,
                matched_docs=matched_docs,
                provider=provider_meta.get("provider"),
                trace_url=trace_url,
                self_rag=self_rag_report,
            )

            yield _sse_event(
                "done",
                {
                    "provider": provider_meta.get("provider"),
                    "model": provider_meta.get("model"),
                    "fallback_triggered": provider_meta.get("fallback_triggered", False),
                    "fallback_reason": provider_meta.get("fallback_reason"),
                    "citation_audit": citation_audit,
                    "self_rag": self_rag_report,
                    "trace_url": trace_url,
                },
            )

    def export_session_memo(self, session_id: str) -> Optional[str]:
        """Generates a formal Legal Research Memorandum (.md) for a persisted session."""
        session = self.indexer.db.get_session(session_id)
        if not session:
            return None
        return generate_legal_memo_markdown(session)

    def export_session_memo_pdf(self, session_id: str) -> Optional[bytes]:
        """Compiles the session's Legal Research Memorandum into an Official A4 PDF (Feature #6)."""
        from contract_auditor import compile_markdown_memo_to_pdf_bytes

        session = self.indexer.db.get_session(session_id)
        if not session:
            return None
        memo_md = generate_legal_memo_markdown(session)
        return compile_markdown_memo_to_pdf_bytes(memo_md, session_title=session.get("title", "Legal Consultation"))

    def get_highlighted_pdf_bytes(
        self,
        pdf_path: str,
        page_number: Optional[int] = None,
        highlight_query: Optional[str] = None,
    ) -> Optional[bytes]:
        """
        Feature #2: Dynamically highlights the matched statutory section heading and clauses
        in translucent yellow on the target PDF page using PyMuPDF (`fitz`).
        """
        if not highlight_query or not str(highlight_query).strip():
            return None
        try:
            import fitz

            term = str(highlight_query).strip()
            doc = fitz.open(pdf_path)
            total_pages = len(doc)
            if total_pages == 0:
                doc.close()
                return None

            # Target page (1-indexed -> 0-indexed) plus immediate neighbor pages in case section spans/offsets
            target_idx = max(0, min(total_pages - 1, (int(page_number) - 1) if page_number else 0))
            pages_to_scan = [target_idx]
            if target_idx + 1 < total_pages:
                pages_to_scan.append(target_idx + 1)
            if target_idx - 1 >= 0:
                pages_to_scan.append(target_idx - 1)

            # Build candidate search phrases (handle "31", "31(1)", "Section 31", "31. Title...", or text phrases)
            sec_match = re.match(
                r"^(?:sections?|secs?\.?|articles?|arts?\.?)?\s*(\d+[A-Za-z]?)\b",
                term,
                re.IGNORECASE,
            )
            candidates = []
            is_section_term = False
            if sec_match:
                num = sec_match.group(1)
                is_section_term = True
                candidates.extend([f"{num}.", f"Section {num}", f"SECTION {num}", f"Article {num}", f"({num})"])
            # Also include raw contiguous phrases (never drop short words like "to"/"of")
            clean_phrase = re.sub(r"\s+", " ", term).strip()
            if clean_phrase and clean_phrase not in candidates:
                candidates.append(clean_phrase[:60])
                raw_words = clean_phrase.split()
                if len(raw_words) >= 4:
                    candidates.append(" ".join(raw_words[:5]))
                if len(raw_words) >= 3:
                    candidates.append(" ".join(raw_words[:3]))

            hits_applied = 0
            for p_idx in pages_to_scan:
                page = doc[p_idx]
                page_words = None
                for cand in candidates:
                    rects = page.search_for(cand)
                    if not rects:
                        continue
                    for r in rects[:6]:
                        hl_rect = fitz.Rect(r)
                        if is_section_term and len(cand) <= 14:
                            # Expand section-number match (e.g. "31.") across its full heading line
                            if page_words is None:
                                page_words = page.get_text("words")
                            mid_y = (r.y0 + r.y1) * 0.5
                            tol = max(6.0, (r.y1 - r.y0) * 0.65)
                            for w in page_words:
                                if abs(((w[1] + w[3]) * 0.5) - mid_y) <= tol and w[0] >= r.x0 - 4:
                                    hl_rect |= fitz.Rect(w[:4])
                        # Draw direct translucent yellow overlay (100% visible in Chrome/Edge/Firefox PDF viewers)
                        page.draw_rect(
                            hl_rect,
                            color=None,
                            fill=(1.0, 0.92, 0.15),
                            fill_opacity=0.38,
                            overlay=True,
                        )
                        try:
                            annot = page.add_highlight_annot(hl_rect)
                            annot.set_colors(stroke=(1.0, 0.92, 0.23))
                            annot.update()
                        except Exception:
                            pass
                        hits_applied += 1
                    if hits_applied > 0:
                        break
                if hits_applied > 0:
                    break

            print(
                f"[PDF-HL] file={os.path.basename(pdf_path)} page={page_number} term={term!r} hits={hits_applied}",
                flush=True,
            )

            if hits_applied == 0:
                doc.close()
                return None

            pdf_bytes = doc.tobytes()
            doc.close()
            return pdf_bytes
        except Exception as exc:
            print(f"PDF highlight warning ({exc}); serving original PDF.", flush=True)
            return None

    def audit_contract(
        self,
        document_name: str,
        raw_text: Optional[str] = None,
        pdf_bytes: Optional[bytes] = None,
        max_clauses: int = 8,
    ) -> Dict[str, Any]:
        """Feature #3: Runs the Contract & Document Statutory Risk Auditor."""
        from contract_auditor import ContractRiskAuditor, SAMPLE_INDIAN_AGREEMENT_TEXT

        auditor = ContractRiskAuditor(
            retriever=self.retriever,
            reranker=self.reranker,
            llm_router=self.llm_router,
        )
        if pdf_bytes:
            text_to_audit = auditor.extract_text_from_pdf_bytes(pdf_bytes)
        elif raw_text and raw_text.strip():
            text_to_audit = raw_text.strip()
        else:
            text_to_audit = SAMPLE_INDIAN_AGREEMENT_TEXT
            document_name = document_name or "Sample Indian Employment & Non-Compete Agreement"

        return auditor.audit_document(
            document_name=document_name,
            raw_text=text_to_audit,
            max_clauses=max_clauses,
        )

    def transcribe_audio(self, file_name: str, audio_bytes: bytes) -> Dict[str, Any]:
        """
        Feature #7: Transcribes spoken Hindi, Hinglish, or English legal queries
        using Groq's `whisper-large-v3-turbo` speech-to-text model.
        """
        groq_client = self.llm_router._get_groq_client()
        if not groq_client:
            raise RuntimeError("GROQ_API_KEY is not configured for voice transcription.")

        safe_fn = file_name if file_name and "." in file_name else "voice_query.wav"
        transcription = groq_client.audio.transcriptions.create(
            file=(safe_fn, audio_bytes),
            model="whisper-large-v3-turbo",
            prompt="Indian legal consultation query in English, Hindi, or Hinglish regarding IPC, BNS, IT Act, Arbitration, Contract Act, Supreme Court, Section, Dhara.",
            response_format="json",
            temperature=0.0,
        )
        text = getattr(transcription, "text", None) or (
            transcription.get("text") if isinstance(transcription, dict) else str(transcription)
        )
        return {"text": (text or "").strip(), "model": "whisper-large-v3-turbo"}

