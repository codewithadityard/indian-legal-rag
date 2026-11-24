"""
Core Legal RAG Application Service Layer.

Decouples business orchestration from HTTP transport (FastAPI) so the same
pipeline is directly testable and reusable across CLI, API, and evaluation runners.
"""

import json
import os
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
        """Loads BM25 snapshot and ensures SQLite/Qdrant indexes are ready."""
        loaded = self.indexer.load_indexes()
        if not loaded:
            print("Info: No existing BM25 snapshot found. Run build_unified_index.py or upload PDFs.")

    # -----------------------------------------------------------------
    # DOCUMENT MANAGEMENT & DIRECT HEADER LOOKUP
    # -----------------------------------------------------------------
    def list_documents(self, doc_type: Optional[str] = None) -> List[Dict[str, Any]]:
        docs = self.indexer.db.list_documents(doc_type=doc_type)
        for d in docs:
            has_pdf = bool(self.get_pdf_file_path(d["doc_id"]))
            d["has_pdf"] = has_pdf
            d["pdf_url"] = self.retriever.build_pdf_url(d["doc_id"], 1) if has_pdf else None
        return docs

    def search_documents(self, query: str, limit: int = 8) -> List[Dict[str, Any]]:
        return self.retriever.resolve_document_or_header(query=query, limit=limit, min_score=0.50)

    def get_pdf_file_path(self, doc_id: str) -> Optional[str]:
        """Safely resolves the on-disk PDF path for a `doc_id` or filename without path traversal."""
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
            citations.append({
                "parent_id": doc.get("id"),
                "doc_id": doc_id,
                "act": meta.get("display_name") or meta.get("Act_Name", "Legal Document"),
                "file_name": meta.get("File_Name", "N/A"),
                "chapter": meta.get("Chapter") or "N/A",
                "topic": meta.get("Topic") or "",
                "section": meta.get("Section") or "N/A",
                "page": start_page,
                "end_page": meta.get("end_page") or start_page,
                "court": meta.get("Court") or "N/A",
                "year": meta.get("Year") or "N/A",
                "score": doc.get("score"),
                "snippet": doc.get("matched_child_snippet") or doc.get("text", "")[:320],
                "text": doc.get("text", ""),
                "pdf_url": doc.get("pdf_url") or (self.retriever.build_pdf_url(doc_id, start_page) if doc_id else ""),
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

        # 1. Multi-turn query condensation
        search_query = condense_query(user_query, history[-4:], llm_router=self.llm_router)
        filters = filters or {}

        with tracer.trace_turn(query=user_query, session_id=session_id, filters=filters) as root_span:
            # 2. Direct Doc Lookup + Hard-Filtered Guarded HyDE + Reranking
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

            full_answer = "".join(full_answer_parts)

            # 6. Self-RAG Gate 3 & 4: [ISSUP] Grounding Audit, [ISUSE] & Self-Correction Loop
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
