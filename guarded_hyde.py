"""
Production Guarded HyDE, Direct Document Lookup, and Confidence Denial Gate.

1. Checks for Direct Document/Header Matches (e.g. 'Mh-02 online src') and applies
   automatic hard filtering when appropriate.
2. Bypasses HyDE on exact statutory citations to guarantee zero legal drift.
3. Generates concept-only legal expansion for layperson queries using an optional
   LLM callable (Groq -> Ollama in Phase 4) and fuses via Qdrant hard-filtered search.
4. Evaluates Cross-Encoder confidence: refuses out-of-domain queries without hallucinating.
"""

import re
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from self_rag import SelfRAGEngine


class GuardedHyDERetriever:
    """Orchestrates Document Lookup, Guarded HyDE, Hard Filtering, Reranking, Self-RAG [ISREL], and Denial Gate."""

    def __init__(
        self,
        retriever,
        reranker,
        concept_generator: Optional[Callable[[str, str], str]] = None,
        min_relevance_threshold: float = 0.0,
        self_rag_engine: Optional[SelfRAGEngine] = None,
    ):
        self.retriever = retriever
        self.reranker = reranker
        self.indexer = retriever.indexer
        self.concept_generator = concept_generator
        self.min_relevance_threshold = min_relevance_threshold
        self.self_rag = self_rag_engine or SelfRAGEngine()

        self.citation_pattern = re.compile(
            r"(?:sections?|secs?\.?|u/s|articles?|arts?\.?|order\s+\w+\s+rule)\s*\d+[A-Z]?",
            re.IGNORECASE,
        )
        self.act_pattern = re.compile(
            r"\b(?:it act|ipc|bns|crpc|bnss|cpc|constitution|arbitration|marriage|pocso|contract|companies|consumer)\b",
            re.IGNORECASE,
        )

    def has_exact_citation(self, query: str) -> bool:
        """Checks if the query already targets an exact statutory section or known Act."""
        return bool(self.citation_pattern.search(query) or self.act_pattern.search(query))

    def generate_hypothetical_legal_concepts(self, layperson_query: str) -> str:
        """
        Generates formal Indian legal concepts for a layperson dispute.
        Falls back safely to the original query if no LLM generator is configured or available.
        """
        if self.concept_generator is None:
            return layperson_query

        system_instruction = (
            "You are an Indian Legal Conceptual Expert. "
            "Given a factual dispute or query, list formal Indian legal concepts, "
            "doctrines, and statutory terminology governing this subject matter.\n"
            "CRITICAL RULES:\n"
            "1. DO NOT invent or cite section numbers or penalty durations.\n"
            "2. Reply in 2-3 concise sentences of formal legal terminology."
        )
        user_prompt = f"Factual Query: {layperson_query}\nApplicable Legal Concepts:"
        try:
            text = (self.concept_generator(system_instruction, user_prompt) or "").strip()
            return text if len(text) > 5 else layperson_query
        except Exception as exc:
            print(f" -> HyDE concept expansion skipped ({exc}); using original query.")
            return layperson_query

    def retrieve_with_guarded_hyde(
        self,
        query: str,
        top_k: int = 10,
        source_filter: str = "all",
        act_filter: Optional[str] = None,
        court_filter: Optional[str] = None,
        year_filter: Optional[Union[str, int]] = None,
        section_filter: Optional[str] = None,
        doc_ids: Optional[List[str]] = None,
    ) -> Tuple[List[Dict[str, Any]], bool]:
        """Executes hard-filtered retrieval with Guarded HyDE expansion for layperson queries."""
        # Path A: Original query hybrid retrieval (always anchored with hard filters)
        docs_original = self.retriever.retrieve(
            query=query,
            top_k=top_k,
            source_filter=source_filter,
            act_filter=act_filter,
            court_filter=court_filter,
            year_filter=year_filter,
            section_filter=section_filter,
            doc_ids=doc_ids,
        )

        # Bypass HyDE if exact citation exists or no concept generator is attached
        if self.has_exact_citation(query) or self.concept_generator is None:
            return docs_original, False

        # Path B: Concept-expanded Qdrant search under the EXACT SAME hard filters
        hyde_text = self.generate_hypothetical_legal_concepts(query)
        if not hyde_text or hyde_text == query:
            return docs_original, False

        allowed_doc_ids = self.retriever.resolve_allowed_doc_ids(
            source_filter=source_filter,
            act_filter=act_filter,
            court_filter=court_filter,
            year_filter=year_filter,
            doc_ids=doc_ids,
        )
        if allowed_doc_ids is not None and len(allowed_doc_ids) == 0:
            return docs_original, False

        qdrant_filter = self.retriever._build_qdrant_filter(
            allowed_doc_ids=allowed_doc_ids,
            source_filter=source_filter,
            section_filter=section_filter,
            court_filter=court_filter,
            year_filter=year_filter,
        )
        hyde_vec = self.retriever.dense_encoder.encode(
            [hyde_text], normalize_embeddings=True, convert_to_numpy=True
        )[0].tolist()
        hyde_child_hits = self.retriever._search_qdrant(
            query_vector=hyde_vec,
            limit=max(top_k * 2, 20),
            qdrant_filter=qdrant_filter,
        )

        # Hydrate HyDE parents and merge without duplicates
        hyde_pids = []
        matched_child_by_pid = {}
        for hit in hyde_child_hits:
            pid = hit.get("parent_id")
            if pid and pid not in matched_child_by_pid:
                hyde_pids.append(pid)
                matched_child_by_pid[pid] = hit

        hyde_parents_map = self.indexer.db.get_parent_chunks_by_ids(hyde_pids)
        combined: Dict[str, Dict[str, Any]] = {}
        for doc in docs_original:
            combined[doc["id"]] = doc

        for pid in hyde_pids:
            if pid not in combined and pid in hyde_parents_map:
                pdoc = dict(hyde_parents_map[pid])
                meta = dict(pdoc.get("metadata", {}))
                did = pdoc.get("doc_id") or meta.get("doc_id")
                start_page = meta.get("start_page") or meta.get("page_number") or 1
                meta["pdf_url"] = self.retriever.build_pdf_url(did, start_page) if did else ""
                pdoc["metadata"] = meta
                pdoc["pdf_url"] = meta["pdf_url"]
                pdoc["matched_child_snippet"] = matched_child_by_pid[pid].get("raw_text", "")
                pdoc["matched_child_type"] = matched_child_by_pid[pid].get("child_type", "clause")
                combined[pid] = pdoc

        return list(combined.values())[:top_k], True

    def search_and_verify(
        self,
        query: str,
        top_k: int = 10,
        top_n: int = 3,
        source_filter: str = "all",
        act_filter: Optional[str] = None,
        court_filter: Optional[str] = None,
        year_filter: Optional[Union[str, int]] = None,
        section_filter: Optional[str] = None,
        doc_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Unified search pipeline:
        1. Resolves direct document/header matches & infers automatic hard filters.
        2. Runs hard-filtered Guarded HyDE retrieval.
        3. Re-ranks with Cross-Encoder & enforces Confidence Denial Gate.
        """
        routing = self.retriever.infer_auto_hard_filters(
            query=query,
            explicit_doc_ids=doc_ids,
            explicit_act_filter=act_filter,
            explicit_source_filter=source_filter,
        )
        matched_docs = routing["matched_docs"]
        effective_doc_ids = doc_ids if doc_ids is not None else routing["auto_doc_ids"]
        is_direct_lookup = routing["is_direct_doc_request"]

        applied_filters = {
            "source_filter": source_filter,
            "act_filter": act_filter,
            "court_filter": court_filter,
            "year_filter": year_filter,
            "section_filter": section_filter,
            "doc_ids": effective_doc_ids,
            "auto_hard_filtered": bool(doc_ids is None and routing["auto_doc_ids"]),
        }

        candidate_docs, used_hyde = self.retrieve_with_guarded_hyde(
            query=query,
            top_k=top_k,
            source_filter=source_filter,
            act_filter=act_filter,
            court_filter=court_filter,
            year_filter=year_filter,
            section_filter=section_filter,
            doc_ids=effective_doc_ids,
        )

        # If user asked directly for a document name or header (e.g., 'Mh-02 online src'),
        # surface the verified PDF deep-link immediately even if vector score is low.
        if is_direct_lookup and matched_docs:
            reranked_docs = self.reranker.rerank(query, candidate_docs, top_k=top_n) if candidate_docs else []
            top_s = float(reranked_docs[0]["score"]) if reranked_docs else float(matched_docs[0]["match_score"])
            return {
                "denied": False,
                "mode": "direct_document_lookup",
                "used_hyde": False,
                "top_score": top_s,
                "matched_docs": matched_docs,
                "documents": reranked_docs,
                "applied_filters": applied_filters,
                "self_rag": {
                    "retrieve_token": "[Retrieve: Direct_PDF]",
                    "isrel_token": "[ISREL: Relevant]",
                    "initial_top_score": round(top_s, 4),
                    "final_top_score": round(top_s, 4),
                    "rewrite_triggered": False,
                    "rewritten_query": None,
                    "relevance_reason": "Direct document or header match resolved from SQLite registry.",
                },
            }

        if not candidate_docs:
            return {
                "denied": True,
                "mode": "denial_gate",
                "reason": "EMPTY_RETRIEVAL",
                "top_score": None,
                "matched_docs": matched_docs,
                "applied_filters": applied_filters,
                "answer": "I could not find any matching documents or statutory provisions in the database for your filter criteria.",
                "documents": [],
                "self_rag": {
                    "retrieve_token": "[Retrieve: Yes]",
                    "isrel_token": "[ISREL: Irrelevant]",
                    "initial_top_score": None,
                    "final_top_score": None,
                    "rewrite_triggered": False,
                    "rewritten_query": None,
                    "relevance_reason": "No candidate chunks returned under active filters.",
                },
            }

        reranked_docs = self.reranker.rerank(
            query=query,
            documents=candidate_docs,
            top_k=top_n,
            preserve_rank_order=True,
        )

        # Self-RAG Gate 2 ([ISREL]): Critique passage relevance & run Corrective Query Rewrite if weak
        def _second_pass_retrieve_and_rerank(rewritten_q: str) -> List[Dict[str, Any]]:
            retry_candidates = self.retriever.retrieve(
                query=rewritten_q,
                top_k=top_k,
                source_filter=source_filter,
                act_filter=act_filter,
                court_filter=court_filter,
                year_filter=year_filter,
                section_filter=section_filter,
                doc_ids=effective_doc_ids,
            )
            if not retry_candidates:
                return []
            return self.reranker.rerank(
                query=query,
                documents=retry_candidates,
                top_k=top_n,
                preserve_rank_order=True,
            )

        reranked_docs, self_rag_meta = self.self_rag.retrieve_with_self_reflection(
            query=query,
            initial_docs=reranked_docs,
            retrieve_and_rerank_fn=_second_pass_retrieve_and_rerank,
            top_n=top_n,
            is_direct_lookup=is_direct_lookup,
            matched_docs=matched_docs,
        )
        top_score = float(reranked_docs[0]["score"]) if reranked_docs else -10.0

        if top_score < self.min_relevance_threshold and not matched_docs:
            self_rag_meta["isrel_token"] = "[ISREL: Irrelevant]"
            return {
                "denied": True,
                "mode": "denial_gate",
                "reason": "LOW_CONFIDENCE_THRESHOLD",
                "top_score": top_score,
                "matched_docs": [],
                "applied_filters": applied_filters,
                "answer": (
                    "I could not find sufficiently relevant statutory provisions in the indexed corpus. "
                    "Please specify the Act name, Section number, or document title."
                ),
                "documents": [],
                "self_rag": self_rag_meta,
            }

        return {
            "denied": False,
            "mode": "rag_qa",
            "used_hyde": used_hyde,
            "top_score": top_score,
            "matched_docs": matched_docs,
            "documents": reranked_docs,
            "applied_filters": applied_filters,
            "self_rag": self_rag_meta,
        }
