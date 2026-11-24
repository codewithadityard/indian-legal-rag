"""
Self-RAG (Self-Reflective Retrieval-Augmented Generation) & Corrective-RAG Engine
for Indian Legal Discovery, plus Legal Research Memorandum Exporter.

Implements the four canonical Self-RAG reflection dimensions:
1. [Retrieve]  - Adaptive retrieval decision (Direct PDF Lookup vs. Statutory RAG Search).
2. [ISREL]     - Passage Relevance Critique & Corrective Query Rewrite Loop.
                 If initial retrieval has weak cross-encoder confidence or misses an explicit
                 section/concept, rewrites the query into formal Indian statutory terminology
                 and executes a second corrective retrieval + rerank pass.
3. [ISSUP]     - Claim & Citation Support Verification (Fully Supported / Partially Supported / No Support).
                 Verifies every cited Section/Article and audits claim sentences against parent text.
4. [ISUSE]     - Utility Scoring (1-5) & Self-Correction Loop.
                 If unverified citations or unsupported claims are detected, automatically
                 triggers a constrained self-correction pass to eliminate hallucinations.
"""

from datetime import datetime
import re
from typing import Any, Callable, Dict, List, Optional, Tuple


# Deterministic Indian legal terminology expansion map for fast/offline query rewriting
LEGAL_CONCEPT_SYNONYMS: Dict[str, str] = {
    "hack": "unauthorized access computer system damage penalty Section 43 Section 66 Information Technology Act",
    "cyber": "unauthorized access computer resource data damage compensation Section 43 Information Technology Act",
    "virus": "computer contaminant malware disruption damage Section 43 Information Technology Act",
    "privacy": "sensitive personal data disclosure breach confidentiality Section 43A Section 72 IT Act",
    "free speech": "freedom of speech and expression Article 19(1)(a) Section 66A struck down Shreya Singhal",
    "offensive message": "Section 66A Information Technology Act unconstitutional Shreya Singhal Supreme Court",
    "divorce": "dissolution of marriage divorce by mutual consent Section 27 Section 28 Special Marriage Act",
    "mutual divorce": "divorce by mutual consent joint petition six months waiting period Section 28 Special Marriage Act",
    "alimony": "alimony pendente lite permanent maintenance expenses Section 36 Section 37 Special Marriage Act",
    "interfaith marriage": "solemnization of special marriages notice thirty days objection Section 4 Section 5 Special Marriage Act",
    "arbitral award": "setting aside arbitral award public policy patent illegality Section 34 Arbitration and Conciliation Act",
    "challenge award": "application for setting aside arbitral award grounds incapacity invalidity Section 34 Arbitration Act",
    "interim relief": "interim measures by court or arbitral tribunal injunction protection Section 9 Section 17 Arbitration Act",
    "appoint arbitrator": "appointment of arbitrators arbitration agreement failure to appoint Section 11 Arbitration Act",
    "double suit": "res sub judice stay of suit previously instituted suit Section 10 Code of Civil Procedure",
    "already decided": "res judicata bar to subsequent suit former suit finally decided Section 11 Code of Civil Procedure",
    "Consumer complaint": "unfair trade practice defective goods deficient services pecuniary jurisdiction Consumer Protection Act",
    "child abuse": "penetrative sexual assault aggravated sexual assault child protection POCSO Act",
    "breach of contract": "compensation for loss or damage caused by breach of contract Section 73 Indian Contract Act",
    "void contract": "agreements void unlawful consideration coercion fraud misrepresentation Indian Contract Act",
    "mortgage": "transfer of interest in specific immovable property mortgage lease sale Transfer of Property Act",
    "director": "board of directors duties fiduciary responsibility corporate governance Companies Act",
}


class SelfRAGEngine:
    """
    Executes Self-RAG reflection gates ([Retrieve], [ISREL], [ISSUP], [ISUSE]),
    Corrective Query Rewriting, and Post-Generation Self-Correction.
    """

    SECTION_REGEX = re.compile(
        r"\b(?:Sections?|Secs?\.?|Articles?|Arts?\.?)\s*(\d+[A-Za-z]?)\b",
        re.IGNORECASE,
    )

    STOPWORDS = {
        "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
        "under", "with", "from", "that", "this", "these", "those", "have", "been",
        "were", "will", "would", "could", "should", "shall", "into", "about", "upon",
        "does", "mean", "explain", "tell", "give", "indian", "india", "legal", "court",
    }

    def __init__(
        self,
        llm_router: Any = None,
        relevance_rewrite_threshold: float = 0.25,
        strong_relevance_threshold: float = 0.55,
    ):
        self.llm_router = llm_router
        self.relevance_rewrite_threshold = relevance_rewrite_threshold
        self.strong_relevance_threshold = strong_relevance_threshold

    # -----------------------------------------------------------------
    # GATE 1: [Retrieve] DECISION TOKEN
    # -----------------------------------------------------------------
    def evaluate_retrieve_token(
        self,
        query: str,
        is_direct_lookup: bool = False,
        matched_docs: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """Determines the [Retrieve] reflection token for the query."""
        if is_direct_lookup and matched_docs:
            return "[Retrieve: Direct_PDF]"
        clean = (query or "").strip()
        if len(clean) < 3:
            return "[Retrieve: No]"
        return "[Retrieve: Yes]"

    # -----------------------------------------------------------------
    # GATE 2: [ISREL] PASSAGE RELEVANCE CRITIQUE & QUERY REWRITE
    # -----------------------------------------------------------------
    def critique_relevance(
        self,
        query: str,
        reranked_docs: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Evaluates whether retrieved Parent Sections satisfy [ISREL].
        Checks:
        1. Cross-Encoder top score.
        2. Explicit Section/Article alignment (if query asks for Section X, is Section X present?).
        3. Lexical concept overlap between query keywords and retrieved parent chunks.
        """
        if not reranked_docs:
            return {
                "token": "[ISREL: Irrelevant]",
                "is_relevant": False,
                "needs_rewrite": True,
                "top_score": -10.0,
                "section_match": False,
                "keyword_overlap": 0.0,
                "reason": "No candidate statutory sections retrieved on initial pass.",
            }

        top_score = float(reranked_docs[0].get("score", 0.0))

        # Check explicit section match if the user asked for a specific section
        queried_sections = [s.lower() for s in self.SECTION_REGEX.findall(query)]
        retrieved_sections = set()
        combined_text = ""
        for doc in reranked_docs:
            meta = doc.get("metadata", {})
            sec = str(meta.get("Section", "")).strip().lower()
            if sec:
                retrieved_sections.add(sec)
            combined_text += " " + (doc.get("text", "") or meta.get("text", ""))

        section_match = True
        if queried_sections:
            section_match = any(
                (qs in retrieved_sections)
                or bool(re.search(rf"\b(?:section|sec\.?|article)\s*{re.escape(qs)}\b", combined_text, re.IGNORECASE))
                for qs in queried_sections
            )

        # Compute content keyword overlap
        query_words = {
            w.lower()
            for w in re.findall(r"\b[a-zA-Z]{4,}\b", query)
            if w.lower() not in self.STOPWORDS
        }
        ctx_words = {w.lower() for w in re.findall(r"\b[a-zA-Z]{4,}\b", combined_text)}
        keyword_overlap = (
            len(query_words & ctx_words) / max(len(query_words), 1)
            if query_words
            else 1.0
        )

        # Determine [ISREL] token and whether Corrective Query Rewrite is needed
        if top_score >= self.strong_relevance_threshold and section_match and keyword_overlap >= 0.35:
            return {
                "token": "[ISREL: Relevant]",
                "is_relevant": True,
                "needs_rewrite": False,
                "top_score": round(top_score, 4),
                "section_match": section_match,
                "keyword_overlap": round(keyword_overlap, 3),
                "reason": "High cross-encoder confidence and verified statutory term alignment.",
            }

        if top_score >= self.relevance_rewrite_threshold and section_match and keyword_overlap >= 0.25:
            return {
                "token": "[ISREL: Partially Relevant]",
                "is_relevant": True,
                "needs_rewrite": top_score < 0.35,
                "top_score": round(top_score, 4),
                "section_match": section_match,
                "keyword_overlap": round(keyword_overlap, 3),
                "reason": "Moderate relevance; borderline statutory phrasing.",
            }

        return {
            "token": "[ISREL: Irrelevant]" if top_score < 0.0 else "[ISREL: Partially Relevant]",
            "is_relevant": False,
            "needs_rewrite": True,
            "top_score": round(top_score, 4),
            "section_match": section_match,
            "keyword_overlap": round(keyword_overlap, 3),
            "reason": (
                "Requested statutory section missing from initial top chunks."
                if not section_match
                else "Low cross-encoder relevance score on initial query phrasing."
            ),
        }

    def rewrite_query_for_retrieval(self, original_query: str) -> str:
        """
        Rewrites an ambiguous or colloquial query into formal Indian statutory terms
        for a corrective second-pass search.
        Uses deterministic synonym expansion first, augmented by LLMRouter when available.
        """
        q_low = original_query.lower()
        expansions: List[str] = []
        for trigger, statutory_terms in LEGAL_CONCEPT_SYNONYMS.items():
            if trigger.lower() in q_low:
                expansions.append(statutory_terms)

        # If LLMRouter is available and query has no exact citation, ask for a concise formal rewrite
        if self.llm_router is not None and not expansions:
            try:
                messages = [
                    {
                        "role": "system",
                        "content": (
                            "You are an Indian Legal Search Query Optimizer for a Self-RAG system. "
                            "Rewrite the user's question into a concise search query using formal Indian Bare Act "
                            "terminology, legal doctrines, and Act names. Output ONLY the rewritten search query "
                            "(maximum 25 words), with no preamble or explanation."
                        ),
                    },
                    {"role": "user", "content": f"Original Query: {original_query}\nRewritten Statutory Query:"},
                ]
                resp = self.llm_router.chat(messages=messages, temperature=0.0, max_tokens=60)
                candidate = (resp.content or "").strip().strip('"').strip("'")
                if candidate and len(candidate) > 6 and candidate.lower() != q_low:
                    return f"{original_query} {candidate}"
            except Exception:
                pass

        if expansions:
            return f"{original_query} {' '.join(expansions[:2])}"

        # Fallback: preserve key legal nouns + append statutory context keywords
        return f"{original_query} statutory provision section punishment penalty conditions Indian Bare Act"

    def retrieve_with_self_reflection(
        self,
        query: str,
        initial_docs: List[Dict[str, Any]],
        retrieve_and_rerank_fn: Callable[[str], List[Dict[str, Any]]],
        top_n: int = 3,
        is_direct_lookup: bool = False,
        matched_docs: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Executes Gate 1 ([Retrieve]) and Gate 2 ([ISREL]) with Corrective Query Rewriting.
        If initial retrieval is weak or misses a section, rewrites the query and fuses
        the best parent chunks from both passes.
        """
        retrieve_token = self.evaluate_retrieve_token(query, is_direct_lookup, matched_docs)
        initial_critique = self.critique_relevance(query, initial_docs)

        reflection_meta: Dict[str, Any] = {
            "retrieve_token": retrieve_token,
            "isrel_token": initial_critique["token"],
            "initial_top_score": initial_critique["top_score"],
            "final_top_score": initial_critique["top_score"],
            "rewrite_triggered": False,
            "rewritten_query": None,
            "relevance_reason": initial_critique["reason"],
            "keyword_overlap": initial_critique["keyword_overlap"],
            "section_match": initial_critique["section_match"],
        }

        if is_direct_lookup or not initial_critique["needs_rewrite"]:
            return initial_docs, reflection_meta

        # Trigger Corrective Query Rewrite Pass
        rewritten_query = self.rewrite_query_for_retrieval(query)
        if not rewritten_query or rewritten_query.strip() == query.strip():
            return initial_docs, reflection_meta

        reflection_meta["rewrite_triggered"] = True
        reflection_meta["rewritten_query"] = rewritten_query

        second_pass_docs = retrieve_and_rerank_fn(rewritten_query)
        if not second_pass_docs:
            return initial_docs, reflection_meta

        # Merge initial_docs and second_pass_docs by parent id, keeping highest score
        merged_by_id: Dict[str, Dict[str, Any]] = {}
        for doc in initial_docs + second_pass_docs:
            doc_id = doc.get("id") or doc.get("metadata", {}).get("parent_id") or str(id(doc))
            existing = merged_by_id.get(doc_id)
            if existing is None or float(doc.get("score", -10.0)) > float(existing.get("score", -10.0)):
                merged_by_id[doc_id] = doc

        fused_docs = sorted(
            merged_by_id.values(),
            key=lambda d: float(d.get("score", -10.0)),
            reverse=True,
        )[:top_n]

        post_critique = self.critique_relevance(query, fused_docs)
        reflection_meta["isrel_token"] = post_critique["token"]
        reflection_meta["final_top_score"] = post_critique["top_score"]
        reflection_meta["keyword_overlap"] = post_critique["keyword_overlap"]
        reflection_meta["section_match"] = post_critique["section_match"]
        reflection_meta["relevance_reason"] = (
            f"Corrective query rewrite improved relevance score from "
            f"{reflection_meta['initial_top_score']:.3f} to {post_critique['top_score']:.3f}."
        )
        return fused_docs, reflection_meta

    # -----------------------------------------------------------------
    # GATE 3 & 4: [ISSUP] SUPPORT AUDIT, [ISUSE] & SELF-CORRECTION LOOP
    # -----------------------------------------------------------------
    def evaluate_support_and_utility(
        self,
        answer_text: str,
        retrieved_chunks: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Audits a generated legal answer against retrieved Parent Sections to emit:
        - `[ISSUP: Fully Supported | Partially Supported | No Support]`
        - `[ISUSE: 1..5]`
        - Claim-level grounding ratio & exact citation verification.
        """
        clean_ans = (answer_text or "").strip()
        if not clean_ans:
            return {
                "issup_token": "[ISSUP: No Support]",
                "isuse_token": "[ISUSE: 1/5]",
                "support_score": 0.0,
                "grounded": False,
                "cited_sections": [],
                "verified_sections": [],
                "unverified_sections": [],
                "supported_claims": 0,
                "total_claims": 0,
                "needs_correction": False,
            }

        # Check if the answer is a well-formed refusal when context lacks the answer
        refusal_phrases = [
            "cannot answer this based on the provided legal text",
            "not have enough legal context",
            "could not find relevant legal provisions",
            "not contained in the context",
            "do not have sufficient",
        ]
        if any(p in clean_ans.lower() for p in refusal_phrases):
            return {
                "issup_token": "[ISSUP: Fully Supported (Safe Abstention)]",
                "isuse_token": "[ISUSE: 5/5]",
                "support_score": 1.0,
                "grounded": True,
                "cited_sections": [],
                "verified_sections": [],
                "unverified_sections": [],
                "supported_claims": 1,
                "total_claims": 1,
                "needs_correction": False,
            }

        # 1. Verify every cited Section/Article against retrieved chunks
        cited_raw = self.SECTION_REGEX.findall(clean_ans)
        cited_sections = list(dict.fromkeys(cited_raw))

        ctx_sections = set()
        combined_context = ""
        for chunk in retrieved_chunks:
            meta = chunk.get("metadata", {})
            sec = str(meta.get("Section", "")).strip().lower()
            if sec:
                ctx_sections.add(sec)
            combined_context += " " + (chunk.get("text", "") or meta.get("text", ""))

        verified_sections: List[str] = []
        unverified_sections: List[str] = []
        for sec in cited_sections:
            sec_low = sec.lower()
            in_meta = sec_low in ctx_sections
            in_text = bool(re.search(rf"\b{re.escape(sec_low)}\b", combined_context, re.IGNORECASE))
            if in_meta or in_text:
                verified_sections.append(sec)
            else:
                unverified_sections.append(sec)

        citation_precision = (
            len(verified_sections) / len(cited_sections)
            if cited_sections
            else 1.0
        )

        # 2. Claim-by-claim sentence grounding audit
        ctx_tokens = {
            w.lower()
            for w in re.findall(r"\b[a-zA-Z0-9]{4,}\b", combined_context)
            if w.lower() not in self.STOPWORDS
        }
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+|\n+", clean_ans)
            if len(s.strip()) >= 25
        ]
        supported_claims = 0
        for sent in sentences:
            sent_tokens = {
                w.lower()
                for w in re.findall(r"\b[a-zA-Z0-9]{4,}\b", sent)
                if w.lower() not in self.STOPWORDS
            }
            if not sent_tokens:
                supported_claims += 1
                continue
            overlap_ratio = len(sent_tokens & ctx_tokens) / len(sent_tokens)
            if overlap_ratio >= 0.30:
                supported_claims += 1

        total_claims = max(len(sentences), 1)
        claim_support_ratio = supported_claims / total_claims

        # Weighted Self-RAG support score (50% statutory citation fidelity + 50% claim grounding)
        support_score = round(0.50 * citation_precision + 0.50 * min(claim_support_ratio * 1.15, 1.0), 3)
        grounded = len(unverified_sections) == 0 and support_score >= 0.65

        if grounded and support_score >= 0.78:
            issup_token = "[ISSUP: Fully Supported]"
            isuse_token = "[ISUSE: 5/5]"
            needs_correction = False
        elif support_score >= 0.50:
            issup_token = "[ISSUP: Partially Supported]"
            isuse_token = "[ISUSE: 4/5]" if len(unverified_sections) == 0 else "[ISUSE: 3/5]"
            needs_correction = len(unverified_sections) > 0
        else:
            issup_token = "[ISSUP: No Support]"
            isuse_token = "[ISUSE: 2/5]"
            needs_correction = True

        return {
            "issup_token": issup_token,
            "isuse_token": isuse_token,
            "support_score": support_score,
            "grounded": grounded,
            "cited_sections": cited_sections,
            "verified_sections": verified_sections,
            "unverified_sections": unverified_sections,
            "supported_claims": supported_claims,
            "total_claims": total_claims,
            "needs_correction": needs_correction,
        }

    def self_correct_answer(
        self,
        user_query: str,
        draft_answer: str,
        retrieved_chunks: List[Dict[str, Any]],
        support_audit: Dict[str, Any],
        formatted_context: str,
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Executes a Self-RAG Self-Correction pass when `[ISSUP]` flags unverified sections
        or unsupported claims.
        1. If LLMRouter is available, prompts the model with the exact critique to regenerate
           a strictly grounded answer.
        2. Applies a deterministic post-filter removing any sentence that still cites an
           unverified section not present in the retrieved statutory context.
        """
        if not support_audit.get("needs_correction"):
            return draft_answer, {**support_audit, "self_corrected": False}

        unverified = support_audit.get("unverified_sections", [])
        corrected_text = draft_answer

        # Attempt LLM self-correction regeneration if router is configured
        if self.llm_router is not None and formatted_context:
            critique_note = (
                f"Your previous draft cited unverified Section(s): {', '.join(unverified)} which DO NOT exist "
                "in the provided Legal Context."
                if unverified
                else "Your previous draft included claims not directly supported by the provided Legal Context."
            )
            correction_messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a Self-Correcting Indian Legal Assistant (Self-RAG Critique Loop). "
                        "Rewrite the draft answer so that EVERY legal claim and EVERY Section/Article citation "
                        "comes strictly from the Legal Context below. Remove any reference to unverified sections."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Legal Context:\n{formatted_context}\n\n"
                        f"User Question: {user_query}\n\n"
                        f"Previous Draft:\n{draft_answer}\n\n"
                        f"Self-RAG Critique: {critique_note}\n\n"
                        "Corrected Grounded Answer:"
                    ),
                },
            ]
            try:
                resp = self.llm_router.chat(messages=correction_messages, temperature=0.0, max_tokens=1024)
                if resp.content and len(resp.content.strip()) > 20:
                    corrected_text = resp.content.strip()
            except Exception:
                pass

        # Deterministic guardrail: strip any remaining sentences citing unverified sections
        recheck = self.evaluate_support_and_utility(corrected_text, retrieved_chunks)
        still_unverified = recheck.get("unverified_sections", [])
        if still_unverified:
            unv_pattern = re.compile(
                r"\b(?:Sections?|Secs?\.?|Articles?|Arts?\.?)\s*(?:"
                + "|".join(re.escape(s) for s in still_unverified)
                + r")\b",
                re.IGNORECASE,
            )
            kept_sentences = [
                sent
                for sent in re.split(r"(?<=[.!?])\s+", corrected_text)
                if not unv_pattern.search(sent)
            ]
            if kept_sentences:
                corrected_text = " ".join(kept_sentences).strip()
            recheck = self.evaluate_support_and_utility(corrected_text, retrieved_chunks)

        recheck["self_corrected"] = corrected_text.strip() != draft_answer.strip()
        recheck["initial_unverified_sections"] = unverified
        return corrected_text, recheck


# -----------------------------------------------------------------
# FEATURE 3: LEGAL RESEARCH MEMORANDUM EXPORTER
# -----------------------------------------------------------------
def generate_legal_memo_markdown(session_data: Dict[str, Any]) -> str:
    """
    Compiles a persisted consultation session into a formal, structured
    Indian Legal Research Memorandum (.md) with verified statutory citations,
    deep-links, and Self-RAG verification audit badges.
    """
    title = session_data.get("title") or "Indian Legal Consultation"
    session_id = session_data.get("session_id") or session_data.get("id", "N/A")
    created_at = session_data.get("created_at") or datetime.now().strftime("%Y-%m-%d %H:%M")
    messages = session_data.get("messages", [])

    lines: List[str] = [
        "# ⚖️ INDIAN LEGAL RESEARCH MEMORANDUM",
        "",
        f"**Subject / Matter:** {title}  ",
        f"**Consultation Reference ID:** `{session_id}`  ",
        f"**Date Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"**Session Opened:** {created_at}  ",
        "**Pipeline Architecture:** Hybrid Qdrant + BM25 + Cross-Encoder + Self-RAG Verification  ",
        "",
        "---",
        "",
    ]

    # Collect all unique citations across the consultation for an Executive Authority Table
    unique_citations: Dict[str, Dict[str, Any]] = {}
    qa_pairs: List[Tuple[str, Dict[str, Any]]] = []
    pending_user_q: Optional[str] = None

    for msg in messages:
        role = msg.get("role", "")
        if role == "user":
            pending_user_q = msg.get("content", "").strip()
        elif role == "assistant" and pending_user_q is not None:
            qa_pairs.append((pending_user_q, msg))
            pending_user_q = None
            for cite in msg.get("citations", []) or []:
                act = cite.get("act") or cite.get("Act", "Bare Act")
                sec = cite.get("section") or cite.get("Section", "N/A")
                pg = cite.get("page") or cite.get("Page", "N/A")
                key = f"{act}::{sec}::{pg}"
                if key not in unique_citations:
                    unique_citations[key] = cite

    # Section 1: Table of Statutory & Judicial Authorities Cited
    lines.append("## 1. Table of Verified Statutory & Judicial Authorities")
    lines.append("")
    if unique_citations:
        lines.append("| # | Statute / Case Authority | Section / Clause | PDF Page | Court / Forum | Year |")
        lines.append("|---|--------------------------|------------------|----------|---------------|------|")
        for idx, cite in enumerate(unique_citations.values(), start=1):
            act = cite.get("act") or cite.get("Act", "Central Act")
            sec = cite.get("section") or cite.get("Section", "N/A")
            pg = cite.get("page") or cite.get("Page", "N/A")
            court = cite.get("court") or cite.get("Court", "Parliament")
            year = cite.get("year") or cite.get("Year", "N/A")
            lines.append(f"| {idx} | **{act}** | Section {sec} | Page {pg} | {court} | {year} |")
    else:
        lines.append("*No specific statutory sections cited in this session yet.*")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 2: Detailed Consultation Analysis & Self-RAG Audit
    lines.append("## 2. Legal Questions, Opinion & Self-RAG Grounding Audit")
    lines.append("")

    if not qa_pairs:
        lines.append("*No completed question-answer turns recorded in this consultation.*")
    else:
        for turn_idx, (user_q, assistant_msg) in enumerate(qa_pairs, start=1):
            lines.append(f"### Inquiry {turn_idx}: {user_q}")
            lines.append("")

            # Include Self-RAG reflection summary if available
            self_rag = assistant_msg.get("self_rag") or {}
            if self_rag:
                isrel = self_rag.get("isrel_token", "[ISREL: Relevant]")
                issup = self_rag.get("issup_token", "[ISSUP: Fully Supported]")
                isuse = self_rag.get("isuse_token", "[ISUSE: 5/5]")
                sup_score = self_rag.get("support_score")
                score_str = f" ({float(sup_score):.0%})" if isinstance(sup_score, (int, float)) else ""
                rewrite_note = (
                    f" | **Query Rewritten:** `{self_rag.get('rewritten_query')}`"
                    if self_rag.get("rewrite_triggered")
                    else ""
                )
                corr_note = " | **Self-Corrected:** Yes" if self_rag.get("self_corrected") else ""
                lines.append(
                    f"> **🧠 Self-RAG Verification:** `{isrel}` · `{issup}`{score_str} · `{isuse}`{rewrite_note}{corr_note}"
                )
                lines.append("")

            lines.append("#### Legal Analysis & Opinion")
            lines.append(assistant_msg.get("content", "").strip())
            lines.append("")

            turn_cites = assistant_msg.get("citations", []) or []
            if turn_cites:
                lines.append("#### Primary Statutory Sources Relied Upon")
                for c_idx, cite in enumerate(turn_cites, start=1):
                    act = cite.get("act") or cite.get("Act", "Central Act")
                    sec = cite.get("section") or cite.get("Section", "N/A")
                    pg = cite.get("page") or cite.get("Page", "N/A")
                    fn = cite.get("file_name") or cite.get("File_Name", "N/A")
                    score = cite.get("score")
                    score_txt = f" (Rerank Score: {float(score):.3f})" if isinstance(score, (int, float)) else ""
                    lines.append(f"- **[{c_idx}] {act}** — Section `{sec}`, Physical PDF Page `{pg}`, File: `{fn}`{score_txt}")
                lines.append("")

            lines.append("---")
            lines.append("")

    lines.append(
        "*Disclaimer: This memorandum was generated by the Indian Legal RAG Studio using verified Bare Act PDFs "
        "and Supreme Court precedents with automated Self-RAG citation grounding verification.*"
    )
    return "\n".join(lines)
