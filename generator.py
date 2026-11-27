"""
Grounded Legal Answer Generator & Citation Grounding Verifier.

Formats hydrated Parent Statutory Sections / Judgments into structured LLM context,
streams answers via LLMRouter (Groq primary -> Ollama fallback), and audits generated
section citations against the retrieved chunks to guard against hallucinations.
"""

import re
from typing import Any, Dict, Generator, List, Optional, Tuple

from llm_client import LLMResponse, LLMRouter


class Generator:
    def __init__(self, llm_router: Optional[LLMRouter] = None):
        self.llm = llm_router or LLMRouter()

    def format_context(self, retrieved_chunks: List[Dict[str, Any]]) -> str:
        """
        Formats retrieved Parent Sections into a structured prompt block
        using top-level `chunk['text']` and verified citation metadata.
        """
        context_text = ""
        for idx, chunk in enumerate(retrieved_chunks, start=1):
            meta = chunk.get("metadata", {})
            file_name = meta.get("File_Name", "Unknown File")
            act_display = meta.get("display_name") or meta.get("Act_Name", "Unknown Act")
            chapter = meta.get("Chapter", "N/A")
            topic = meta.get("Topic", "N/A")
            section = meta.get("Section", "N/A")
            page_number = meta.get("start_page") or meta.get("page_number", "N/A")
            text = chunk.get("text", "")

            context_text += f"--- Document {idx} ---\n"
            context_text += (
                f"[Citation: {act_display} | File: {file_name} | "
                f"Page: {page_number} | Chapter: {chapter} | Topic: {topic} | Section: {section}]\n"
            )
            context_text += f"{text}\n\n"
        return context_text

    def build_prompt(
        self,
        context: str,
        user_query: str,
        matched_docs: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, str]]:
        """Constructs strict zero-hallucination system + user messages."""
        from query_condenser import DEVANAGARI_PATTERN, is_hindi_or_hinglish

        doc_hint = ""
        if matched_docs:
            doc_lines = [
                f"- {m.get('display_name')} (File: {m.get('file_name')}, Page: {m.get('matched_page', 1)})"
                for m in matched_docs[:3]
            ]
            doc_hint = "\nMatched Database PDFs:\n" + "\n".join(doc_lines) + "\n"

        lang_instruction = ""
        if DEVANAGARI_PATTERN.search(user_query or ""):
            lang_instruction = (
                " The user asked in Hindi (Devanagari). Provide a clear, authoritative answer in Hindi "
                "followed by a concise English statutory summary, and ALWAYS write section citations using "
                "the exact English word 'Section <number>' (e.g., Section 43, Section 34) so automated citation verification succeeds."
            )
        elif is_hindi_or_hinglish(user_query or ""):
            lang_instruction = (
                " The user asked in Hinglish. Provide a clear, authoritative answer in simple English (with a brief Hinglish/Hindi takeaway if helpful), "
                "and ALWAYS write section citations using the exact English format 'Section <number>' (e.g., Section 43)."
            )

        system_prompt = (
            "You are an authoritative Indian Legal Assistant. Answer the user's question "
            "using ONLY the provided legal context below. "
            "If the answer is not contained in the context, state clearly: "
            "'I cannot answer this based on the provided legal text.' Do not invent outside statutes or penalties. "
            "For every legal claim, cite the exact Act/Document name, Section or Page number using the format: "
            "[Citation: <file_name>, Page <page_number>, Section <section>]."
            f"{lang_instruction}"
            f"{doc_hint}"
        )

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Legal Context:\n{context}\n\nQuestion: {user_query}"},
        ]

    def generate_answer(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        """Non-streaming answer generation via Groq -> Ollama fallback."""
        return self.llm.chat(messages=messages, temperature=temperature, max_tokens=max_tokens)

    def stream_answer(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 1200,
    ) -> Tuple[Generator[str, None, None], Dict[str, Any]]:
        """Streaming answer generation via Groq -> Ollama fallback."""
        return self.llm.stream_chat(messages=messages, temperature=temperature, max_tokens=max_tokens)

    def verify_citations_against_context(
        self,
        answer_text: str,
        retrieved_chunks: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Post-generation guardrail: extracts Section/Article numbers cited in the answer
        and verifies they actually exist in the retrieved parent chunks.
        """
        cited_sections = re.findall(
            r"\b(?:Section|Sec\.|Article|Art\.)\s*(\d+[A-Za-z]?)\b",
            answer_text,
            re.IGNORECASE,
        )
        if not cited_sections:
            return {"grounded": True, "cited_sections": [], "unverified_sections": []}

        ctx_sections = set()
        combined_context = ""
        for chunk in retrieved_chunks:
            meta = chunk.get("metadata", {})
            sec = str(meta.get("Section", "")).strip().lower()
            if sec:
                ctx_sections.add(sec)
            combined_context += " " + chunk.get("text", "")

        unverified = []
        for sec in dict.fromkeys(cited_sections):
            sec_low = sec.lower()
            in_meta = sec_low in ctx_sections
            in_text = bool(re.search(rf"\b{re.escape(sec_low)}\b", combined_context, re.IGNORECASE))
            if not (in_meta or in_text):
                unverified.append(sec)

        return {
            "grounded": len(unverified) == 0,
            "cited_sections": list(dict.fromkeys(cited_sections)),
            "unverified_sections": unverified,
        }
