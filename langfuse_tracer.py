"""
Langfuse Observability & Tracing for Indian Legal RAG Assistant.

Reads credentials strictly from environment variables (.env).
If Langfuse keys or the SDK are absent, tracing degrades gracefully to no-op
so the application runs reliably offline or before keys are configured.
"""

import os
from contextlib import contextmanager
from typing import Any, Dict, Generator, List, Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    from langfuse import Langfuse, propagate_attributes
except ImportError:
    Langfuse = None
    propagate_attributes = None


class LegalLangfuseTracer:
    """Wrapper around Langfuse SDK with zero-crash graceful degradation."""

    def __init__(self):
        self.client = None
        self.enabled = False

        public_key = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
        secret_key = os.getenv("LANGFUSE_SECRET_KEY", "").strip()

        if Langfuse is None:
            print("Info: Langfuse SDK not installed; tracing disabled.")
            return

        if not public_key or not secret_key:
            print("Info: Langfuse credentials not configured in .env; tracing disabled.")
            return

        try:
            self.client = Langfuse()
            self.enabled = bool(self.client.auth_check())
            if self.enabled:
                print("Langfuse client connected successfully.")
            else:
                print("Warning: Langfuse auth check returned False; tracing disabled.")
        except Exception as exc:
            self.client = None
            self.enabled = False
            print(f"Warning: Could not connect to Langfuse: {exc}")

    @contextmanager
    def trace_turn(
        self,
        query: str,
        session_id: str = "default-session",
        user_id: str = "advocate-legal-researcher",
        filters: Optional[Dict[str, Any]] = None,
    ):
        """Root trace wrapper for a full conversational turn."""
        if not self.enabled or not self.client or propagate_attributes is None:
            yield None
            return

        filters = filters or {}
        tags = ["legal-rag", "indian-law", "production"]
        if filters.get("act_filter"):
            tags.append(f"act:{str(filters['act_filter'])[:15]}")
        if filters.get("file_name"):
            tags.append(f"file:{str(filters['file_name'])[:20]}")
        if filters.get("source_filter"):
            tags.append(f"src:{filters['source_filter']}")

        with propagate_attributes(
            session_id=session_id,
            user_id=user_id,
            tags=tags,
        ):
            with self.client.start_as_current_observation(
                name="legal-rag-query",
                as_type="span",
                input=query,
                metadata={"filters": filters},
            ) as root_span:
                try:
                    yield root_span
                finally:
                    try:
                        self.client.flush()
                    except Exception:
                        pass

    def trace_retriever(
        self,
        query: str,
        chunks: List[Dict],
        filters: Optional[Dict[str, Any]] = None,
    ):
        """Records hybrid retrieval observation."""
        if not self.enabled or not self.client:
            return

        try:
            with self.client.start_as_current_observation(
                name="retrieve-statutes",
                as_type="retriever",
                input={"query": query, "filters": filters or {}},
            ) as ret_span:
                output_summary = []
                for chunk in chunks:
                    meta = chunk.get("metadata", {})
                    output_summary.append({
                        "file": meta.get("File_Name", "N/A"),
                        "act": meta.get("Act_Name", "Unknown"),
                        "section": meta.get("Section", "N/A"),
                        "page": meta.get("start_page") or meta.get("page_number", "N/A"),
                        "court": meta.get("Court", "N/A"),
                        "score": chunk.get("retrieval_score") or chunk.get("score"),
                    })
                ret_span.update(output=output_summary)
        except Exception as exc:
            print(f"Langfuse retrieval trace error: {exc}")

    def trace_reranker(self, query: str, reranked_chunks: List[Dict]):
        """Records cross-encoder reranking observation."""
        if not self.enabled or not self.client:
            return

        try:
            with self.client.start_as_current_observation(
                name="rerank-documents",
                as_type="span",
                input={"query": query, "num_candidates": len(reranked_chunks)},
            ) as rerank_span:
                output_summary = []
                for chunk in reranked_chunks:
                    meta = chunk.get("metadata", {})
                    output_summary.append({
                        "file": meta.get("File_Name", "N/A"),
                        "act": meta.get("Act_Name", "Unknown"),
                        "section": meta.get("Section", "N/A"),
                        "score": chunk.get("score"),
                    })
                rerank_span.update(output=output_summary)
        except Exception as exc:
            print(f"Langfuse rerank trace error: {exc}")

    def trace_streaming_generation(
        self,
        stream_generator: Generator[str, None, None],
        system_prompt: str,
        user_query: str,
        model: str = "llama-3.3-70b-versatile",
        provider: str = "groq",
    ) -> Generator[str, None, None]:
        """Wraps streaming LLM response and records completion in Langfuse."""
        if not self.enabled or not self.client:
            for chunk in stream_generator:
                yield chunk
            return

        try:
            with self.client.start_as_current_observation(
                name=f"generate-legal-answer-{provider}",
                as_type="generation",
                model=model,
                input={"system": system_prompt[:300] + "...", "user_query": user_query},
                metadata={"provider": provider},
            ) as gen_span:
                accumulated_text = ""
                for chunk in stream_generator:
                    accumulated_text += chunk
                    yield chunk
                gen_span.update(output=accumulated_text)
        except Exception as exc:
            print(f"Langfuse generation trace error: {exc}")
            for chunk in stream_generator:
                yield chunk

    def get_current_trace_url(self) -> Optional[str]:
        """Returns the current Langfuse Cloud trace URL if active."""
        if self.enabled and self.client:
            try:
                return self.client.get_trace_url()
            except Exception:
                return None
        return None

    def log_user_feedback(
        self,
        trace_id: str,
        score: float,
        comment: Optional[str] = None,
    ):
        """Logs user feedback score (e.g., 1.0 thumbs up, 0.0 thumbs down)."""
        if self.enabled and self.client:
            try:
                self.client.create_score(
                    trace_id=trace_id,
                    name="user-feedback",
                    value=score,
                    comment=comment,
                )
                self.client.flush()
            except Exception as exc:
                print(f"Failed to log feedback: {exc}")


# Singleton instance
tracer = LegalLangfuseTracer()
