"""
Langfuse Observability & Tracing for Indian Legal RAG Assistant:
Implements end-to-end hierarchical tracing across:
1. Retrieval (as_type="retriever")
2. Cross-Encoder Reranking (as_type="span")
3. LLM Streaming Generation (as_type="generation")
4. Confidence Denial Gate & Feedback Scoring
"""

import os
from contextlib import contextmanager
from typing import Dict, List, Optional, Any, Generator
from dotenv import load_dotenv

load_dotenv()

# Ensure Langfuse environment variables are populated
os.environ.setdefault("LANGFUSE_PUBLIC_KEY", "pk-lf-9bb89f76-a5e9-41ea-8e9f-599a9069d126")
os.environ.setdefault("LANGFUSE_SECRET_KEY", "sk-lf-63429395-31db-4637-97ba-8cb0422a7253")
os.environ.setdefault("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")
os.environ.setdefault("LANGFUSE_HOST", "https://cloud.langfuse.com")

from langfuse import Langfuse, propagate_attributes


class LegalLangfuseTracer:
    def __init__(self):
        try:
            self.client = Langfuse()
            self.enabled = self.client.auth_check()
            if self.enabled:
                print("Langfuse client connected successfully.")
            else:
                print("Warning: Langfuse auth check returned False.")
        except Exception as e:
            self.client = None
            self.enabled = False
            print(f"Warning: Could not connect to Langfuse: {e}")

    @contextmanager
    def trace_turn(
        self,
        query: str,
        session_id: str = "default-session",
        user_id: str = "advocate-legal-researcher",
        filters: Optional[Dict[str, Any]] = None
    ):
        """Root trace wrapper for a full conversational turn."""
        if not self.enabled or not self.client:
            yield None
            return

        filters = filters or {}
        tags = ["legal-rag", "indian-law", "production"]
        if filters.get("act_filter"):
            tags.append(f"act:{str(filters['act_filter'])[:15]}")
        if filters.get("source_filter"):
            tags.append(f"src:{filters['source_filter']}")

        with propagate_attributes(
            session_id=session_id,
            user_id=user_id,
            tags=tags
        ):
            with self.client.start_as_current_observation(
                name="legal-rag-query",
                as_type="span",
                input=query,
                metadata={"filters": filters}
            ) as root_span:
                try:
                    yield root_span
                finally:
                    try:
                        self.client.flush()
                    except Exception:
                        pass

    def trace_retriever(self, query: str, chunks: List[Dict], filters: Optional[Dict[str, Any]] = None):
        """Records retrieval observation."""
        if not self.enabled or not self.client:
            return

        try:
            with self.client.start_as_current_observation(
                name="retrieve-statutes",
                as_type="retriever",
                input={"query": query, "filters": filters or {}}
            ) as ret_span:
                output_summary = []
                for c in chunks:
                    meta = c.get("metadata", {})
                    output_summary.append({
                        "act": meta.get("Act_Name", "Unknown"),
                        "section": meta.get("Section", "N/A"),
                        "page": meta.get("page_number", "N/A"),
                        "court": meta.get("Court", "N/A"),
                        "score": c.get("score")
                    })
                ret_span.update(output=output_summary)
        except Exception as e:
            print(f"Langfuse retrieval trace error: {e}")

    def trace_reranker(self, query: str, reranked_chunks: List[Dict]):
        """Records cross-encoder reranking observation."""
        if not self.enabled or not self.client:
            return

        try:
            with self.client.start_as_current_observation(
                name="rerank-documents",
                as_type="span",
                input={"query": query, "num_candidates": len(reranked_chunks)}
            ) as rerank_span:
                output_summary = []
                for c in reranked_chunks:
                    meta = c.get("metadata", {})
                    output_summary.append({
                        "act": meta.get("Act_Name", "Unknown"),
                        "section": meta.get("Section", "N/A"),
                        "score": c.get("score")
                    })
                rerank_span.update(output=output_summary)
        except Exception as e:
            print(f"Langfuse rerank trace error: {e}")

    def trace_streaming_generation(
        self,
        stream_generator: Generator[str, None, None],
        system_prompt: str,
        user_query: str,
        model: str = "llama3.1"
    ) -> Generator[str, None, None]:
        """Wraps streaming response from Ollama and records completion in Langfuse."""
        if not self.enabled or not self.client:
            for chunk in stream_generator:
                yield chunk
            return

        try:
            with self.client.start_as_current_observation(
                name="generate-legal-answer",
                as_type="generation",
                model=model,
                input={"system": system_prompt[:300] + "...", "user_query": user_query}
            ) as gen_span:
                accumulated_text = ""
                for chunk in stream_generator:
                    accumulated_text += chunk
                    yield chunk
                gen_span.update(output=accumulated_text)
        except Exception as e:
            print(f"Langfuse generation trace error: {e}")
            for chunk in stream_generator:
                yield chunk

    def get_current_trace_url(self) -> Optional[str]:
        if self.enabled and self.client:
            try:
                return self.client.get_trace_url()
            except Exception:
                return None
        return None

    def log_user_feedback(self, trace_id: str, score: float, comment: Optional[str] = None):
        """Logs user evaluation feedback score (e.g. 1.0 for thumbs up, 0.0 for thumbs down)."""
        if self.enabled and self.client:
            try:
                self.client.create_score(
                    trace_id=trace_id,
                    name="user-feedback",
                    value=score,
                    comment=comment
                )
                self.client.flush()
            except Exception as e:
                print(f"Failed to log feedback: {e}")


# Singleton instance
tracer = LegalLangfuseTracer()
