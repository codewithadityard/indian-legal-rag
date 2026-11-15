"""
Neural Cross-Encoder Reranker for Indian Legal RAG.

Improvements over legacy version:
1. Lazy-loads CrossEncoder so tests/imports without GPU or HuggingFace models stay lightweight.
2. Uses matched child snippet + statutory header alongside parent text so long judgments
   never have their matching ratio truncated past the 512-token CrossEncoder limit.
3. Preserves strict descending relevance rank order by default (fixing the previous
   odd-index scrambling that placed rank #2 ahead of rank #1).
"""

from typing import Any, Dict, List

from config import RERANKER_MODEL


class DocumentReranker:
    """Reranks parent documents with a CrossEncoder and filters by score dropoff."""

    def __init__(self, model_name: str = RERANKER_MODEL, reranker_model: Any = None):
        self.model_name = model_name
        self._reranker = reranker_model

    @property
    def reranker(self):
        if self._reranker is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is required for CrossEncoder reranking. "
                    "Run: pip install sentence-transformers"
                ) from exc
            self._reranker = CrossEncoder(self.model_name)
        return self._reranker

    def _build_rerank_passage(self, doc: Dict[str, Any]) -> str:
        """
        Builds a compact, high-signal passage for 512-token CrossEncoder scoring.
        Prioritizes the matched child clause/paragraph when the parent text is very long.
        """
        meta = doc.get("metadata", {})
        header = (
            f"{meta.get('display_name') or meta.get('Act_Name', '')} | "
            f"Section {meta.get('Section', '')}"
        ).strip()
        snippet = (doc.get("matched_child_snippet") or "").strip()
        full_text = (doc.get("text") or "").strip()

        if len(full_text) <= 1800:
            return f"{header}\n{full_text}".strip()
        if snippet:
            return f"{header}\n{snippet}\n\n{full_text[:900]}".strip()
        return f"{header}\n{full_text[:1800]}".strip()

    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 3,
        score_dropoff: float = 3.0,
        preserve_rank_order: bool = True,
    ) -> List[Dict[str, Any]]:
        if not documents:
            return []

        sentence_pairs = [[query, self._build_rerank_passage(doc)] for doc in documents]
        scores = self.reranker.predict(sentence_pairs)

        scored_docs = sorted(
            zip(scores, documents),
            key=lambda item: float(item[0]),
            reverse=True,
        )
        top_score = float(scored_docs[0][0])

        filtered_docs: List[Dict[str, Any]] = []
        for score, doc in scored_docs:
            s_val = float(score)
            if s_val >= (top_score - score_dropoff):
                doc_copy = dict(doc)
                doc_copy["score"] = s_val
                filtered_docs.append(doc_copy)
            else:
                break

        best_documents = filtered_docs[:top_k]
        print(f" -> Re-ranking kept {len(best_documents)} chunks (top score: {top_score:.4f}).")

        if preserve_rank_order:
            return best_documents

        # Optional lost-in-the-middle placement when explicitly requested
        reordered: List[Dict[str, Any]] = []
        for i, doc in enumerate(best_documents):
            if i % 2 == 1:
                reordered.insert(0, doc)
            else:
                reordered.append(doc)
        return reordered
