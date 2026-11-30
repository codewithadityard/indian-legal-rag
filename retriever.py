"""
Hard-Filtered Hybrid Retriever & Direct Document/Header Resolver.

Combines:
1. Direct Document & Header Lookup via SQLite (`search_documents_and_headers`)
   for queries referencing a PDF name, code, or heading (e.g., "Mh-02 online src").
2. Hard Metadata Pre-Filtering resolved into exact `doc_id` sets and native
   Qdrant `Filter` payloads before dense vector search and BM25 scoring run.
3. Child-Level Reciprocal Rank Fusion (RRF) + SQLite Parent Section Hydration.
"""

import re
from typing import Any, Dict, List, Optional, Set, Union

import numpy as np

from config import normalize_lookup_text
from indexing import HybridIndexer, tokenize_legal_text


class HybridRetriever:
    """Executes hard-filtered Qdrant + BM25 retrieval with Parent-Child hydration."""

    DIRECT_INTENT_PATTERN = re.compile(
        r"\b(pdf|link|document|doc|file|open|download|show me|give me|where is)\b",
        re.IGNORECASE,
    )
    JUDGMENT_CUE_PATTERN = re.compile(
        r"\b(supreme court|high court|judgment|judgement|case law|precedent|struck down|quashed|held)\b",
        re.IGNORECASE,
    )
    SECTION_QUERY_PATTERN = re.compile(
        r"\b(?:sections?|secs?\.?|u/s|articles?|arts?\.?)\s*(\d+[A-Z]?)\b",
        re.IGNORECASE,
    )

    def __init__(self, indexer: HybridIndexer):
        self.indexer = indexer

    @property
    def dense_encoder(self):
        return self.indexer.dense_encoder

    # -----------------------------------------------------------------
    # DIRECT DOCUMENT / HEADER RESOLUTION & AUTO HARD FILTERING
    # -----------------------------------------------------------------
    def build_pdf_url(
        self,
        doc_id: str,
        page_number: Optional[Union[int, str]] = 1,
        highlight: Optional[str] = None,
    ) -> str:
        """Generates the FastAPI PDF deep-link URL jumping straight to `#page=N` with optional yellow highlight."""
        import urllib.parse

        page_str = str(page_number or 1).strip()
        is_valid_pg = page_str.isdigit() and int(page_str) >= 1
        anchor = f"#page={page_str}" if is_valid_pg else ""
        params = {}
        if highlight and str(highlight).strip() and str(highlight).strip().lower() not in {"n/a", "none", "general"}:
            params["highlight"] = str(highlight).strip()[:80]
            if is_valid_pg:
                params["page"] = page_str
        q_str = f"?{urllib.parse.urlencode(params)}" if params else ""
        return f"/api/documents/{doc_id}/pdf{q_str}{anchor}"

    def resolve_document_or_header(
        self,
        query: str,
        limit: int = 5,
        min_score: float = 0.58,
    ) -> List[Dict[str, Any]]:
        """
        Checks SQLite `documents` and `document_headers` for matches to `query`.
        Attaches ready-to-render `pdf_url` links whenever a matching PDF exists.
        """
        matches = self.indexer.db.search_documents_and_headers(
            query=query,
            limit=limit,
            min_score=min_score,
        )
        enriched = []
        for m in matches:
            page = m.get("matched_page") or 1
            enriched.append({
                **m,
                "pdf_url": self.build_pdf_url(m["doc_id"], page),
            })
        return enriched

    def is_direct_document_request(self, query: str, matched_docs: List[Dict[str, Any]]) -> bool:
        """
        Determines if the user is primarily asking for a PDF file/header link
        (e.g. 'Mh-02 online src' or 'give me Consumer Protection Act pdf').
        """
        if not matched_docs:
            return False
        top = matched_docs[0]
        words = query.strip().split()
        # Short query naming a file/header OR explicit request for a PDF/link
        if top["match_score"] >= 0.85 and len(words) <= 6 and not self.SECTION_QUERY_PATTERN.search(query):
            return True
        if self.DIRECT_INTENT_PATTERN.search(query) and top["match_score"] >= 0.72:
            return True
        return False

    def resolve_allowed_doc_ids(
        self,
        source_filter: str = "all",
        act_filter: Optional[str] = None,
        court_filter: Optional[str] = None,
        year_filter: Optional[Union[str, int]] = None,
        doc_ids: Optional[List[str]] = None,
    ) -> Optional[Set[str]]:
        """
        Resolves explicit facet/act/document filters via SQLite into an exact `doc_id` set
        so both Qdrant (`MatchAny`) and BM25 apply identical deterministic hard filters.
        Returns `None` only when NO document-level filters are active.
        """
        has_specific_doc_facets = any([
            bool(doc_ids),
            bool(act_filter),
            bool(court_filter),
            bool(year_filter),
        ])
        if not has_specific_doc_facets:
            return None

        candidate_docs = self.indexer.db.list_documents(
            doc_type=source_filter if source_filter and source_filter != "all" else None
        )
        allowed: Set[str] = set()
        explicit_set = set(doc_ids) if doc_ids else None
        act_norm_needle = normalize_lookup_text(act_filter) if act_filter else ""
        act_raw_needle = (act_filter or "").lower().strip()
        court_needle = (court_filter or "").lower().strip()
        year_needle = str(year_filter).strip() if year_filter else ""

        for doc in candidate_docs:
            did = doc["doc_id"]
            if explicit_set is not None and did not in explicit_set:
                continue
            if act_filter:
                haystack_raw = f"{doc['file_name']} {doc['act_name']} {doc['display_name']}".lower()
                haystack_norm = doc.get("normalized_name", "")
                if act_raw_needle not in haystack_raw and (
                    not act_norm_needle or act_norm_needle not in haystack_norm
                ):
                    continue
            if court_filter:
                doc_court = (doc.get("court") or "").lower()
                if court_needle not in doc_court:
                    continue
            if year_filter:
                if str(doc.get("year") or "") != year_needle:
                    continue
            allowed.add(did)

        return allowed

    def _build_qdrant_filter(
        self,
        allowed_doc_ids: Optional[Set[str]] = None,
        source_filter: str = "all",
        section_filter: Optional[str] = None,
        court_filter: Optional[str] = None,
        year_filter: Optional[Union[str, int]] = None,
    ):
        """Constructs a native Qdrant `Filter` for hard pre-filtering before ANN search."""
        from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

        conditions = []
        if allowed_doc_ids is not None:
            conditions.append(
                FieldCondition(key="doc_id", match=MatchAny(any=sorted(allowed_doc_ids)))
            )
        if source_filter and source_filter != "all":
            conditions.append(
                FieldCondition(key="doc_type", match=MatchValue(value=source_filter))
            )
        if section_filter:
            sec_clean = str(section_filter).lower().replace("section", "").strip()
            conditions.append(
                FieldCondition(key="section_norm", match=MatchValue(value=sec_clean))
            )
        if court_filter:
            conditions.append(
                FieldCondition(key="court_norm", match=MatchValue(value=court_filter.lower().strip()))
            )
        if year_filter:
            conditions.append(
                FieldCondition(key="year", match=MatchValue(value=str(year_filter).strip()))
            )

        return Filter(must=conditions) if conditions else None

    def _matches_child_facets(
        self,
        child_doc: Dict[str, Any],
        allowed_doc_ids: Optional[Set[str]] = None,
        source_filter: str = "all",
        section_filter: Optional[str] = None,
        court_filter: Optional[str] = None,
        year_filter: Optional[Union[str, int]] = None,
    ) -> bool:
        """Evaluates identical hard filter constraints on BM25 child candidates."""
        meta = child_doc.get("metadata", {})
        if allowed_doc_ids is not None:
            if meta.get("doc_id") not in allowed_doc_ids:
                return False
        if source_filter and source_filter != "all":
            if meta.get("doc_type") != source_filter:
                return False
        if section_filter:
            sec_clean = str(section_filter).lower().replace("section", "").strip()
            doc_sec = str(meta.get("Section", "")).lower().replace("section", "").strip()
            if doc_sec != sec_clean:
                return False
        if court_filter:
            if court_filter.lower().strip() not in str(meta.get("Court", "")).lower():
                return False
        if year_filter:
            if str(meta.get("Year", "")).strip() != str(year_filter).strip():
                return False
        return True

    def infer_auto_hard_filters(
        self,
        query: str,
        explicit_doc_ids: Optional[List[str]] = None,
        explicit_act_filter: Optional[str] = None,
        explicit_source_filter: str = "all",
    ) -> Dict[str, Any]:
        """
        Determines if a query implicitly targets a specific document/header (e.g., 'Mh-02 online src')
        so we apply hard filtering automatically when the user didn't pick UI filters manually.
        """
        matched_docs = self.resolve_document_or_header(query, limit=5, min_score=0.58)
        auto_doc_ids = list(explicit_doc_ids) if explicit_doc_ids else None

        if (
            auto_doc_ids is None
            and not explicit_act_filter
            and explicit_source_filter == "all"
            and matched_docs
        ):
            top = matched_docs[0]
            # Apply automatic hard filter when there is a high-confidence doc/header match
            # and the user isn't asking for Supreme Court case law alongside an Act name.
            if top["match_score"] >= 0.80 and not (
                top["doc_type"] == "statute" and self.JUDGMENT_CUE_PATTERN.search(query)
            ):
                auto_doc_ids = [
                    m["doc_id"] for m in matched_docs
                    if m["match_score"] >= max(0.80, top["match_score"] - 0.08)
                ]

        return {
            "matched_docs": matched_docs,
            "auto_doc_ids": auto_doc_ids,
            "is_direct_doc_request": self.is_direct_document_request(query, matched_docs),
        }

    # -----------------------------------------------------------------
    # QDRANT + BM25 HYBRID RETRIEVAL & PARENT HYDRATION
    # -----------------------------------------------------------------
    def _top_k_indices(self, scores: np.ndarray, k: int) -> np.ndarray:
        """Returns indices of the top-k highest scores in descending order using O(N) argpartition."""
        n = len(scores)
        if n == 0 or k <= 0:
            return np.array([], dtype=np.int64)
        k_eff = min(k, n)
        if k_eff < n:
            part = np.argpartition(scores, -k_eff)[-k_eff:]
            return part[np.argsort(scores[part])[::-1]]
        return np.argsort(scores)[::-1]

    def _search_dense_numpy(
        self,
        query_vector: List[float],
        limit: int,
        allowed_indices: Optional[List[int]] = None,
    ) -> List[Dict[str, Any]]:
        """BLAS-accelerated exact cosine search over cached float32 dense_matrix (~15ms for 56k vectors)."""
        matrix = getattr(self.indexer, "dense_matrix", None)
        child_docs = getattr(self.indexer, "child_documents", [])
        if matrix is None or len(matrix) != len(child_docs) or len(child_docs) == 0:
            return []

        q = np.asarray(query_vector, dtype=np.float32)
        norm = float(np.linalg.norm(q))
        if norm > 0.0:
            q = q / norm

        if allowed_indices is not None:
            if not allowed_indices:
                return []
            idx_arr = np.asarray(allowed_indices, dtype=np.int64)
            sub_scores = matrix[idx_arr] @ q
            top_local = self._top_k_indices(sub_scores, limit)
            top_pairs = [(int(idx_arr[i]), float(sub_scores[i])) for i in top_local]
        else:
            scores = matrix @ q
            top_global = self._top_k_indices(scores, limit)
            top_pairs = [(int(i), float(scores[i])) for i in top_global]

        hits: List[Dict[str, Any]] = []
        for idx, score in top_pairs:
            c = child_docs[idx]
            meta = c.get("metadata", {})
            hits.append({
                "child_id": c.get("id"),
                "parent_id": c.get("parent_id") or meta.get("parent_id"),
                "raw_text": c.get("raw_text", ""),
                "child_type": c.get("child_type") or meta.get("child_type", "clause"),
                "start_page": meta.get("start_page") or meta.get("page_number") or 1,
                "score": score,
                "payload": meta,
            })
        return hits

    def search_dense(
        self,
        query_vector: List[float],
        limit: int,
        allowed_doc_ids: Optional[Set[str]] = None,
        source_filter: str = "all",
        section_filter: Optional[str] = None,
        court_filter: Optional[str] = None,
        year_filter: Optional[Union[str, int]] = None,
        allowed_indices: Optional[List[int]] = None,
    ) -> List[Dict[str, Any]]:
        """Executes dense vector search using fast NumPy BLAS cache when available, else Qdrant."""
        matrix = getattr(self.indexer, "dense_matrix", None)
        child_docs = getattr(self.indexer, "child_documents", [])

        if matrix is not None and len(matrix) == len(child_docs) and len(child_docs) > 0:
            has_any_filter = (
                allowed_doc_ids is not None
                or bool(section_filter)
                or (source_filter and source_filter != "all")
                or bool(court_filter)
                or bool(year_filter)
            )
            eff_indices = allowed_indices
            if has_any_filter and eff_indices is None:
                eff_indices = [
                    idx for idx, c in enumerate(child_docs)
                    if self._matches_child_facets(
                        c,
                        allowed_doc_ids=allowed_doc_ids,
                        source_filter=source_filter,
                        section_filter=section_filter,
                        court_filter=court_filter,
                        year_filter=year_filter,
                    )
                ]
            return self._search_dense_numpy(
                query_vector=query_vector,
                limit=limit,
                allowed_indices=eff_indices if has_any_filter else None,
            )

        qdrant_filter = self._build_qdrant_filter(
            allowed_doc_ids=allowed_doc_ids,
            source_filter=source_filter,
            section_filter=section_filter,
            court_filter=court_filter,
            year_filter=year_filter,
        )
        return self._search_qdrant(
            query_vector=query_vector,
            limit=limit,
            qdrant_filter=qdrant_filter,
        )

    def _search_qdrant(
        self,
        query_vector: List[float],
        limit: int,
        qdrant_filter: Any = None,
    ) -> List[Dict[str, Any]]:
        """Executes dense vector search in Qdrant with optional native payload filter."""
        client = self.indexer.qdrant_client
        if not client.collection_exists(self.indexer.collection_name):
            return []

        response = client.query_points(
            collection_name=self.indexer.collection_name,
            query=query_vector,
            query_filter=qdrant_filter,
            limit=limit,
            with_payload=True,
        )
        points = getattr(response, "points", response)
        hits = []
        for pt in points:
            payload = getattr(pt, "payload", {}) or {}
            hits.append({
                "child_id": payload.get("child_id"),
                "parent_id": payload.get("parent_id"),
                "raw_text": payload.get("raw_text", ""),
                "child_type": payload.get("child_type", "clause"),
                "start_page": payload.get("start_page", 1),
                "score": float(getattr(pt, "score", 0.0) or 0.0),
                "payload": payload,
            })
        return hits

    def _hydrate_parents(
        self,
        sorted_parents: List[tuple],
        parent_matched_children: Dict[str, Dict[str, Any]],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        """Hydrates top parent IDs from SQLite (with in-memory fallback) and attaches PDF deep-links."""
        top_pids = [pid for pid, _ in sorted_parents[:top_k]]
        hydrated_map = self.indexer.db.get_parent_chunks_by_ids(top_pids)

        # Fallback to in-memory parent_documents if needed
        mem_parents = getattr(self.indexer, "parent_documents", {})

        results: List[Dict[str, Any]] = []
        for pid, score in sorted_parents[:top_k]:
            parent_doc = hydrated_map.get(pid) or mem_parents.get(pid)
            if not parent_doc:
                continue

            parent_copy = dict(parent_doc)
            meta = dict(parent_copy.get("metadata", {}))
            best_child = parent_matched_children.get(pid, {})
            doc_id = parent_copy.get("doc_id") or meta.get("doc_id")
            start_page = meta.get("start_page") or meta.get("page_number") or 1

            meta["pdf_url"] = self.build_pdf_url(doc_id, start_page) if doc_id else ""
            parent_copy["metadata"] = meta
            parent_copy["matched_child_snippet"] = best_child.get("raw_text", "")
            parent_copy["matched_child_type"] = best_child.get("child_type", "clause")
            parent_copy["retrieval_score"] = float(score)
            parent_copy["pdf_url"] = meta["pdf_url"]
            results.append(parent_copy)

        return results

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        rrf_k: int = 60,
        source_filter: str = "all",
        act_filter: Optional[str] = None,
        court_filter: Optional[str] = None,
        year_filter: Optional[Union[str, int]] = None,
        section_filter: Optional[str] = None,
        doc_ids: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Executes hard-filtered Hybrid Search (Qdrant/BLAS Dense + BM25 Sparse) over Child Chunks,
        fuses via RRF, and hydrates complete Parent Statutory Sections / Judgments from SQLite.
        """
        child_docs = getattr(self.indexer, "child_documents", [])

        # 1. Resolve hard filter doc_id set
        allowed_doc_ids = self.resolve_allowed_doc_ids(
            source_filter=source_filter,
            act_filter=act_filter,
            court_filter=court_filter,
            year_filter=year_filter,
            doc_ids=doc_ids,
        )
        if allowed_doc_ids is not None and len(allowed_doc_ids) == 0:
            print(" -> Hard pre-filter matched 0 documents. Returning empty result.")
            return []

        has_any_filter = (
            allowed_doc_ids is not None
            or bool(section_filter)
            or (source_filter and source_filter != "all")
            or bool(court_filter)
            or bool(year_filter)
        )

        # 2. Sparse BM25 Search with hard mask
        bm25_hits: List[Dict[str, Any]] = []
        num_candidates = max(top_k * 4, 30)
        allowed_indices: Optional[List[int]] = None

        if has_any_filter and child_docs:
            allowed_indices = [
                idx for idx, c in enumerate(child_docs)
                if self._matches_child_facets(
                    c,
                    allowed_doc_ids=allowed_doc_ids,
                    source_filter=source_filter,
                    section_filter=section_filter,
                    court_filter=court_filter,
                    year_filter=year_filter,
                )
            ]

        if self.indexer.bm25_index is not None and child_docs:
            if not has_any_filter or allowed_indices:
                tokenized_query = tokenize_legal_text(query)
                bm25_scores = np.array(
                    self.indexer.bm25_index.get_scores(tokenized_query),
                    dtype=float,
                    copy=True,
                )
                if has_any_filter and allowed_indices is not None:
                    mask = np.ones(len(bm25_scores), dtype=bool)
                    mask[allowed_indices] = False
                    bm25_scores[mask] = -1e9

                sorted_idx = self._top_k_indices(bm25_scores, num_candidates)
                for idx in sorted_idx:
                    if bm25_scores[idx] <= -1e8:
                        continue
                    c = child_docs[int(idx)]
                    bm25_hits.append({
                        "child_id": c.get("id"),
                        "parent_id": c.get("parent_id") or c.get("metadata", {}).get("parent_id"),
                        "raw_text": c.get("raw_text", ""),
                        "child_type": c.get("child_type", "clause"),
                    })

        # 3. Dense Search (Fast BLAS cache when available, else native Qdrant hard filter)
        query_vector = self.dense_encoder.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True
        )[0].tolist()
        dense_hits = self.search_dense(
            query_vector=query_vector,
            limit=num_candidates,
            allowed_doc_ids=allowed_doc_ids,
            source_filter=source_filter,
            section_filter=section_filter,
            court_filter=court_filter,
            year_filter=year_filter,
            allowed_indices=allowed_indices,
        )

        # 4. Child-Level RRF + Parent Aggregation
        rrf_by_child: Dict[str, float] = {}
        child_meta_map: Dict[str, Dict[str, Any]] = {}

        for rank, hit in enumerate(bm25_hits):
            cid = hit.get("child_id")
            if not cid:
                continue
            rrf_by_child[cid] = rrf_by_child.get(cid, 0.0) + (1.0 / (rrf_k + rank + 1))
            child_meta_map[cid] = hit

        for rank, hit in enumerate(dense_hits):
            cid = hit.get("child_id")
            if not cid:
                continue
            rrf_by_child[cid] = rrf_by_child.get(cid, 0.0) + (1.0 / (rrf_k + rank + 1))
            if cid not in child_meta_map:
                child_meta_map[cid] = hit

        sorted_children = sorted(rrf_by_child.items(), key=lambda x: x[1], reverse=True)

        parent_scores: Dict[str, float] = {}
        parent_matched_children: Dict[str, Dict[str, Any]] = {}
        for cid, child_rrf in sorted_children:
            c_info = child_meta_map[cid]
            pid = c_info.get("parent_id")
            if not pid:
                continue
            if pid not in parent_scores:
                parent_scores[pid] = child_rrf
                parent_matched_children[pid] = c_info
            else:
                # Multi-clause match boost when multiple sub-clauses of same section hit
                parent_scores[pid] += child_rrf * 0.4

        sorted_parents = sorted(parent_scores.items(), key=lambda x: x[1], reverse=True)
        return self._hydrate_parents(sorted_parents, parent_matched_children, top_k=top_k)
