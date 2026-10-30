import re
from typing import List, Dict, Optional, Union
import numpy as np
import faiss
from indexing import HybridIndexer


class HybridRetriever:
    def __init__(self, indexer: HybridIndexer):
        self.indexer = indexer
        self.dense_encoder = indexer.dense_encoder

    def _extract_doc_meta_fields(self, meta: dict) -> dict:
        """
        Extracts normalized act_name, court, year, and doc_type from document metadata.
        Supports both pre-indexed metadata and dynamic extraction from filenames/titles.
        """
        doc_type = meta.get("doc_type")
        act_name = meta.get("Act_Name", "")
        file_name = meta.get("File_Name", "")
        title = meta.get("title", "")
        
        # Determine Court
        court = meta.get("Court")
        if not court:
            if doc_type == "judgment" or "supreme court" in act_name.lower():
                court = "Supreme Court of India"
            elif "high court" in title.lower() or "high court" in act_name.lower():
                court = "High Court"
            else:
                court = "Parliament / Central Legislation"

        # Determine Year
        year = meta.get("Year")
        if not year or year == "N/A":
            full_context = f"{file_name} {act_name} {title}"
            m = re.search(r'(18\d{2}|19\d{2}|20\d{2})', full_context)
            if m:
                year = m.group(1)
            elif "special_marriage" in full_context.lower():
                year = "1954"
            else:
                year = "N/A"

        # Determine Doc Type
        if not doc_type:
            doc_type = "judgment" if ("sc_case" in file_name.lower() or "supreme court" in act_name.lower()) else "statute"

        return {
            "act_name": act_name,
            "file_name": file_name,
            "court": court,
            "year": str(year),
            "doc_type": doc_type
        }

    def matches_facets(
        self,
        meta: dict,
        source_filter: str = "all",
        act_filter: Optional[str] = None,
        court_filter: Optional[str] = None,
        year_filter: Optional[Union[str, int]] = None
    ) -> bool:
        """Evaluates whether a document chunk matches the active metadata pre-filters."""
        doc_fields = self._extract_doc_meta_fields(meta)

        # 1. Source filter ('all', 'statute', 'judgment')
        if source_filter and source_filter != "all":
            if doc_fields["doc_type"] != source_filter:
                return False

        # 2. Act_Name filter (case-insensitive substring)
        if act_filter:
            act_needle = act_filter.lower().strip()
            if act_needle not in doc_fields["act_name"].lower() and act_needle not in doc_fields["file_name"].lower():
                return False

        # 3. Court filter (e.g. 'Supreme Court', 'High Court', 'Parliament')
        if court_filter:
            court_needle = court_filter.lower().strip()
            if court_needle not in doc_fields["court"].lower():
                return False

        # 4. Year filter (e.g. 2000, '2013', '1949')
        if year_filter:
            year_needle = str(year_filter).strip()
            if year_needle != doc_fields["year"]:
                return False

        return True

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        rrf_k: int = 60,
        return_parents: bool = True,
        source_filter: str = "all",                # 'all', 'statute', or 'judgment'
        act_filter: Optional[str] = None,          # e.g., 'IT Act', 'Arbitration', 'A2013-18'
        court_filter: Optional[str] = None,        # e.g., 'Supreme Court', 'High Court'
        year_filter: Optional[Union[str, int]] = None  # e.g., 2000, 1996, '1949'
    ) -> List[Dict]:
        """
        Executes true Pre-Metadata Filtering (Faceted Search) across Child Chunks
        before dense vector search and sparse keyword search run.
        Resolves and deduplicates top results back to complete Parent Statutory Sections / Case Judgments.
        """
        child_docs = getattr(self.indexer, "child_documents", []) or self.indexer.documents
        parent_map = getattr(self.indexer, "parent_documents", {})

        # -------------------------------------------------------------
        # STEP 1: PRE-FILTER EVALUATION (Faceted Search Mask)
        # -------------------------------------------------------------
        has_facets = (
            (source_filter and source_filter != "all") or
            bool(act_filter) or
            bool(court_filter) or
            bool(year_filter)
        )

        allowed_indices = None
        if has_facets and child_docs:
            allowed_indices = [
                idx for idx, doc in enumerate(child_docs)
                if self.matches_facets(doc.get("metadata", {}), source_filter, act_filter, court_filter, year_filter)
            ]
            if not allowed_indices:
                print(f" -> Pre-filter yielded 0 matching candidate documents. Returning empty result.")
                return []
            print(f" -> Faceted Pre-filter narrowed search to {len(allowed_indices)} / {len(child_docs)} child chunks.")

        num_candidates = min(
            len(allowed_indices) if allowed_indices is not None else len(child_docs),
            max(top_k * 4, 30)
        )

        # -------------------------------------------------------------
        # STEP 2: SPARSE RETRIEVAL (BM25 with Pre-Filter Mask)
        # -------------------------------------------------------------
        tokenized_query = query.lower().split()
        bm25_scores = np.array(self.indexer.bm25_index.get_scores(tokenized_query), copy=True)
        
        if allowed_indices is not None:
            # Mask out non-matching document scores so they cannot be selected
            mask = np.ones(len(bm25_scores), dtype=bool)
            mask[allowed_indices] = False
            bm25_scores[mask] = -1e9

        sparse_top_indices = np.argsort(bm25_scores)[::-1][:num_candidates]
        sparse_top_indices = [idx for idx in sparse_top_indices if bm25_scores[idx] > -1e8]

        # -------------------------------------------------------------
        # STEP 3: DENSE RETRIEVAL (FAISS with IDSelectorArray Pre-Filter)
        # -------------------------------------------------------------
        query_vector = self.dense_encoder.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_vector)

        if allowed_indices is not None:
            sel = faiss.IDSelectorArray(np.array(allowed_indices, dtype=np.int64))
            search_params = faiss.SearchParameters(sel=sel)
            distances, dense_top_indices_2d = self.indexer.faiss_index.search(
                query_vector, num_candidates, params=search_params
            )
        else:
            distances, dense_top_indices_2d = self.indexer.faiss_index.search(query_vector, num_candidates)

        dense_top_indices = [idx for idx in dense_top_indices_2d[0] if idx >= 0]

        # -------------------------------------------------------------
        # STEP 4: RECIPROCAL RANK FUSION (RRF at Child Level)
        # -------------------------------------------------------------
        rrf_scores = {}

        for rank, child_idx in enumerate(sparse_top_indices):
            rrf_scores[child_idx] = rrf_scores.get(child_idx, 0.0) + (1.0 / (rrf_k + rank + 1))

        for rank, child_idx in enumerate(dense_top_indices):
            rrf_scores[child_idx] = rrf_scores.get(child_idx, 0.0) + (1.0 / (rrf_k + rank + 1))

        sorted_child_indices = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)

        # -------------------------------------------------------------
        # STEP 5: PARENT RESOLUTION & SCORE AGGREGATION
        # -------------------------------------------------------------
        if return_parents and parent_map and child_docs:
            parent_scores = {}
            parent_matched_children = {}

            for child_idx, child_rrf in sorted_child_indices:
                if child_idx >= len(child_docs):
                    continue
                child_doc = child_docs[child_idx]
                parent_id = child_doc.get("parent_id")

                if parent_id and parent_id in parent_map:
                    if parent_id not in parent_scores:
                        parent_scores[parent_id] = child_rrf
                        parent_matched_children[parent_id] = child_doc
                    else:
                        # Multi-clause match boost
                        parent_scores[parent_id] += child_rrf * 0.4
                else:
                    fallback_id = f"child_{child_idx}"
                    parent_scores[fallback_id] = child_rrf
                    parent_matched_children[fallback_id] = child_doc

            # Sort resolved parents by score
            sorted_parents = sorted(parent_scores.items(), key=lambda item: item[1], reverse=True)

            fused_documents = []
            for pid, score in sorted_parents[:top_k]:
                if pid in parent_map:
                    parent_doc = dict(parent_map[pid])
                    best_child = parent_matched_children[pid]
                    doc_meta = self._extract_doc_meta_fields(parent_doc["metadata"])
                    parent_doc["metadata"]["Court"] = doc_meta["court"]
                    parent_doc["metadata"]["Year"] = doc_meta["year"]
                    parent_doc["matched_child_snippet"] = best_child.get("raw_text", "")
                    parent_doc["matched_child_type"] = best_child.get("child_type", "clause")
                    parent_doc["retrieval_score"] = score
                    fused_documents.append(parent_doc)
                else:
                    fused_documents.append(parent_matched_children[pid])

            return fused_documents

        # Legacy fallback
        fused_documents = []
        for doc_idx, score in sorted_child_indices[:top_k]:
            if doc_idx < len(self.indexer.documents):
                fused_documents.append(self.indexer.documents[doc_idx])

        return fused_documents



    