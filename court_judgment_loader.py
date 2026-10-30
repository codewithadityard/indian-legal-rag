"""
Court Judgment Ingestion Adapter:
Loads real Indian Supreme Court judgments, decomposes them into
Parent-Child chunks, and integrates with the HybridIndexer.
"""

import re
from typing import Dict, List, Optional
from datasets import load_dataset


class CourtJudgmentLoader:
    def __init__(self, dataset_name: str = "rishiai/indian-court-judgements-and-its-summaries"):
        self.dataset_name = dataset_name
        self.dataset = None

    def load_dataset(self):
        """Loads and caches the open Indian court judgments dataset."""
        print(f"Loading Indian Court Judgments from Hugging Face ({self.dataset_name})...")
        self.dataset = load_dataset(self.dataset_name, split="train")
        print(self.dataset)
        print(f"-> Successfully accessed {len(self.dataset)} total Supreme Court judgments!")
        return self.dataset

    def parse_judgments(self, max_cases: int = 25) -> Dict:
        """
        Parses `max_cases` judgments into:
        1. Parent Case Documents (full text + metadata + summary)
        2. Child Paragraph Chunks (fine-grained paragraphs + summary chunk)
        """
        if self.dataset is None:
            self.load_dataset()

        parent_map = {}
        all_children = []

        print(f"\nProcessing {max_cases} Supreme Court judgments into Parent-Child chunks...")

        for idx, item in enumerate(self.dataset):
            if idx >= max_cases:
                break

            case_id = str(item.get("ID", idx + 1))
            judgment_text = item.get("Judgment", "").strip()
            summary_text = item.get("Summary", "").strip()

            # Extract title / appeal line if present
            first_line = judgment_text.split("\n")[0][:120].strip()
            title = first_line if first_line else f"Supreme Court Case #{case_id}"

            parent_id = f"sc_judgment_{case_id}"

            # ---------------------------------------------------------
            # 1. PARENT DOCUMENT (Full Judgment & Case Metadata)
            # ---------------------------------------------------------
            parent_doc = {
                "id": parent_id,
                "doc_type": "judgment",
                "text": judgment_text,
                "summary": summary_text,
                "metadata": {
                    "Act_Name": "Supreme Court of India",
                    "File_Name": f"SC_Case_{case_id}",
                    "Section": f"Case #{case_id}",
                    "Chapter": "Judicial Precedent",
                    "page_number": "N/A",
                    "title": title,
                    "doc_type": "judgment",
                    "case_id": case_id
                }
            }
            parent_map[parent_id] = parent_doc

            # ---------------------------------------------------------
            # 2. CHILD CHUNK A: Case Summary (High-Density Ratio Chunk)
            # ---------------------------------------------------------
            if summary_text:
                summary_child_id = f"{parent_id}_c_summary"
                summary_header = f"[Supreme Court of India | Case #{case_id}: {title} | Legal Ratio Summary]\n"
                all_children.append({
                    "id": summary_child_id,
                    "parent_id": parent_id,
                    "child_type": "ratio_summary",
                    "raw_text": summary_text,
                    "text": summary_header + summary_text,
                    "metadata": {
                        **parent_doc["metadata"],
                        "parent_id": parent_id,
                        "child_id": summary_child_id,
                        "child_type": "ratio_summary"
                    }
                })

            # ---------------------------------------------------------
            # 3. CHILD CHUNKS B: Paragraph Windows (200-400 words)
            # ---------------------------------------------------------
            # Split judgment text on double-newlines or paragraph boundaries
            raw_paragraphs = [p.strip() for p in re.split(r"\n\s*\n|\.\s{2,}", judgment_text) if len(p.strip()) > 100]

            for c_idx, para in enumerate(raw_paragraphs[:15]):  # Keep top 15 key paragraphs per case
                child_id = f"{parent_id}_c{c_idx}"
                header = f"[Supreme Court of India | Case #{case_id} | Paragraph {c_idx + 1}]\n"
                all_children.append({
                    "id": child_id,
                    "parent_id": parent_id,
                    "child_type": "judgment_paragraph",
                    "raw_text": para,
                    "text": header + para,
                    "metadata": {
                        **parent_doc["metadata"],
                        "parent_id": parent_id,
                        "child_id": child_id,
                        "child_type": "judgment_paragraph"
                    }
                })

        print(f"-> Judgment Ingestion Complete! Extracted {len(parent_map)} Parent Judgments and {len(all_children)} granular Child Chunks.")
        return {
            "parents": parent_map,
            "children": all_children
        }


# =====================================================================
# VERIFICATION & RETRIEVAL TEST SCRIPT
# =====================================================================
if __name__ == "__main__":
    from indexing import HybridIndexer
    from retriever import HybridRetriever
    from reranker import DocumentReranker

    loader = CourtJudgmentLoader()
    # Ingest 15 sample Supreme Court cases
    data = loader.parse_judgments(max_cases=15)

    print("\n" + "=" * 60)
    print("1. CHECKING EXTRACTED DATA STRUCTURE:")
    sample_pid = list(data["parents"].keys())[0]
    sample_parent = data["parents"][sample_pid]
    print(f"Sample Parent ID: {sample_pid}")
    print(f"Title: {sample_parent['metadata']['title']}")
    print(f"Summary Preview:\n{sample_parent['summary'][:300]}...")
    print(f"\nTotal Child Chunks: {len(data['children'])}")
    print(f"Sample Child [0] Preview:\n{data['children'][0]['text'][:250]}...")

    print("\n" + "=" * 60)
    print("2. BUILDING FAISS & BM25 INDEX OVER JUDGMENTS:")
    indexer = HybridIndexer()
    indexer.build_indexes(data)

    print("\n" + "=" * 60)
    print("3. TESTING RETRIEVAL ACROSS SUPREME COURT PRECEDENTS:")
    retriever = HybridRetriever(indexer)
    reranker = DocumentReranker()

    test_queries = [
        "property tax charge under municipal act",
        "income tax appeal and reference under section 66"
    ]

    for q in test_queries:
        print(f"\nQuery: '{q}'")
        results = retriever.retrieve(q, top_k=3)
        print(f"Retrieved {len(results)} parent judgments.")
        for idx, doc in enumerate(results):
            meta = doc["metadata"]
            print(f"  [{idx+1}] {meta.get('Act_Name')} - {meta.get('Section')} (Title: {meta.get('title')[:60]}...)")
            print(f"      Matched Child: {repr(doc.get('matched_child_snippet', '')[:120])}")
            print(f"      Score: {doc.get('retrieval_score', 0):.4f}")

        # Re-rank test
        reranked = reranker.rerank(q, results, top_k=2)
        print(f"  -> Top Reranked Case: {reranked[0]['metadata'].get('Section')}")
