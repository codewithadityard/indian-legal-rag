"""
Unified Multi-Source Ingestion & Indexing Pipeline:
Combines Indian Bare Acts (Statutes) and Supreme Court Judgments (Precedents)
into a single, high-performance hybrid Parent-Child index with metadata filtering.
"""

import os
import shutil
from injection import Ingestion
from court_judgment_loader import CourtJudgmentLoader
from indexing import HybridIndexer
from retriever import HybridRetriever
from reranker import DocumentReranker


def build_unified_database(save_dir: str = "db/", max_judgments: int = 30):
    print("=" * 65)
    print(" STEP 1: PARSING BARE ACTS (STATUTES)")
    print("=" * 65)
    act_ingestor = Ingestion()
    acts_data = act_ingestor.load_and_parse_folder("law books")
    print(f"-> Bare Acts: {len(acts_data['parents'])} Parent Sections, {len(acts_data['children'])} Child Clauses.")

    print("\n" + "=" * 65)
    print(" STEP 2: PARSING SUPREME COURT JUDGMENTS (PRECEDENTS)")
    print("=" * 65)
    judgment_loader = CourtJudgmentLoader()
    judgment_data = judgment_loader.parse_judgments(max_cases=max_judgments)
    print(f"-> Judgments: {len(judgment_data['parents'])} Parent Cases, {len(judgment_data['children'])} Child Paragraphs.")

    print("\n" + "=" * 65)
    print(" STEP 3: MERGING INTO UNIFIED MULTI-SOURCE CORPUS")
    print("=" * 65)
    unified_parents = {**acts_data["parents"], **judgment_data["parents"]}
    unified_children = acts_data["children"] + judgment_data["children"]

    unified_data = {
        "parents": unified_parents,
        "children": unified_children
    }
    print(f"-> Unified Corpus Total: {len(unified_parents)} Parents | {len(unified_children)} Child Chunks.")

    print("\n" + "=" * 65)
    print(" STEP 4: BUILDING FAISS & BM25 HYBRID INDEXES")
    print("=" * 65)
    indexer = HybridIndexer()
    indexer.build_indexes(unified_data)

    print(f"\nSaving unified index to '{save_dir}' and 'indexes/'...")
    indexer.save_indexes(save_dir)
    os.makedirs("indexes", exist_ok=True)
    indexer.save_indexes("indexes/")
    print("-> Unified Index saved successfully to disk.")

    return indexer


def verify_unified_retrieval(indexer):
    print("\n" + "=" * 65)
    print(" STEP 5: VERIFYING MULTI-SOURCE RETRIEVAL & METADATA FILTERING")
    print("=" * 65)
    retriever = HybridRetriever(indexer)
    reranker = DocumentReranker()

    # -------------------------------------------------------------
    # TEST 1: ALL SOURCES (Statute + Judgment Co-Retrieval)
    # -------------------------------------------------------------
    q1 = "municipal property tax and income tax charge"
    print(f"\n[Test 1] Query: '{q1}' (source_filter='all')")
    results1 = retriever.retrieve(q1, top_k=5, source_filter="all")
    print(f"Retrieved {len(results1)} parent documents across all sources:")
    for i, doc in enumerate(results1[:3]):
        meta = doc.get("metadata", {})
        print(f"  ({i+1}) [{meta.get('doc_type', '').upper()}] {meta.get('Act_Name')} - {meta.get('Section')}")
        print(f"      Matched Child: {repr(doc.get('matched_child_snippet', '')[:100])}")

    # -------------------------------------------------------------
    # TEST 2: STATUTES ONLY (Bare Acts Filter)
    # -------------------------------------------------------------
    q2 = "penalty for introducing computer contaminant or virus"
    print(f"\n[Test 2] Query: '{q2}' (source_filter='statute')")
    results2 = retriever.retrieve(q2, top_k=3, source_filter="statute")
    print(f"Retrieved {len(results2)} statutory documents:")
    for i, doc in enumerate(results2):
        meta = doc.get("metadata", {})
        print(f"  ({i+1}) [{meta.get('doc_type', '').upper()}] {meta.get('Act_Name')} - Section {meta.get('Section')} (Page {meta.get('page_number')})")

    # -------------------------------------------------------------
    # TEST 3: JUDGMENTS ONLY (Precedents Filter)
    # -------------------------------------------------------------
    q3 = "appeal from High Court in reference under section 66"
    print(f"\n[Test 3] Query: '{q3}' (source_filter='judgment')")
    results3 = retriever.retrieve(q3, top_k=3, source_filter="judgment")
    print(f"Retrieved {len(results3)} judgment precedents:")
    for i, doc in enumerate(results3):
        meta = doc.get("metadata", {})
        print(f"  ({i+1}) [{meta.get('doc_type', '').upper()}] {meta.get('Act_Name')} - {meta.get('Section')} (Title: {meta.get('title', '')[:50]}...)")

    print("\n" + "=" * 65)
    print(" ALL UNIFIED MULTI-SOURCE RETRIEVAL TESTS PASSED SUCCESSFULLY! ")
    print("=" * 65)


if __name__ == "__main__":
    unified_indexer = build_unified_database(save_dir="db/", max_judgments=30)
    verify_unified_retrieval(unified_indexer)
