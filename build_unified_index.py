"""
Unified Multi-Source Ingestion & Indexing Pipeline:
Combines Indian Bare Acts (Statutes), General Legal PDFs, and Supreme Court Judgments
into SQLite (Documents, Headers, Parent Sections), Qdrant (Child Vectors + Payloads),
and BM25 (Lexical Search).
"""

import argparse
from config import BASE_PDF_DIR
from court_judgment_loader import CourtJudgmentLoader
from indexing import HybridIndexer
from injection import Ingestion


def build_unified_database(include_judgments: bool = True, max_judgments: int = 30) -> HybridIndexer:
    print("=" * 65)
    print(" STEP 1: PARSING PDFs IN 'law books/' (PARENT-CHILD + HEADERS)")
    print("=" * 65)
    act_ingestor = Ingestion()
    acts_data = act_ingestor.load_and_parse_folder(BASE_PDF_DIR)

    all_documents = list(acts_data["documents"])
    all_headers = dict(acts_data["headers_by_doc"])
    unified_parents = dict(acts_data["parents"])
    unified_children = list(acts_data["children"])

    if include_judgments:
        print("\n" + "=" * 65)
        print(" STEP 2: PARSING SUPREME COURT JUDGMENTS (PRECEDENTS)")
        print("=" * 65)
        judgment_loader = CourtJudgmentLoader()
        judgment_data = judgment_loader.parse_judgments(max_cases=max_judgments)
        all_documents.extend(judgment_data["documents"])
        all_headers.update(judgment_data["headers_by_doc"])
        unified_parents.update(judgment_data["parents"])
        unified_children.extend(judgment_data["children"])

    unified_data = {
        "documents": all_documents,
        "headers_by_doc": all_headers,
        "parents": unified_parents,
        "children": unified_children,
    }
    print(
        f"\n-> Unified Corpus Total: {len(all_documents)} Docs | "
        f"{len(unified_parents)} Parents | {len(unified_children)} Child Chunks."
    )

    print("\n" + "=" * 65)
    print(" STEP 3: BUILDING SQLITE + QDRANT + BM25 INDEXES")
    print("=" * 65)
    indexer = HybridIndexer()
    indexer.build_indexes(unified_data, recreate_collection=True)
    indexer.save_indexes()

    stats = indexer.db.get_corpus_stats()
    print(f"-> SQLite Stats: {stats}")
    print("-> Unified Qdrant + BM25 + SQLite build complete!")
    return indexer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build unified Legal RAG Qdrant + SQLite + BM25 index.")
    parser.add_argument("--skip-judgments", action="store_true", help="Index only local PDFs without downloading HF judgments.")
    parser.add_argument("--max-judgments", type=int, default=30, help="Maximum Supreme Court cases to index.")
    args = parser.parse_args()

    build_unified_database(
        include_judgments=not args.skip_judgments,
        max_judgments=args.max_judgments,
    )
