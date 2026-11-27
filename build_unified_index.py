"""
Unified Multi-Source Ingestion & Indexing Pipeline:
Combines Indian Bare Acts (Statutes), General Legal PDFs, Supreme Court Judgments,
and Pre-Embedded 384-dim Law Notes (`law_Notes_local`) into SQLite (Documents,
Headers, Parent Sections), Local On-Disk Qdrant (`qdrant_storage/`), and BM25.
"""

import argparse
from config import BASE_PDF_DIR
from court_judgment_loader import CourtJudgmentLoader
from indexing import HybridIndexer
from injection import Ingestion
from law_notes_loader import LawNotesLocalLoader


def _attach_cached_faiss_vectors(children: list) -> int:
    """Reuses 384-dim BAAI/bge-small-en-v1.5 embeddings from indexes/dense.faiss when raw_text matches."""
    import os
    import pickle

    faiss_path = "indexes/dense.faiss"
    pkl_path = "indexes/sparse_and_docs.pkl"
    if not (os.path.exists(faiss_path) and os.path.exists(pkl_path)):
        return 0
    try:
        import faiss

        with open(pkl_path, "rb") as f:
            cached_data = pickle.load(f)
        cached_children = cached_data.get("child_docs", [])
        idx = faiss.read_index(faiss_path)
        if idx.ntotal != len(cached_children) or idx.d != 384:
            return 0
        vecs = idx.reconstruct_n(0, idx.ntotal)
        by_raw = {
            c.get("raw_text", "").strip(): vecs[i]
            for i, c in enumerate(cached_children)
            if c.get("raw_text")
        }
        reused = 0
        for c in children:
            raw = c.get("raw_text", "").strip()
            if raw and raw in by_raw:
                c["_vector"] = by_raw[raw].tolist()
                reused += 1
        print(f"-> Reused {reused}/{len(children)} pre-computed 384-dim vectors from '{faiss_path}'.")
        return reused
    except Exception as exc:
        print(f"Info: Could not load cached FAISS vectors ({exc}). Will encode on CPU.")
        return 0


def build_unified_database(
    include_judgments: bool = True,
    max_judgments: int = 30,
    include_law_notes: bool = True,
    qdrant_import_url: str = "http://localhost:6333",
    law_notes_collection: str = "law_Notes_local",
    max_law_notes: int = 0,
) -> HybridIndexer:
    print("=" * 65)
    print(" STEP 1: PARSING PDFs IN 'law books/' (PARENT-CHILD + HEADERS)")
    print("=" * 65)
    act_ingestor = Ingestion()
    acts_data = act_ingestor.load_and_parse_folder(BASE_PDF_DIR)
    _attach_cached_faiss_vectors(acts_data["children"])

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

    if include_law_notes:
        print("\n" + "=" * 65)
        print(f" STEP 3: IMPORTING 384-DIM '{law_notes_collection}' FROM {qdrant_import_url}")
        print("=" * 65)
        notes_loader = LawNotesLocalLoader(
            qdrant_url=qdrant_import_url,
            collection_name=law_notes_collection,
        )
        if notes_loader.is_available():
            notes_data = notes_loader.load_and_convert(
                max_points=max_law_notes if max_law_notes > 0 else None
            )
            all_documents.extend(notes_data["documents"])
            all_headers.update(notes_data["headers_by_doc"])
            unified_parents.update(notes_data["parents"])
            unified_children.extend(notes_data["children"])
        else:
            print(f"Warning: {qdrant_import_url}/collections/{law_notes_collection} not reachable. Skipping.")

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
    print(" STEP 4: BUILDING UNIFIED SQLITE + ON-DISK QDRANT + BM25 INDEXES")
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
    parser.add_argument("--skip-judgments", action="store_true", help="Skip Supreme Court judgments.")
    parser.add_argument("--max-judgments", type=int, default=30, help="Maximum Supreme Court cases to index.")
    parser.add_argument("--skip-law-notes", action="store_true", help="Skip importing law_Notes_local.")
    parser.add_argument("--max-law-notes", type=int, default=0, help="Max points from law_Notes_local (0 = all 40,500).")
    args = parser.parse_args()

    build_unified_database(
        include_judgments=not args.skip_judgments,
        max_judgments=args.max_judgments,
        include_law_notes=not args.skip_law_notes,
        max_law_notes=args.max_law_notes,
    )
