"""
Hybrid Parent-Child Indexer (Qdrant + BM25 + SQLite).

Architecture:
1. SQLite (`LegalDatabase`) stores Documents, Extracted Headers, and full Parent Sections.
2. Qdrant stores normalized dense embeddings of fine-grained Child Chunks alongside
   indexed metadata payloads for true hard pre-filtering (`doc_id`, `file_name`, `doc_type`,
   `act_name_norm`, `section_norm`, `court`, `year`).
3. BM25 (`BM25Okapi`) stores legal-tokenized child chunks for exact statutory citation,
   section number, and document-code lexical matching.

Supports both full corpus builds and incremental single-PDF additions/deletions
without wiping existing indexed documents.
"""

import os
import pickle
import re
import uuid
from typing import Any, Dict, List, Optional

from config import (
    BM25_INDEX_PATH,
    EMBEDDING_MODEL,
    QDRANT_COLLECTION,
    QDRANT_PATH,
    SQLITE_DB_PATH,
    get_friendly_act_name,
    normalize_lookup_text,
)
from database import LegalDatabase, make_doc_id


def tokenize_legal_text(text: str) -> List[str]:
    """
    Legal-aware BM25 tokenizer.
    Strips punctuation around section numbers ('43.' -> '43'), preserves alphanumeric
    statutory identifiers ('66a', '43a'), and adds joined forms for hyphenated codes
    ('mh-02' -> ['mh', '02', 'mh02']).
    """
    if not text:
        return []
    lowered = text.lower()
    tokens = re.findall(r"[a-z0-9]+", lowered)

    # Also capture joined alphanumeric tokens for hyphenated identifiers (e.g. mh-02 -> mh02)
    hyphen_codes = re.findall(r"\b[a-z0-9]+(?:-[a-z0-9]+)+\b", lowered)
    for code in hyphen_codes:
        joined = code.replace("-", "")
        if joined:
            tokens.append(joined)
    return tokens


def _child_point_uuid(child_id: str) -> str:
    """Deterministic UUIDv5 per child chunk for idempotent Qdrant upserts."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"indian_legal_rag:{child_id}"))


class HybridIndexer:
    """Manages Qdrant vector storage, BM25 sparse lexical index, and SQLite parent store."""

    def __init__(
        self,
        dense_model_name: str = EMBEDDING_MODEL,
        db_path: str = SQLITE_DB_PATH,
        qdrant_path: str = QDRANT_PATH,
        collection_name: str = QDRANT_COLLECTION,
        bm25_path: str = BM25_INDEX_PATH,
        dense_encoder: Any = None,
        qdrant_client: Any = None,
    ):
        self.dense_model_name = dense_model_name
        self.qdrant_path = qdrant_path
        self.collection_name = collection_name
        self.bm25_path = bm25_path

        self.db = LegalDatabase(db_path=db_path)
        self._dense_encoder = dense_encoder
        self._qdrant_client = qdrant_client

        self.bm25_index = None
        self.child_documents: List[Dict[str, Any]] = []
        self.parent_documents: Dict[str, Dict[str, Any]] = {}
        self.documents: List[Dict[str, Any]] = []

    @property
    def dense_encoder(self):
        if self._dense_encoder is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is required for dense indexing. "
                    "Run: pip install sentence-transformers"
                ) from exc
            self._dense_encoder = SentenceTransformer(self.dense_model_name)
        return self._dense_encoder

    @property
    def qdrant_client(self):
        if self._qdrant_client is None:
            try:
                from qdrant_client import QdrantClient
            except ImportError as exc:
                raise ImportError(
                    "qdrant-client is required for vector indexing. Run: pip install qdrant-client"
                ) from exc

            qdrant_url = os.getenv("QDRANT_URL", "").strip()
            if qdrant_url:
                self._qdrant_client = QdrantClient(
                    url=qdrant_url,
                    api_key=os.getenv("QDRANT_API_KEY") or None,
                )
            else:
                os.makedirs(self.qdrant_path, exist_ok=True)
                try:
                    self._qdrant_client = QdrantClient(path=self.qdrant_path)
                except Exception as exc:
                    print(
                        f"Warning: Could not acquire exclusive lock on '{self.qdrant_path}' ({exc}). "
                        "Falling back to in-memory Qdrant client."
                    )
                    self._qdrant_client = QdrantClient(":memory:")
        return self._qdrant_client

    # -----------------------------------------------------------------
    # QDRANT COLLECTION & PAYLOAD INDEX MANAGEMENT
    # -----------------------------------------------------------------
    def ensure_collection(self, vector_size: int, recreate: bool = False) -> None:
        from qdrant_client.models import Distance, PayloadSchemaType, VectorParams

        client = self.qdrant_client
        exists = client.collection_exists(self.collection_name)

        if exists and recreate:
            client.delete_collection(self.collection_name)
            exists = False

        if not exists:
            client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )
            keyword_fields = [
                "doc_id",
                "parent_id",
                "file_name",
                "file_name_norm",
                "act_name_norm",
                "doc_type",
                "court_norm",
                "year",
                "section_norm",
            ]
            for field in keyword_fields:
                try:
                    client.create_payload_index(
                        collection_name=self.collection_name,
                        field_name=field,
                        field_schema=PayloadSchemaType.KEYWORD,
                    )
                except Exception:
                    pass

    def _build_child_payload(self, child_doc: Dict[str, Any]) -> Dict[str, Any]:
        meta = child_doc.get("metadata", {})
        file_name = meta.get("File_Name", "Unknown File")
        act_name = meta.get("Act_Name", "Unknown Act")
        display_name = meta.get("display_name") or get_friendly_act_name(file_name)
        doc_id = meta.get("doc_id") or make_doc_id(file_name)
        section = str(meta.get("Section", ""))
        court = str(meta.get("Court") or "Parliament / Central Legislation")
        year = str(meta.get("Year") or "N/A")
        start_page = meta.get("start_page") or meta.get("page_number") or 1
        try:
            start_page_int = int(start_page)
        except (TypeError, ValueError):
            start_page_int = 1

        return {
            "child_id": child_doc.get("id"),
            "parent_id": child_doc.get("parent_id") or meta.get("parent_id"),
            "doc_id": doc_id,
            "file_name": file_name,
            "file_name_norm": normalize_lookup_text(file_name),
            "act_name": act_name,
            "act_name_norm": normalize_lookup_text(f"{act_name} {display_name}"),
            "display_name": display_name,
            "doc_type": meta.get("doc_type", "statute"),
            "court": court,
            "court_norm": court.lower().strip(),
            "year": year,
            "chapter": meta.get("Chapter"),
            "topic": meta.get("Topic"),
            "section": section,
            "section_norm": section.lower().replace("section", "").strip(),
            "start_page": start_page_int,
            "end_page": meta.get("end_page") or start_page_int,
            "child_type": child_doc.get("child_type") or meta.get("child_type", "clause"),
            "raw_text": child_doc.get("raw_text", ""),
            "text": child_doc.get("text", ""),
        }

    # -----------------------------------------------------------------
    # SQLITE PERSISTENCE & BM25 REBUILD HELPERS
    # -----------------------------------------------------------------
    def _persist_to_sqlite(self, data: Dict[str, Any]) -> None:
        documents = data.get("documents", [])
        headers_by_doc = data.get("headers_by_doc", {})
        parents = data.get("parents", {})

        doc_id_by_filename: Dict[str, str] = {}
        for doc in documents:
            doc_id = self.db.upsert_document(
                file_name=doc["file_name"],
                act_name=doc.get("act_name"),
                display_name=doc.get("display_name"),
                doc_type=doc.get("doc_type", "statute"),
                court=doc.get("court"),
                year=doc.get("year"),
                page_count=doc.get("page_count", 0),
                file_size_bytes=doc.get("file_size_bytes", 0),
                file_path=doc.get("file_path"),
                doc_id=doc.get("doc_id"),
            )
            doc_id_by_filename[doc["file_name"]] = doc_id
            if doc_id in headers_by_doc:
                self.db.replace_document_headers(doc_id, headers_by_doc[doc_id])

        # Group parents by doc_id and auto-register any missing document records
        parents_by_doc: Dict[str, List[Dict[str, Any]]] = {}
        for parent in parents.values():
            meta = parent.get("metadata", {})
            fname = meta.get("File_Name", "Unknown File")
            did = parent.get("doc_id") or meta.get("doc_id") or doc_id_by_filename.get(fname)
            if not did:
                did = self.db.upsert_document(
                    file_name=fname,
                    act_name=meta.get("Act_Name"),
                    display_name=meta.get("display_name"),
                    doc_type=parent.get("doc_type") or meta.get("doc_type", "statute"),
                    court=meta.get("Court"),
                    year=meta.get("Year"),
                )
                doc_id_by_filename[fname] = did
            parents_by_doc.setdefault(did, []).append(parent)

        for did, p_list in parents_by_doc.items():
            self.db.upsert_parent_chunks(did, p_list)

    def _rebuild_bm25(self) -> None:
        try:
            from rank_bm25 import BM25Okapi
        except ImportError as exc:
            raise ImportError(
                "rank-bm25 is required for lexical indexing. Run: pip install rank-bm25"
            ) from exc

        if not self.child_documents:
            self.bm25_index = None
            return

        tokenized = [tokenize_legal_text(doc.get("text", "")) for doc in self.child_documents]
        self.bm25_index = BM25Okapi(tokenized)

    def _upsert_children_to_qdrant(self, children: List[Dict[str, Any]], batch_size: int = 64, recreate: bool = False) -> None:
        if not children:
            return

        from qdrant_client.models import PointStruct

        texts = [c.get("text", "") for c in children]
        embeddings = self.dense_encoder.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        vector_dim = int(embeddings.shape[1])
        self.ensure_collection(vector_size=vector_dim, recreate=recreate)

        points: List[PointStruct] = []
        for idx, (child_doc, vec) in enumerate(zip(children, embeddings)):
            cid = child_doc.get("id") or f"child_{idx}"
            payload = self._build_child_payload(child_doc)
            points.append(
                PointStruct(
                    id=_child_point_uuid(cid),
                    vector=vec.tolist(),
                    payload=payload,
                )
            )
            if len(points) >= batch_size:
                self.qdrant_client.upsert(collection_name=self.collection_name, points=points)
                points = []

        if points:
            self.qdrant_client.upsert(collection_name=self.collection_name, points=points)

    # -----------------------------------------------------------------
    # FULL & INCREMENTAL PUBLIC APIs
    # -----------------------------------------------------------------
    def build_indexes(self, data: Dict[str, Any], recreate_collection: bool = True) -> None:
        """
        Full corpus build:
        1. Persists Documents, Headers, and Parent Sections to SQLite.
        2. Encodes Child Chunks and upserts them with metadata payloads into Qdrant.
        3. Builds legal-tokenized BM25 index over Child Chunks.
        """
        if isinstance(data, dict) and "parents" in data and "children" in data:
            self.parent_documents = data["parents"]
            self.child_documents = list(data["children"])
            self.documents = list(self.parent_documents.values())
            self._persist_to_sqlite(data)
        else:
            # Legacy list fallback
            self.documents = list(data)
            self.child_documents = list(data)
            self.parent_documents = {doc.get("id", str(i)): doc for i, doc in enumerate(data)}

        self._rebuild_bm25()
        self._upsert_children_to_qdrant(self.child_documents, recreate=recreate_collection)
        print(
            f"-> Indexed {len(self.child_documents)} Child Chunks in Qdrant & BM25 "
            f"(backed by {len(self.parent_documents)} Parent Sections in SQLite)."
        )

    def add_document_bundle(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        """
        Incrementally indexes a single PDF bundle without erasing existing indexed files.
        If the same filename already existed, replaces only that document's headers,
        parents, Qdrant vectors, and BM25 entries.
        """
        doc_info = bundle["document"]
        doc_id = doc_info["doc_id"]
        new_children = bundle["children"]
        new_parents = bundle["parents"]

        # 1. Update SQLite (doc + headers + parents)
        self.db.upsert_document(**doc_info)
        self.db.replace_document_headers(doc_id, bundle.get("headers", []))
        self.db.upsert_parent_chunks(doc_id, new_parents.values())

        # 2. Remove stale Qdrant vectors for this doc_id if re-indexing the same file
        if self.qdrant_client.collection_exists(self.collection_name):
            from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue

            self.qdrant_client.delete(
                collection_name=self.collection_name,
                points_selector=FilterSelector(
                    filter=Filter(
                        must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
                    )
                ),
            )

        # 3. Upsert new child vectors into Qdrant
        self._upsert_children_to_qdrant(new_children, recreate=False)

        # 4. Update in-memory child list + rebuild BM25 & persist
        self.child_documents = [
            c for c in self.child_documents
            if (c.get("metadata", {}).get("doc_id") or make_doc_id(c.get("metadata", {}).get("File_Name", ""))) != doc_id
        ]
        self.child_documents.extend(new_children)
        self.parent_documents.update(new_parents)
        self.documents = list(self.parent_documents.values())

        self._rebuild_bm25()
        self.save_indexes()

        return {
            "doc_id": doc_id,
            "file_name": doc_info["file_name"],
            "parents_added": len(new_parents),
            "children_added": len(new_children),
            "headers_added": len(bundle.get("headers", [])),
        }

    def delete_document(self, doc_id: str) -> bool:
        """Removes a document from SQLite, Qdrant, and BM25."""
        removed = self.db.delete_document(doc_id)

        if self.qdrant_client.collection_exists(self.collection_name):
            from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue

            self.qdrant_client.delete(
                collection_name=self.collection_name,
                points_selector=FilterSelector(
                    filter=Filter(
                        must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
                    )
                ),
            )

        self.child_documents = [
            c for c in self.child_documents
            if (c.get("metadata", {}).get("doc_id") or make_doc_id(c.get("metadata", {}).get("File_Name", ""))) != doc_id
        ]
        self.parent_documents = {
            pid: p for pid, p in self.parent_documents.items()
            if (p.get("doc_id") or p.get("metadata", {}).get("doc_id")) != doc_id
        }
        self.documents = list(self.parent_documents.values())
        self._rebuild_bm25()
        self.save_indexes()
        return removed

    def save_indexes(self, save_dir: Optional[str] = None) -> None:
        """Persists lightweight BM25 + child metadata snapshot alongside SQLite & Qdrant."""
        target_path = os.path.join(save_dir, "bm25_index.pkl") if save_dir else self.bm25_path
        parent_dir = os.path.dirname(os.path.abspath(target_path))
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

        tmp_path = target_path + ".tmp"
        with open(tmp_path, "wb") as f:
            pickle.dump(
                {
                    "bm25": self.bm25_index,
                    "child_docs": self.child_documents,
                },
                f,
            )
        os.replace(tmp_path, target_path)

    def load_indexes(self, save_dir: Optional[str] = None) -> bool:
        """Loads BM25 snapshot and ensures SQLite & Qdrant client are ready."""
        target_path = os.path.join(save_dir, "bm25_index.pkl") if save_dir else self.bm25_path
        if not os.path.exists(target_path):
            print(f"Info: BM25 snapshot '{target_path}' not found yet.")
            return False

        with open(target_path, "rb") as f:
            data = pickle.load(f)
            self.bm25_index = data.get("bm25")
            self.child_documents = data.get("child_docs", [])

        # Hydrate lightweight parent cache from SQLite
        all_docs = self.db.list_documents()
        self.parent_documents = {}
        for doc in all_docs:
            for p in self.db.get_parent_chunks_by_doc(doc["doc_id"], limit=5000):
                self.parent_documents[p["id"]] = p
        self.documents = list(self.parent_documents.values())

        print(
            f"Indexes loaded: {len(all_docs)} documents, "
            f"{len(self.parent_documents)} parent sections, {len(self.child_documents)} child chunks."
        )
        return True
