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
        self.dense_matrix = None
        self.dense_vectors_path = os.path.join(
            os.path.dirname(os.path.abspath(self.bm25_path)),
            "dense_vectors.npy",
        )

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
        from qdrant_client.models import Distance, HnswConfigDiff, PayloadSchemaType, VectorParams

        client = self.qdrant_client
        exists = client.collection_exists(self.collection_name)

        if exists and recreate:
            client.delete_collection(self.collection_name)
            exists = False

        if not exists:
            client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=vector_size,
                    distance=Distance.COSINE,
                    on_disk=True,
                ),
                hnsw_config=HnswConfigDiff(on_disk=True),
                on_disk_payload=True,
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

        from qdrant_client.models import Batch

        # 1. Load local disk cache of previously encoded child vectors (so re-runs skip CPU encoding)
        cache_path = os.path.join(os.path.dirname(os.path.abspath(self.bm25_path)), "encoded_vectors_cache.pkl")
        cached_vecs: Dict[str, List[float]] = {}
        if os.path.exists(cache_path):
            try:
                with open(cache_path, "rb") as f:
                    cached_vecs = pickle.load(f)
            except Exception:
                cached_vecs = {}

        # Separate children that already carry a pre-computed 384-dim vector ("_vector")
        # or exist in cached_vecs from children that need to be embedded with SentenceTransformer.
        to_encode_indices: List[int] = []
        to_encode_texts: List[str] = []
        vectors: List[Optional[List[float]]] = [None] * len(children)

        for idx, c in enumerate(children):
            pre_vec = c.get("_vector")
            cid = str(c.get("id") or f"child_{idx}")
            if pre_vec is not None and len(pre_vec) > 0:
                vectors[idx] = list(pre_vec)
            elif cid in cached_vecs:
                vectors[idx] = cached_vecs[cid]
            else:
                to_encode_indices.append(idx)
                to_encode_texts.append(c.get("text", ""))

        if to_encode_texts:
            print(f"Encoding {len(to_encode_texts)} new child chunks (reusing {len(children) - len(to_encode_texts)} pre-computed vectors)...")
            embeddings = self.dense_encoder.encode(
                to_encode_texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=True,
            )
            for idx, emb in zip(to_encode_indices, embeddings):
                vec_list = emb.tolist()
                vectors[idx] = vec_list
                cid = str(children[idx].get("id") or f"child_{idx}")
                cached_vecs[cid] = vec_list
            try:
                os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
                with open(cache_path, "wb") as f:
                    pickle.dump(cached_vecs, f)
            except Exception:
                pass
        else:
            print(f"All {len(children)} child chunk vectors loaded from pre-computed cache (0 CPU encoding needed)!")

        first_vec = next((v for v in vectors if v is not None), None)
        vector_dim = len(first_vec) if first_vec is not None else 384
        self.ensure_collection(vector_size=vector_dim, recreate=recreate)

        # 2. Fast Bulk Path for Local On-Disk Qdrant:
        # `QdrantClient` wraps `QdrantLocal` inside `self.qdrant_client._client`.
        inner_client = getattr(self.qdrant_client, "_client", self.qdrant_client)
        local_collections = getattr(inner_client, "collections", None)
        local_col = local_collections.get(self.collection_name) if isinstance(local_collections, dict) else None

        if local_col is not None and getattr(local_col, "storage", None) is not None:
            import numpy as np
            import sqlite3
            from qdrant_client._pydantic_compat import construct
            from qdrant_client.http.models import PointStruct
            from qdrant_client.local.persistence import CollectionPersistence

            storage_obj = local_col.storage
            sql_conn = storage_obj.storage
            sql_conn.execute("PRAGMA journal_mode=WAL;")
            sql_conn.execute("PRAGMA synchronous=NORMAL;")

            # Temporarily detach per-point SQLite persistence while populating in-memory structures,
            # and write all rows to SQLite in bulk `executemany` transactions of 10,000 points.
            local_col.storage = None
            try:
                sql_rows = []
                total_upserted = 0
                bulk_size = 10000

                for idx, (child_doc, vec) in enumerate(zip(children, vectors)):
                    if vec is None:
                        continue
                    cid = child_doc.get("id") or f"child_{idx}"
                    point_id = _child_point_uuid(cid)
                    payload = self._build_child_payload(child_doc)

                    pt = construct(PointStruct, id=point_id, vector={"": vec}, payload=payload)
                    local_col._upsert_point(pt)

                    persisted_pt = construct(PointStruct, id=point_id, vector=vec, payload=payload)
                    key = CollectionPersistence.encode_key(point_id)
                    sql_rows.append((key, sqlite3.Binary(pickle.dumps(persisted_pt, protocol=4))))

                    if len(sql_rows) >= bulk_size:
                        with sql_conn:
                            sql_conn.executemany("INSERT OR REPLACE INTO points VALUES (?, ?)", sql_rows)
                        total_upserted += len(sql_rows)
                        print(f"  -> [FAST WAL] Upserted {total_upserted}/{len(children)} child vectors into Qdrant...")
                        sql_rows = []

                if sql_rows:
                    with sql_conn:
                        sql_conn.executemany("INSERT OR REPLACE INTO points VALUES (?, ?)", sql_rows)
                    total_upserted += len(sql_rows)
                    print(f"  -> [FAST WAL] Upserted {total_upserted}/{len(children)} child vectors into Qdrant.")
            finally:
                local_col.storage = storage_obj
        else:
            # Standard Remote Qdrant Server Batch Upsert
            batch_ids: List[str] = []
            batch_vecs: List[List[float]] = []
            batch_payloads: List[Dict[str, Any]] = []
            upsert_batch_size = max(batch_size, 4096)
            total_upserted = 0

            for idx, (child_doc, vec) in enumerate(zip(children, vectors)):
                if vec is None:
                    continue
                cid = child_doc.get("id") or f"child_{idx}"
                batch_ids.append(_child_point_uuid(cid))
                batch_vecs.append(vec)
                batch_payloads.append(self._build_child_payload(child_doc))

                if len(batch_ids) >= upsert_batch_size:
                    self.qdrant_client.upsert(
                        collection_name=self.collection_name,
                        points=Batch(ids=batch_ids, vectors=batch_vecs, payloads=batch_payloads),
                    )
                    total_upserted += len(batch_ids)
                    print(f"  -> Upserted {total_upserted}/{len(children)} child vectors into Qdrant...")
                    batch_ids, batch_vecs, batch_payloads = [], [], []

            if batch_ids:
                self.qdrant_client.upsert(
                    collection_name=self.collection_name,
                    points=Batch(ids=batch_ids, vectors=batch_vecs, payloads=batch_payloads),
                )
                total_upserted += len(batch_ids)
                print(f"  -> Upserted {total_upserted}/{len(children)} child vectors into Qdrant.")

        # Strip transient "_vector" key after Qdrant upsert so BM25 pickle stays compact in RAM
        for c in children:
            c.pop("_vector", None)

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

        # 4. Update in-memory child list + dense_matrix + rebuild BM25 & persist
        keep_indices = [
            i for i, c in enumerate(self.child_documents)
            if (c.get("metadata", {}).get("doc_id") or make_doc_id(c.get("metadata", {}).get("File_Name", ""))) != doc_id
        ]
        prev_len = len(self.child_documents)
        self.child_documents = [self.child_documents[i] for i in keep_indices]
        self.child_documents.extend(new_children)
        self.parent_documents.update(new_parents)
        self.documents = list(self.parent_documents.values())

        if self.dense_matrix is not None and len(self.dense_matrix) == prev_len:
            try:
                import numpy as np
                kept_mat = self.dense_matrix[keep_indices]
                if new_children:
                    new_texts = [c.get("text") or c.get("raw_text", "") for c in new_children]
                    new_vecs = self.dense_encoder.encode(
                        new_texts,
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                    ).astype(np.float32)
                    self.dense_matrix = np.ascontiguousarray(np.vstack([kept_mat, new_vecs]), dtype=np.float32)
                else:
                    self.dense_matrix = np.ascontiguousarray(kept_mat, dtype=np.float32)
                self._save_dense_matrix()
            except Exception:
                self.dense_matrix = None
                if os.path.exists(self.dense_vectors_path):
                    os.remove(self.dense_vectors_path)
        elif os.path.exists(self.dense_vectors_path):
            os.remove(self.dense_vectors_path)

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

        keep_indices = [
            i for i, c in enumerate(self.child_documents)
            if (c.get("metadata", {}).get("doc_id") or make_doc_id(c.get("metadata", {}).get("File_Name", ""))) != doc_id
        ]
        prev_len = len(self.child_documents)
        self.child_documents = [self.child_documents[i] for i in keep_indices]
        self.parent_documents = {
            pid: p for pid, p in self.parent_documents.items()
            if (p.get("doc_id") or p.get("metadata", {}).get("doc_id")) != doc_id
        }
        self.documents = list(self.parent_documents.values())

        if self.dense_matrix is not None and len(self.dense_matrix) == prev_len:
            try:
                import numpy as np
                self.dense_matrix = np.ascontiguousarray(self.dense_matrix[keep_indices], dtype=np.float32)
                self._save_dense_matrix()
            except Exception:
                self.dense_matrix = None
                if os.path.exists(self.dense_vectors_path):
                    os.remove(self.dense_vectors_path)
        elif os.path.exists(self.dense_vectors_path):
            os.remove(self.dense_vectors_path)

        self._rebuild_bm25()
        self.save_indexes()
        return removed

    def _save_dense_matrix(self, target_path: Optional[str] = None) -> None:
        """Atomically persists the contiguous float32 dense vector matrix to disk."""
        if self.dense_matrix is None:
            return
        import numpy as np

        path = target_path or self.dense_vectors_path
        parent_dir = os.path.dirname(os.path.abspath(path))
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        tmp_path = path + ".tmp"
        with open(tmp_path, "wb") as f:
            np.save(f, self.dense_matrix)
        os.replace(tmp_path, path)

    def _load_or_build_dense_matrix(self, save_dir: Optional[str] = None) -> None:
        """
        Loads (or extracts once from local Qdrant storage.sqlite) a contiguous float32
        NumPy matrix of L2-normalized child vectors so dense search runs via BLAS in ~15ms
        instead of pure-Python QdrantLocal SQLite scanning.
        """
        if self._qdrant_client is not None or os.getenv("QDRANT_URL", "").strip():
            return
        n_children = len(self.child_documents)
        if n_children == 0:
            return

        import sqlite3
        import time
        import numpy as np

        cache_path = os.path.join(save_dir, "dense_vectors.npy") if save_dir else self.dense_vectors_path

        if os.path.exists(cache_path):
            try:
                t0 = time.perf_counter()
                arr = np.load(cache_path)
                if arr.ndim == 2 and arr.shape[0] == n_children:
                    self.dense_matrix = np.ascontiguousarray(arr, dtype=np.float32)
                    print(
                        f"Fast dense vector cache loaded: {self.dense_matrix.shape} "
                        f"in {time.perf_counter() - t0:.2f}s (BLAS accelerated).",
                        flush=True,
                    )
                    return
            except Exception as exc:
                print(f"Info: Could not load dense vector cache '{cache_path}' ({exc}); rebuilding...", flush=True)

        sqlite_path = os.path.join(self.qdrant_path, "collection", self.collection_name, "storage.sqlite")
        if not os.path.exists(sqlite_path):
            return

        print(
            f"One-time optimization: Extracting {n_children} dense vectors from local Qdrant into '{cache_path}'...",
            flush=True,
        )
        t0 = time.perf_counter()
        cid_to_idx: Dict[str, int] = {}
        uuid_to_idx: Dict[str, int] = {}
        for idx, c in enumerate(self.child_documents):
            cid = c.get("id") or f"child_{idx}"
            cid_to_idx[cid] = idx
            uuid_to_idx[_child_point_uuid(cid)] = idx

        matrix = None
        matched = 0
        try:
            conn = sqlite3.connect(sqlite_path)
            try:
                cur = conn.cursor()
                cur.execute("SELECT point FROM points")
                while True:
                    rows = cur.fetchmany(4096)
                    if not rows:
                        break
                    for (blob,) in rows:
                        pt = pickle.loads(blob)
                        vec = getattr(pt, "vector", None)
                        if isinstance(vec, dict):
                            vec = vec.get("") if "" in vec else (next(iter(vec.values()), None))
                        if vec is None:
                            continue
                        payload = getattr(pt, "payload", None) or {}
                        cid = payload.get("child_id")
                        target_idx = cid_to_idx.get(cid) if cid else None
                        if target_idx is None:
                            target_idx = uuid_to_idx.get(str(getattr(pt, "id", "")))
                        if target_idx is None:
                            continue
                        v = np.asarray(vec, dtype=np.float32)
                        if matrix is None:
                            matrix = np.zeros((n_children, v.shape[0]), dtype=np.float32)
                        norm = float(np.linalg.norm(v))
                        if norm > 0.0:
                            v = v / norm
                        matrix[target_idx] = v
                        matched += 1
            finally:
                conn.close()
        except Exception as exc:
            print(f"Warning: Could not build fast dense vector cache ({exc}). Will use Qdrant directly.", flush=True)
            return

        if matrix is not None and matched >= int(0.8 * n_children):
            self.dense_matrix = matrix
            try:
                self._save_dense_matrix(cache_path)
            except Exception as exc:
                print(f"Warning: Could not persist dense vector cache ({exc}).", flush=True)
            print(
                f"Fast dense vector cache built: {matched}/{n_children} vectors ({matrix.shape}) "
                f"in {time.perf_counter() - t0:.2f}s.",
                flush=True,
            )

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
        """Loads BM25 snapshot and ensures SQLite & fast dense vector cache are ready."""
        target_path = os.path.join(save_dir, "bm25_index.pkl") if save_dir else self.bm25_path
        if not os.path.exists(target_path):
            print(f"Info: BM25 snapshot '{target_path}' not found yet.")
            return False

        with open(target_path, "rb") as f:
            data = pickle.load(f)
            self.bm25_index = data.get("bm25")
            self.child_documents = data.get("child_docs", [])

        self._load_or_build_dense_matrix(save_dir=save_dir)

        stats = self.db.get_corpus_stats()
        print(
            f"Indexes loaded: {stats.get('documents', 0)} documents, "
            f"{stats.get('parent_chunks', 0)} parent sections (in SQLite), "
            f"{len(self.child_documents)} child chunks.",
            flush=True,
        )
        return True
