"""
External Qdrant 384-dim Collection Importer (`law_Notes_local`).

Streams pre-embedded 384-dim chunks from a running Qdrant collection (e.g. `law_Notes_local`
on `http://localhost:6333`), reconstructs the Parent-Child hierarchy in SQLite:
  - Document (`doc_id` -> `book_name`)
  - Parent Section (`doc_hash` -> `law_name` + `member_name`, joining sequential `chunk_index` chunks)
  - Child Chunks (`chunk_id` with its existing 384-dim `BAAI/bge-small-en-v1.5` vector so no
    re-embedding is required!)
"""

import json
import re
import urllib.request
from collections import defaultdict
from typing import Any, Dict, List, Optional

from database import make_doc_id
from injection import infer_court_from_context, infer_year_from_context


def _extract_section_number(member_name: str) -> str:
    """Extracts a clean statutory section/rule identifier from member_name if present."""
    if not member_name:
        return "General"
    m = re.match(r"^\s*(\d+[A-Za-z]?(?:-\d+[A-Za-z]?)?)\b", member_name.strip())
    if m:
        return m.group(1)
    m_sec = re.search(r"\b(?:Section|Rule|Article|Order)\s+(\d+[A-Za-z]?)\b", member_name, re.IGNORECASE)
    if m_sec:
        return m_sec.group(1)
    return member_name.strip()[:60]


class LawNotesLocalLoader:
    """Streams `law_Notes_local` points + 384-dim vectors and converts them to Unified Parent-Child format."""

    def __init__(
        self,
        qdrant_url: str = "http://localhost:6333",
        collection_name: str = "law_Notes_local",
    ):
        self.qdrant_url = qdrant_url.rstrip("/")
        self.collection_name = collection_name

    def is_available(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.qdrant_url}/collections/{self.collection_name}")
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode())
                return data.get("status") == "ok"
        except Exception:
            return False

    def load_and_convert(self, batch_size: int = 1000, max_points: Optional[int] = None) -> Dict[str, Any]:
        """
        Scrolls all points (with payloads and 384-dim vectors) from `law_Notes_local`
        and returns `{documents, headers_by_doc, parents, children}` compatible with `HybridIndexer`.
        """
        print(f"Streaming points + 384-dim vectors from {self.qdrant_url}/collections/{self.collection_name}...")

        raw_points: List[Dict[str, Any]] = []
        offset = None

        while True:
            body: Dict[str, Any] = {
                "limit": batch_size,
                "with_payload": True,
                "with_vector": True,
            }
            if offset is not None:
                body["offset"] = offset

            req = urllib.request.Request(
                f"{self.qdrant_url}/collections/{self.collection_name}/points/scroll",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                result = json.loads(resp.read().decode("utf-8"))["result"]

            points = result.get("points", [])
            if not points:
                break

            raw_points.extend(points)
            if max_points and len(raw_points) >= max_points:
                raw_points = raw_points[:max_points]
                break

            offset = result.get("next_page_offset")
            if not offset:
                break

        print(f"-> Downloaded {len(raw_points)} pre-embedded 384-dim chunks from '{self.collection_name}'.")

        # Group points by book (document) and by doc_hash (parent section/topic)
        chunks_by_hash: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        book_meta_by_doc_key: Dict[str, Dict[str, Any]] = {}

        for pt in raw_points:
            payload = pt.get("payload") or {}
            vec_obj = pt.get("vector")
            if isinstance(vec_obj, dict):
                vec = vec_obj.get("dense")
            elif isinstance(vec_obj, list):
                vec = vec_obj
            else:
                vec = None

            text = (payload.get("text") or "").strip()
            if not text:
                continue

            book_name = (payload.get("book_name") or "Legal Notes Compendium").strip()
            law_name = (payload.get("law_name") or book_name).strip()
            member_name = (payload.get("member_name") or "General Provision").strip()
            raw_doc_id = (payload.get("doc_id") or "").strip()
            doc_hash = (payload.get("doc_hash") or payload.get("chunk_id") or str(pt.get("id"))).strip()
            chunk_id = (payload.get("chunk_id") or f"{doc_hash}_chunk_0").strip()
            try:
                chunk_idx = int(payload.get("chunk_index") or 0)
            except (TypeError, ValueError):
                chunk_idx = 0

            # Virtual filename representing this book compendium
            safe_book_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", book_name).strip("_")[:70]
            virtual_file_name = f"LawNotes_{raw_doc_id or 'book'}_{safe_book_slug}"
            doc_id = make_doc_id(virtual_file_name)

            if doc_id not in book_meta_by_doc_key:
                year = infer_year_from_context(virtual_file_name, law_name, text[:400])
                court = infer_court_from_context("statute", book_name, text[:400])
                book_meta_by_doc_key[doc_id] = {
                    "doc_id": doc_id,
                    "file_name": virtual_file_name,
                    "act_name": book_name,
                    "display_name": f"{book_name} (Law Notes)",
                    "doc_type": "statute",
                    "court": court,
                    "year": year,
                    "page_count": 1,
                    "file_size_bytes": 0,
                    "file_path": None,
                }

            chunks_by_hash[doc_hash].append(
                {
                    "chunk_id": chunk_id,
                    "chunk_index": chunk_idx,
                    "text": text,
                    "vector": vec,
                    "doc_id": doc_id,
                    "file_name": virtual_file_name,
                    "book_name": book_name,
                    "law_name": law_name,
                    "member_name": member_name,
                    "doc_hash": doc_hash,
                }
            )

        documents: List[Dict[str, Any]] = list(book_meta_by_doc_key.values())
        headers_by_doc: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        seen_headers_per_doc: Dict[str, set] = defaultdict(set)
        parents: Dict[str, Dict[str, Any]] = {}
        children: List[Dict[str, Any]] = []
        doc_bytes: Dict[str, int] = defaultdict(int)
        doc_section_counter: Dict[str, int] = defaultdict(int)

        for doc_hash, group in chunks_by_hash.items():
            group.sort(key=lambda x: x["chunk_index"])
            first = group[0]
            doc_id = first["doc_id"]
            file_name = first["file_name"]
            book_name = first["book_name"]
            law_name = first["law_name"]
            member_name = first["member_name"]
            section_str = _extract_section_number(member_name)

            doc_Info = book_meta_by_doc_key[doc_id]
            doc_section_counter[doc_id] += 1
            page_num = doc_section_counter[doc_id]

            # Build full parent text by concatenating ordered chunks of this doc_hash
            combined_text = "\n\n".join(c["text"] for c in group)
            parent_header = f"[{book_name} | {law_name} | {member_name}]\n"
            full_parent_text = parent_header + combined_text
            doc_bytes[doc_id] += len(full_parent_text.encode("utf-8"))

            parent_id = f"ln_{doc_hash}"
            parent_meta = {
                "doc_id": doc_id,
                "Act_Name": law_name if law_name and not law_name.startswith("*") else book_name,
                "display_name": f"{law_name} ({book_name})" if law_name and law_name != book_name else book_name,
                "File_Name": file_name,
                "Chapter": law_name,
                "Topic": member_name,
                "Section": section_str,
                "Court": doc_Info["court"],
                "Year": doc_Info["year"],
                "page_number": page_num,
                "start_page": page_num,
                "end_page": page_num,
                "doc_type": "statute",
                "child_count": len(group),
            }

            parents[parent_id] = {
                "id": parent_id,
                "doc_id": doc_id,
                "text": full_parent_text,
                "metadata": parent_meta,
            }

            # Add searchable headers for law_name and member_name (capped per doc to keep DB fast)
            if len(headers_by_doc[doc_id]) < 250:
                for h_type, h_text in [("chapter", law_name), ("topic", member_name)]:
                    if h_text and h_text not in seen_headers_per_doc[doc_id]:
                        seen_headers_per_doc[doc_id].add(h_text)
                        headers_by_doc[doc_id].append(
                            {
                                "header_text": h_text,
                                "header_type": h_type,
                                "section_number": section_str,
                                "page_number": page_num,
                            }
                        )

            # Create child chunks carrying their existing 384-dim vector
            for idx, item in enumerate(group):
                cid = f"ln_child_{item['chunk_id']}"
                child_meta = dict(parent_meta)
                child_meta["parent_id"] = parent_id
                child_meta["child_index"] = idx
                child_meta["child_type"] = "clause"

                contextual_text = f"[{parent_meta['display_name']} | Section {section_str}: {member_name}] {item['text']}"
                children.append(
                    {
                        "id": cid,
                        "parent_id": parent_id,
                        "child_type": "clause",
                        "raw_text": item["text"],
                        "text": contextual_text,
                        "metadata": child_meta,
                        "_vector": item["vector"],
                    }
                )

        # Update document page counts and byte sizes
        for doc in documents:
            did = doc["doc_id"]
            doc["page_count"] = max(1, doc_section_counter.get(did, 1))
            doc["file_size_bytes"] = doc_bytes.get(did, 0)

        print(
            f"-> Converted '{self.collection_name}': {len(documents)} Books, "
            f"{len(parents)} Parent Sections, {len(children)} Pre-Embedded Child Chunks."
        )
        return {
            "documents": documents,
            "headers_by_doc": dict(headers_by_doc),
            "parents": parents,
            "children": children,
        }
