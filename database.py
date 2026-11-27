"""
SQLite Relational Persistence Layer for Indian Legal RAG Assistant.

Stores:
1. `documents`        - Registry of all ingested PDFs & judgment sources.
2. `document_headers` - Extracted titles, chapters, section headers, and custom headings
                        for direct PDF lookup & hard filtering (e.g., "Mh-02 online src").
3. `parent_chunks`    - Complete Parent Sections / Case Judgments hydrated after child retrieval.
4. `sessions`         - Multi-turn consultation sessions.
5. `messages`         - Persisted user & assistant messages with citations & trace links.
"""

import hashlib
import json
import os
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

from config import SQLITE_DB_PATH, get_friendly_act_name, normalize_lookup_text


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def make_doc_id(file_name: str) -> str:
    """Generates a deterministic, URL-safe document ID from a filename."""
    stem = os.path.splitext(os.path.basename(file_name))[0]
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", stem).strip("_").lower()[:40] or "doc"
    digest = hashlib.sha1(file_name.encode("utf-8")).hexdigest()[:8]
    return f"{slug}_{digest}"


class LegalDatabase:
    """Thread-safe SQLite repository backing Document Lookup, Parent Hydration, and Chat History."""

    def __init__(self, db_path: str = SQLITE_DB_PATH):
        self.db_path = db_path
        parent_dir = os.path.dirname(os.path.abspath(self.db_path))
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        self.init_schema()

    def _create_connection(self):
        try:
            conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            try:
                conn.execute("PRAGMA journal_mode = WAL;")
            except Exception:
                pass
            conn.execute("SELECT 1 FROM sqlite_master LIMIT 1;")
            return conn, False
        except sqlite3.OperationalError:
            abs_path = os.path.abspath(self.db_path).replace("\\", "/")
            uri = f"file:///{abs_path}?mode=ro&immutable=1"
            conn = sqlite3.connect(uri, uri=True, timeout=30.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            return conn, True

    @contextmanager
    def _connect(self):
        conn, is_readonly = self._create_connection()
        try:
            yield conn
            if not is_readonly:
                conn.commit()
        except Exception:
            if not is_readonly:
                try:
                    conn.rollback()
                except Exception:
                    pass
            raise
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def init_schema(self) -> None:
        """Creates all relational tables and lookup indexes if they do not exist."""
        try:
            with self._connect() as conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS documents (
                        doc_id TEXT PRIMARY KEY,
                        file_name TEXT UNIQUE NOT NULL,
                        act_name TEXT NOT NULL,
                        display_name TEXT NOT NULL,
                        normalized_name TEXT NOT NULL,
                        doc_type TEXT NOT NULL DEFAULT 'statute',
                        court TEXT,
                        year TEXT,
                        page_count INTEGER DEFAULT 0,
                        file_size_bytes INTEGER DEFAULT 0,
                        file_path TEXT,
                        created_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS document_headers (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                        header_text TEXT NOT NULL,
                        header_normalized TEXT NOT NULL,
                        header_level TEXT NOT NULL DEFAULT 'heading',
                        page_number INTEGER NOT NULL DEFAULT 1
                    );

                    CREATE TABLE IF NOT EXISTS parent_chunks (
                        parent_id TEXT PRIMARY KEY,
                        doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                        file_name TEXT NOT NULL,
                        act_name TEXT NOT NULL,
                        doc_type TEXT NOT NULL DEFAULT 'statute',
                        chapter TEXT,
                        topic TEXT,
                        section TEXT,
                        court TEXT,
                        year TEXT,
                        start_page INTEGER DEFAULT 1,
                        end_page INTEGER DEFAULT 1,
                        title TEXT,
                        text TEXT NOT NULL,
                        summary TEXT,
                        metadata_json TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS sessions (
                        session_id TEXT PRIMARY KEY,
                        title TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        citations_json TEXT NOT NULL DEFAULT '[]',
                        matched_docs_json TEXT NOT NULL DEFAULT '[]',
                        self_rag_json TEXT NOT NULL DEFAULT '{}',
                        provider TEXT,
                        trace_url TEXT,
                        created_at TEXT NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_docs_norm ON documents(normalized_name);
                    CREATE INDEX IF NOT EXISTS idx_headers_norm ON document_headers(header_normalized);
                    CREATE INDEX IF NOT EXISTS idx_headers_doc ON document_headers(doc_id);
                    CREATE INDEX IF NOT EXISTS idx_parents_doc ON parent_chunks(doc_id);
                    CREATE INDEX IF NOT EXISTS idx_parents_file ON parent_chunks(file_name);
                    CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id);
                    """
                )
                try:
                    conn.execute("ALTER TABLE messages ADD COLUMN self_rag_json TEXT NOT NULL DEFAULT '{}'")
                except Exception:
                    pass
        except sqlite3.OperationalError:
            # Read-only database already exists and schema is loaded
            pass

    # -----------------------------------------------------------------
    # DOCUMENT REGISTRY & DIRECT HEADER LOOKUP
    # -----------------------------------------------------------------
    def upsert_document(
        self,
        file_name: str,
        act_name: Optional[str] = None,
        display_name: Optional[str] = None,
        doc_type: str = "statute",
        court: Optional[str] = None,
        year: Optional[str] = None,
        page_count: int = 0,
        file_size_bytes: int = 0,
        file_path: Optional[str] = None,
        doc_id: Optional[str] = None,
    ) -> str:
        """Inserts or updates a PDF/corpus entry and returns its deterministic `doc_id`."""
        doc_id = doc_id or make_doc_id(file_name)
        resolved_act = act_name or os.path.splitext(file_name)[0]
        resolved_display = display_name or get_friendly_act_name(file_name)
        normalized = normalize_lookup_text(f"{file_name} {resolved_display} {resolved_act}")

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, file_name, act_name, display_name, normalized_name,
                    doc_type, court, year, page_count, file_size_bytes, file_path, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    file_name = excluded.file_name,
                    act_name = excluded.act_name,
                    display_name = excluded.display_name,
                    normalized_name = excluded.normalized_name,
                    doc_type = excluded.doc_type,
                    court = excluded.court,
                    year = excluded.year,
                    page_count = excluded.page_count,
                    file_size_bytes = excluded.file_size_bytes,
                    file_path = excluded.file_path
                """,
                (
                    doc_id,
                    file_name,
                    resolved_act,
                    resolved_display,
                    normalized,
                    doc_type,
                    court,
                    str(year) if year else None,
                    int(page_count or 0),
                    int(file_size_bytes or 0),
                    file_path,
                    _utc_now_iso(),
                ),
            )
        return doc_id

    def replace_document_headers(
        self,
        doc_id: str,
        headers: Iterable[Dict[str, Any]],
    ) -> int:
        """Replaces extracted headings/headers for a document (used during indexing)."""
        rows = []
        seen = set()
        for h in headers:
            raw_text = str(h.get("header_text", "")).strip()
            if not raw_text:
                continue
            norm = normalize_lookup_text(raw_text)
            if not norm:
                continue
            page_num = int(h.get("page_number") or 1)
            level = str(h.get("header_level", "heading"))
            dedup_key = (norm, page_num, level)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            rows.append((doc_id, raw_text[:300], norm[:300], level, page_num))

        with self._connect() as conn:
            conn.execute("DELETE FROM document_headers WHERE doc_id = ?", (doc_id,))
            if rows:
                conn.executemany(
                    """
                    INSERT INTO document_headers (
                        doc_id, header_text, header_normalized, header_level, page_number
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    rows,
                )
        return len(rows)

    def get_document_by_id(self, doc_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
            return dict(row) if row else None

    def get_document_by_filename(self, file_name: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE file_name = ?", (file_name,)).fetchone()
            return dict(row) if row else None

    def list_documents(self, doc_type: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if doc_type and doc_type != "all":
                rows = conn.execute(
                    "SELECT * FROM documents WHERE doc_type = ? ORDER BY display_name ASC",
                    (doc_type,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM documents ORDER BY display_name ASC").fetchall()
            return [dict(r) for r in rows]

    def delete_document(self, doc_id: str) -> bool:
        """Deletes a document and cascades to its headers and parent chunks."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            return cur.rowcount > 0

    def search_documents_and_headers(
        self,
        query: str,
        limit: int = 5,
        min_score: float = 0.55,
    ) -> List[Dict[str, Any]]:
        """
        Matches a user query against document filenames, titles, and extracted PDF headers.
        Used both for direct PDF lookup (e.g., "Mh-02 online src") and to infer hard filters.
        """
        norm_query = normalize_lookup_text(query)
        if not norm_query:
            return []

        stop_words = {
            "the", "of", "and", "in", "on", "for", "to", "a", "an", "pdf", "doc",
            "document", "file", "link", "give", "me", "show", "find", "open", "get",
            "from", "under", "about", "what", "is", "are", "please", "src",
        }
        # Keep short domain tokens like "src" when the query itself is short (e.g. "mh-02 online src")
        raw_tokens = norm_query.split()
        meaningful_tokens = [t for t in raw_tokens if len(t) >= 2 and (t not in stop_words or len(raw_tokens) <= 4)]
        if not meaningful_tokens:
            meaningful_tokens = raw_tokens

        with self._connect() as conn:
            docs = [dict(r) for r in conn.execute("SELECT * FROM documents").fetchall()]
            headers = [dict(r) for r in conn.execute("SELECT * FROM document_headers").fetchall()]

        headers_by_doc: Dict[str, List[Dict[str, Any]]] = {}
        for h in headers:
            headers_by_doc.setdefault(h["doc_id"], []).append(h)

        scored_matches: List[Dict[str, Any]] = []
        query_token_set = set(meaningful_tokens)

        for doc in docs:
            doc_norm = doc["normalized_name"]
            file_norm = normalize_lookup_text(doc["file_name"])
            display_norm = normalize_lookup_text(doc["display_name"])

            best_score = 0.0
            match_reason = None
            matched_header = None
            matched_page = 1

            # 1. Exact or strong substring match against filename / title
            if norm_query == file_norm or norm_query == display_norm:
                best_score = 1.0
                match_reason = "exact_document_name"
            elif len(norm_query) >= 4 and (norm_query in file_norm or norm_query in display_norm):
                best_score = 0.92
                match_reason = "document_name_substring"
            elif len(file_norm) >= 4 and file_norm in norm_query:
                best_score = 0.90
                match_reason = "filename_in_query"
            else:
                doc_tokens = set(doc_norm.split())
                if query_token_set and doc_tokens:
                    overlap = len(query_token_set & doc_tokens) / len(query_token_set)
                    if overlap >= 0.6:
                        best_score = max(best_score, round(0.60 + 0.30 * overlap, 3))
                        match_reason = "document_token_match"

            # 2. Match against extracted PDF headers (chapters, titles, page headings)
            for h in headers_by_doc.get(doc["doc_id"], []):
                h_norm = h["header_normalized"]
                if not h_norm:
                    continue
                h_tokens = h_norm.split()
                h_score = 0.0
                if norm_query == h_norm:
                    h_score = 0.98
                elif len(norm_query) >= 6 and norm_query in h_norm:
                    h_score = 0.90
                elif len(h_norm) >= 15 and len(h_tokens) >= 2 and h_norm in norm_query:
                    h_score = 0.85
                else:
                    h_token_set = set(h_tokens)
                    if query_token_set and h_token_set:
                        overlap = len(query_token_set & h_token_set) / len(query_token_set)
                        # Reward when all query tokens appear inside the header
                        if overlap >= 0.65:
                            h_score = round(0.60 + 0.30 * overlap, 3)

                if h_score > best_score:
                    best_score = h_score
                    match_reason = f"header_match:{h['header_level']}"
                    matched_header = h["header_text"]
                    matched_page = h["page_number"]

            if best_score >= min_score:
                scored_matches.append({
                    "doc_id": doc["doc_id"],
                    "file_name": doc["file_name"],
                    "act_name": doc["act_name"],
                    "display_name": doc["display_name"],
                    "doc_type": doc["doc_type"],
                    "court": doc["court"],
                    "year": doc["year"],
                    "page_count": doc["page_count"],
                    "matched_header": matched_header,
                    "matched_page": matched_page,
                    "match_reason": match_reason,
                    "match_score": best_score,
                })

        scored_matches.sort(key=lambda item: item["match_score"], reverse=True)
        return scored_matches[:limit]

    # -----------------------------------------------------------------
    # PARENT CHUNKS (FOR PARENT-CHILD HYDRATION)
    # -----------------------------------------------------------------
    def upsert_parent_chunks(self, doc_id: str, parent_docs: Iterable[Dict[str, Any]]) -> int:
        """Persists Parent Sections or Judgments linked to a parent `doc_id`."""
        rows = []
        for p in parent_docs:
            meta = p.get("metadata", {})
            pid = p.get("id")
            if not pid:
                continue
            start_page = int(meta.get("start_page") or meta.get("page_number") or 1) if str(
                meta.get("start_page") or meta.get("page_number") or ""
            ).isdigit() else 1
            end_page = int(meta.get("end_page") or start_page) if str(
                meta.get("end_page") or ""
            ).isdigit() else start_page

            rows.append((
                pid,
                doc_id,
                meta.get("File_Name", "Unknown File"),
                meta.get("Act_Name", "Unknown Act"),
                p.get("doc_type") or meta.get("doc_type", "statute"),
                meta.get("Chapter"),
                meta.get("Topic"),
                str(meta.get("Section", "")),
                meta.get("Court"),
                str(meta.get("Year")) if meta.get("Year") else None,
                start_page,
                end_page,
                meta.get("title"),
                p.get("text", ""),
                p.get("summary", ""),
                json.dumps(meta, ensure_ascii=False),
            ))

        if not rows:
            return 0

        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO parent_chunks (
                    parent_id, doc_id, file_name, act_name, doc_type,
                    chapter, topic, section, court, year,
                    start_page, end_page, title, text, summary, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(parent_id) DO UPDATE SET
                    doc_id = excluded.doc_id,
                    file_name = excluded.file_name,
                    act_name = excluded.act_name,
                    doc_type = excluded.doc_type,
                    chapter = excluded.chapter,
                    topic = excluded.topic,
                    section = excluded.section,
                    court = excluded.court,
                    year = excluded.year,
                    start_page = excluded.start_page,
                    end_page = excluded.end_page,
                    title = excluded.title,
                    text = excluded.text,
                    summary = excluded.summary,
                    metadata_json = excluded.metadata_json
                """,
                rows,
            )
        return len(rows)

    def get_parent_chunks_by_ids(self, parent_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        """Hydrates a batch of `parent_id` values into full Parent Section dictionaries."""
        if not parent_ids:
            return {}
        placeholders = ",".join("?" for _ in parent_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM parent_chunks WHERE parent_id IN ({placeholders})",
                parent_ids,
            ).fetchall()

        result: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            meta = json.loads(r["metadata_json"]) if r["metadata_json"] else {}
            result[r["parent_id"]] = {
                "id": r["parent_id"],
                "doc_id": r["doc_id"],
                "doc_type": r["doc_type"],
                "text": r["text"],
                "summary": r["summary"] or "",
                "metadata": {
                    **meta,
                    "doc_id": r["doc_id"],
                    "File_Name": r["file_name"],
                    "Act_Name": r["act_name"],
                    "Chapter": r["chapter"],
                    "Topic": r["topic"],
                    "Section": r["section"],
                    "Court": r["court"],
                    "Year": r["year"],
                    "start_page": r["start_page"],
                    "end_page": r["end_page"],
                    "page_number": r["start_page"],
                    "doc_type": r["doc_type"],
                },
            }
        return result

    def get_parent_chunks_by_doc(self, doc_id: str, limit: int = 50, query: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if query and query.strip():
                clean_q = f"%{query.strip()}%"
                rows = conn.execute(
                    """
                    SELECT * FROM parent_chunks 
                    WHERE doc_id = ? AND (
                        section LIKE ? 
                        OR text LIKE ? 
                        OR topic LIKE ? 
                        OR chapter LIKE ? 
                        OR title LIKE ?
                    )
                    ORDER BY start_page ASC LIMIT ?
                    """,
                    (doc_id, clean_q, clean_q, clean_q, clean_q, clean_q, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM parent_chunks WHERE doc_id = ? ORDER BY start_page ASC LIMIT ?",
                    (doc_id, limit),
                ).fetchall()
        return [
            {
                "id": r["parent_id"],
                "doc_id": r["doc_id"],
                "section": r["section"],
                "chapter": r["chapter"],
                "topic": r["topic"],
                "start_page": r["start_page"],
                "end_page": r["end_page"],
                "text": r["text"],
                "metadata": json.loads(r["metadata_json"]) if r["metadata_json"] else {},
            }
            for r in rows
        ]

    # -----------------------------------------------------------------
    # CHAT SESSIONS & MESSAGE HISTORY
    # -----------------------------------------------------------------
    def create_session(self, title: str = "New Legal Consultation") -> Dict[str, Any]:
        session_id = f"session_{uuid.uuid4().hex[:10]}"
        now = _utc_now_iso()
        welcome = (
            "Namaste! I am your Indian Legal RAG Assistant. Ask me any legal question, "
            "or ask for a specific document/header (e.g., 'MH-02 online src') to open the source PDF."
        )
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO sessions (session_id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (session_id, title, now, now),
            )
            conn.execute(
                """
                INSERT INTO messages (session_id, role, content, citations_json, matched_docs_json, created_at)
                VALUES (?, 'assistant', ?, '[]', '[]', ?)
                """,
                (session_id, welcome, now),
            )
        return self.get_session(session_id)

    def list_sessions(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions ORDER BY updated_at DESC, created_at DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
            if not row:
                return None
            session = dict(row)
            session["messages"] = self.get_messages(session_id)
            return session

    def update_session_title(self, session_id: str, title: str) -> None:
        clean = title.strip().replace("\n", " ")
        if len(clean) > 45:
            clean = clean[:42] + "..."
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET title = ?, updated_at = ? WHERE session_id = ?",
                (clean, _utc_now_iso(), session_id),
            )

    def delete_session(self, session_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            return cur.rowcount > 0

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        citations: Optional[List[Dict[str, Any]]] = None,
        matched_docs: Optional[List[Dict[str, Any]]] = None,
        provider: Optional[str] = None,
        trace_url: Optional[str] = None,
        self_rag: Optional[Dict[str, Any]] = None,
    ) -> int:
        now = _utc_now_iso()
        with self._connect() as conn:
            try:
                cur = conn.execute(
                    """
                    INSERT INTO messages (
                        session_id, role, content, citations_json, matched_docs_json,
                        self_rag_json, provider, trace_url, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        role,
                        content,
                        json.dumps(citations or [], ensure_ascii=False),
                        json.dumps(matched_docs or [], ensure_ascii=False),
                        json.dumps(self_rag or {}, ensure_ascii=False),
                        provider,
                        trace_url,
                        now,
                    ),
                )
            except sqlite3.OperationalError:
                cur = conn.execute(
                    """
                    INSERT INTO messages (
                        session_id, role, content, citations_json, matched_docs_json,
                        provider, trace_url, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        role,
                        content,
                        json.dumps(citations or [], ensure_ascii=False),
                        json.dumps(matched_docs or [], ensure_ascii=False),
                        provider,
                        trace_url,
                        now,
                    ),
                )
            conn.execute("UPDATE sessions SET updated_at = ? WHERE session_id = ?", (now, session_id))
            return int(cur.lastrowid)

    def get_messages(self, session_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "session_id": r["session_id"],
                "role": r["role"],
                "content": r["content"],
                "citations": json.loads(r["citations_json"]) if r["citations_json"] else [],
                "matched_docs": json.loads(r["matched_docs_json"]) if r["matched_docs_json"] else [],
                "self_rag": (
                    json.loads(r["self_rag_json"])
                    if ("self_rag_json" in r.keys() and r["self_rag_json"])
                    else {}
                ),
                "provider": r["provider"],
                "trace_url": r["trace_url"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    # -----------------------------------------------------------------
    # STATS & DIAGNOSTICS
    # -----------------------------------------------------------------
    def get_corpus_stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            doc_count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            header_count = conn.execute("SELECT COUNT(*) FROM document_headers").fetchone()[0]
            parent_count = conn.execute("SELECT COUNT(*) FROM parent_chunks").fetchone()[0]
            session_count = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
        return {
            "documents": doc_count,
            "headers": header_count,
            "parent_chunks": parent_count,
            "sessions": session_count,
        }
