"""
Lightweight API Client for Indian Legal RAG Assistant.
Communicates asynchronously with the FastAPI Backend (Port 8000)
without importing heavy ML models (torch, sentence-transformers, PyMuPDF).
"""

import json
import os
from typing import Any, Callable, Dict, Generator, List, Optional
import httpx

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")


class LegalRAGClient:
    def __init__(self, base_url: str = BACKEND_URL, timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def check_health(self) -> Optional[Dict[str, Any]]:
        """Checks if the FastAPI backend is online and returns health metrics."""
        try:
            with httpx.Client(timeout=3.0) as client:
                res = client.get(f"{self.base_url}/api/health")
                if res.status_code == 200:
                    return res.json()
        except Exception:
            return None
        return None

    def list_sessions(self) -> List[Dict[str, Any]]:
        """Fetches all persisted chat sessions."""
        try:
            with httpx.Client(timeout=self.timeout) as client:
                res = client.get(f"{self.base_url}/api/sessions")
                if res.status_code == 200:
                    return res.json().get("sessions", [])
        except Exception as e:
            print(f"Error fetching sessions: {e}")
        return []

    def create_session(self, title: str = "New Consultation") -> Dict[str, Any]:
        """Creates a new session in SQLite via FastAPI."""
        try:
            with httpx.Client(timeout=self.timeout) as client:
                res = client.post(f"{self.base_url}/api/sessions", json={"title": title})
                if res.status_code == 200:
                    return res.json().get("session", {})
        except Exception as e:
            print(f"Error creating session: {e}")
        return {"session_id": "temp_session", "title": title, "messages": []}

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Fetches conversation history for a specific session."""
        try:
            with httpx.Client(timeout=self.timeout) as client:
                res = client.get(f"{self.base_url}/api/sessions/{session_id}")
                if res.status_code == 200:
                    return res.json().get("session")
        except Exception as e:
            print(f"Error fetching session {session_id}: {e}")
        return None

    def get_session_memo(self, session_id: str) -> Optional[str]:
        """Fetches the compiled Legal Research Memorandum (.md) for a session from the backend."""
        try:
            with httpx.Client(timeout=self.timeout) as client:
                res = client.get(f"{self.base_url}/api/sessions/{session_id}/memo")
                if res.status_code == 200:
                    return res.json().get("memo_markdown")
        except Exception as e:
            print(f"Error fetching memo for session {session_id}: {e}")
        return None

    def get_session_memo_pdf(self, session_id: str) -> Optional[bytes]:
        """Fetches the Official A4 PDF Legal Research Memorandum (.pdf) for a session from the backend."""
        try:
            with httpx.Client(timeout=self.timeout) as client:
                res = client.get(f"{self.base_url}/api/sessions/{session_id}/memo.pdf")
                if res.status_code == 200:
                    return res.content
        except Exception as e:
            print(f"Error fetching PDF memo for session {session_id}: {e}")
        return None

    def delete_session(self, session_id: str) -> Optional[str]:
        """Deletes a session and returns the next active session_id."""
        try:
            with httpx.Client(timeout=self.timeout) as client:
                res = client.delete(f"{self.base_url}/api/sessions/{session_id}")
                if res.status_code == 200:
                    return res.json().get("next_session_id")
        except Exception as e:
            print(f"Error deleting session {session_id}: {e}")
        return None

    def list_documents(self, q: Optional[str] = None, doc_type: Optional[str] = None) -> Dict[str, Any]:
        """Fetches documents or searches headers/filenames."""
        params = {}
        if q and q.strip():
            params["q"] = q.strip()
        if doc_type and doc_type != "all":
            params["doc_type"] = doc_type

        try:
            with httpx.Client(timeout=self.timeout) as client:
                res = client.get(f"{self.base_url}/api/documents", params=params)
                if res.status_code == 200:
                    return res.json()
        except Exception as e:
            print(f"Error fetching documents: {e}")
        return {"query": q, "matches": [], "documents": []}

    def get_document_sections(self, doc_id: str, limit: int = 50, q: Optional[str] = None) -> Dict[str, Any]:
        """Fetches parent sections for a given document with optional keyword/section query."""
        params = {"limit": limit}
        if q and q.strip():
            params["q"] = q.strip()
        try:
            with httpx.Client(timeout=self.timeout) as client:
                res = client.get(f"{self.base_url}/api/documents/{doc_id}/sections", params=params)
                if res.status_code == 200:
                    return res.json()
        except Exception as e:
            print(f"Error fetching document sections: {e}")
        return {"document": {}, "sections": []}

    def upload_document(self, file_name: str, file_bytes: bytes) -> Dict[str, Any]:
        """Uploads a PDF file for incremental indexing."""
        try:
            files = {"file": (file_name, file_bytes, "application/pdf")}
            with httpx.Client(timeout=180.0) as client:
                res = client.post(f"{self.base_url}/api/documents/upload", files=files)
                if res.status_code == 200:
                    return res.json()
                else:
                    return {"status": "error", "detail": res.text}
        except Exception as e:
            return {"status": "error", "detail": str(e)}

    def delete_document(self, doc_id: str) -> bool:
        """Deletes a document from the registry."""
        try:
            with httpx.Client(timeout=self.timeout) as client:
                res = client.delete(f"{self.base_url}/api/documents/{doc_id}")
                return res.status_code == 200
        except Exception as e:
            print(f"Error deleting document {doc_id}: {e}")
            return False

    def get_evaluation_report(self) -> Dict[str, Any]:
        """Fetches precomputed evaluation report and test suite."""
        try:
            with httpx.Client(timeout=self.timeout) as client:
                res = client.get(f"{self.base_url}/api/evaluation/report")
                if res.status_code == 200:
                    return res.json()
        except Exception as e:
            print(f"Error fetching evaluation report: {e}")
        return {"report_markdown": "", "total_test_cases": 0, "test_cases": []}

    def stream_chat(
        self,
        session_id: str,
        query: str,
        top_k: int = 10,
        top_n: int = 3,
        filters: Optional[Dict[str, Any]] = None,
        on_metadata: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_done: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Generator[str, None, None]:
        """
        Calls /api/chat/stream SSE endpoint and yields tokens for st.write_stream().
        Executes callbacks for 'metadata' and 'done' events.
        """
        payload = {
            "session_id": session_id,
            "query": query,
            "top_k": top_k,
            "top_n": top_n,
            "filters": filters or {},
        }

        try:
            with httpx.Client(timeout=120.0) as client:
                with client.stream("POST", f"{self.base_url}/api/chat/stream", json=payload) as response:
                    current_event = None
                    for line in response.iter_lines():
                        line = line.strip()
                        if not line:
                            current_event = None
                            continue
                        if line.startswith("event:"):
                            current_event = line.replace("event:", "", 1).strip()
                        elif line.startswith("data:"):
                            data_str = line.replace("data:", "", 1).strip()
                            try:
                                data = json.loads(data_str)
                            except Exception:
                                continue

                            if current_event == "metadata" and on_metadata:
                                on_metadata(data)
                            elif current_event == "token":
                                token_text = data.get("token", "")
                                if token_text:
                                    yield token_text
                            elif current_event == "done" and on_done:
                                on_done(data)
                            elif current_event == "error":
                                err = data.get("error", "Unknown backend error")
                                yield f"\n\n🚨 **Error:** {err}"
        except Exception as exc:
            yield f"\n\n⚠️ **Connection Error:** Could not stream response from backend ({exc})."

    def run_live_evaluation(self, sample_size: int = 5, generate_answers: bool = True) -> Dict[str, Any]:
        """Triggers live RAG evaluation benchmark on the backend."""
        try:
            with httpx.Client(timeout=300.0) as client:
                res = client.post(
                    f"{self.base_url}/api/evaluation/run",
                    json={"sample_size": sample_size, "generate_answers": generate_answers}
                )
                if res.status_code == 200:
                    return res.json()
                else:
                    return {"error": res.text}
        except Exception as e:
            return {"error": str(e)}

    def transcribe_audio(self, file_name: str, audio_bytes: bytes) -> Dict[str, Any]:
        """Sends recorded voice audio to /api/chat/transcribe (Groq Whisper)."""
        try:
            files = {"file": (file_name, audio_bytes, "audio/wav")}
            with httpx.Client(timeout=45.0) as client:
                res = client.post(f"{self.base_url}/api/chat/transcribe", files=files)
                if res.status_code == 200:
                    return res.json()
                return {"error": res.text}
        except Exception as e:
            return {"error": str(e)}

    def audit_contract_pdf(self, file_name: str, file_bytes: bytes, max_clauses: int = 8) -> Dict[str, Any]:
        """Uploads a contract PDF to /api/contracts/audit for statutory risk analysis."""
        try:
            files = {"file": (file_name, file_bytes, "application/pdf")}
            params = {"document_name": file_name, "max_clauses": max_clauses}
            with httpx.Client(timeout=180.0) as client:
                res = client.post(f"{self.base_url}/api/contracts/audit", files=files, params=params)
                if res.status_code == 200:
                    return res.json()
                return {"error": res.text}
        except Exception as e:
            return {"error": str(e)}

    def audit_contract_text(self, document_name: str, raw_text: str, max_clauses: int = 8) -> Dict[str, Any]:
        """Sends contract text to /api/contracts/audit/text for statutory risk analysis."""
        try:
            payload = {"document_name": document_name, "raw_text": raw_text, "max_clauses": max_clauses}
            with httpx.Client(timeout=180.0) as client:
                res = client.post(f"{self.base_url}/api/contracts/audit/text", json=payload)
                if res.status_code == 200:
                    return res.json()
                return {"error": res.text}
        except Exception as e:
            return {"error": str(e)}

    def build_pdf_url(self, doc_id_or_path: str, page_number: Any = 1, highlight: Optional[str] = None) -> str:
        """Returns the full browser URL for PDF streaming (with optional dynamic yellow highlight)."""
        import urllib.parse

        if not doc_id_or_path:
            return ""
        s = str(doc_id_or_path).strip()
        if s.startswith("http://") or s.startswith("https://"):
            return s
        if s.startswith("/"):
            return f"{self.base_url}{s}"
        page_str = str(page_number or 1).strip()
        is_valid_pg = page_str.isdigit() and int(page_str) >= 1
        anchor = f"#page={page_str}" if is_valid_pg else ""
        params = {}
        if highlight and str(highlight).strip() and str(highlight).strip().lower() not in {"n/a", "none", "general"}:
            params["highlight"] = str(highlight).strip()[:80]
            if is_valid_pg:
                params["page"] = page_str
        q_str = f"?{urllib.parse.urlencode(params)}" if params else ""
        return f"{self.base_url}/api/documents/{s}/pdf{q_str}{anchor}"
