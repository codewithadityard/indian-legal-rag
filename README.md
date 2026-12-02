# ⚖️ Indian Legal RAG Studio — Production Self-RAG & Statutory Intelligence Platform

An enterprise-grade **Indian Legal Retrieval-Augmented Generation (RAG)** and **Contract Risk Auditing** platform built over Indian Central Bare Acts, Supreme Court Judicial Precedents, and Legal Reference Compendia.

It combines **Parent-Child Hierarchical Chunking**, **Qdrant Hard Metadata Pre-Filtering**, **Legal-Tokenized BM25**, **Guarded HyDE**, a **4-Gate Self-RAG Reflection & Self-Correction Engine**, **Dynamic PyMuPDF Citation Highlighting**, **Voice Query Transcription (Hindi / Hinglish / English)**, a **Contract Statutory Risk Auditor**, and **Official A4 PDF Legal Memorandum Export**—powered by a decoupled **FastAPI + SQLite WAL** backend and a **4-Page Dark-Edition Streamlit Studio**.

---

## Table of Contents

1. [Key Capabilities & Recent Upgrades](#key-capabilities--recent-upgrades)
2. [System Architecture & Data Flow](#system-architecture--data-flow)
3. [Self-RAG Reflection & Self-Correction Loop](#self-rag-reflection--self-correction-loop)
4. [4-Page Streamlit Studio Overview](#4-page-streamlit-studio-overview)
5. [Indexed Legal Corpus](#indexed-legal-corpus)
6. [Project Structure](#project-structure)
7. [FastAPI REST & SSE Endpoints](#fastapi-rest--sse-endpoints)
8. [Local Setup & Quick Start](#local-setup--quick-start)
9. [Docker Deployment](#docker-deployment)
10. [Testing & Quantitative Evaluation](#testing--quantitative-evaluation)

---

## Key Capabilities & Recent Upgrades

| Area | Production Capability | Implementation |
|---|---|---|
| **Self-RAG Engine** | 4-Gate Reflection (`[Retrieve]`, `[ISREL]`, `[ISSUP]`, `[ISUSE]`), Corrective Query Rewriting, and Post-Generation Self-Correction loop to prune unverified section citations. | [`self_rag.py`](self_rag.py), [`guarded_hyde.py`](guarded_hyde.py), [`backend/service.py`](backend/service.py) |
| **Hybrid Retrieval Triad** | Parent-Child hierarchical storage across **Qdrant** (384-dim `BAAI/bge-small-en-v1.5` child vectors + indexed payload filters), **BM25Okapi** (legal-aware tokenizer), and **SQLite WAL** (full parent sections, headers, sessions). | [`indexing.py`](indexing.py), [`retriever.py`](retriever.py), [`database.py`](database.py) |
| **Direct PDF / Header Lookup** | Queries referencing a filename, statutory code, or PDF heading (e.g., `"Mh-02 online src"`) resolve directly from SQLite and return deep-links jumping to `#page=N` with automatic hard `doc_id` filtering. | [`retriever.py`](retriever.py), [`database.py`](database.py) |
| **Dynamic PDF Highlighting** | Opening any citation link dynamically highlights the exact cited section or phrase in yellow on the target page using PyMuPDF before streaming inline to the browser. | [`backend/server.py`](backend/server.py), [`backend/service.py`](backend/service.py) |
| **Contract Statutory Risk Auditor** | Extracts clauses from uploaded contract PDFs or pasted agreements, retrieves governing Indian Bare Acts, flags **HIGH RISK / VOID** (e.g., Sec 27/28/74 Contract Act, Sec 34 Arbitration Act), **MEDIUM RISK**, and **COMPLIANT** clauses, and proposes compliant redlines. | [`contract_auditor.py`](contract_auditor.py) |
| **Legal Research Memo Export** | Compiles any consultation (Executive Authority Table, Q&A, verified citations, and Self-RAG audit badges) into downloadable **Markdown (`.md`)** and **Official A4 PDF (`.pdf`)** memoranda. | [`self_rag.py`](self_rag.py), [`contract_auditor.py`](contract_auditor.py) |
| **Voice Legal Queries** | Transcribes spoken Hindi, Hinglish, or English legal queries via **Groq Whisper** directly into the chat pipeline. | [`backend/server.py`](backend/server.py) (`/api/chat/transcribe`) |
| **Resilient LLM Routing** | **Groq** (`llama-3.3-70b-versatile`) primary streaming inference with automatic circuit-breaker fallback to local **Ollama** (`llama3.1`) on `HTTP 429` rate limits, timeouts, or outages. | [`llm_client.py`](llm_client.py) |
| **External Qdrant Importer** | Zero-re-embedding loader that streams pre-embedded 384-dim collections (e.g., `law_Notes_local`) directly into the Parent-Child SQLite + Qdrant schema. | [`law_notes_loader.py`](law_notes_loader.py) |
| **Observability & Evaluation** | Full **Langfuse** span tracing (`legal-chat-turn` → `retriever` → `reranker` → `generation`) and a **50-question Golden Benchmark Suite** computing Hit Rate @ 3/5, MRR, and Faithfulness. | [`langfuse_tracer.py`](langfuse_tracer.py), [`evaluator.py`](evaluator.py), [`golden_eval_suite.json`](golden_eval_suite.json) |

---

## System Architecture & Data Flow

The application uses a **decoupled client-server architecture**: Streamlit (`app.py`) acts as a lightweight UI client communicating over HTTP / Server-Sent Events (SSE) via [`api_client.py`](api_client.py) to the FastAPI backend (`backend/server.py`), keeping heavy ML models (`torch`, `sentence-transformers`, `CrossEncoder`, `PyMuPDF`) loaded once in the backend process.

```mermaid
flowchart LR
    UI["4-Page Streamlit Studio\n(Port 8501)\napp.py + api_client.py"] -->|REST / SSE| API["FastAPI Backend\n(Port 8000)\nbackend/server.py + service.py"]

    subgraph Ingestion ["Dual-Mode Ingestion & Loaders"]
        PDF["Bare Acts & General PDFs\ninjection.py"]
        SC["Supreme Court Judgments\ncourt_judgment_loader.py"]
        LN["External Qdrant Notes\nlaw_notes_loader.py"]
    end

    subgraph Storage ["Hybrid Storage Triad"]
        QD[("Qdrant Vector DB\nChild Chunks + Payload Indexes")]
        BM[("Legal-Tokenized BM25\ndata/bm25_index.pkl")]
        SQ[("SQLite WAL\nDocuments, Headers, Parents,\nSessions & Self-RAG Audits")]
    end

    Ingestion --> Storage
    API --> Storage

    subgraph Pipeline ["Retrieval, Reranking & Self-RAG"]
        RET["Hard-Filtered RRF + Guarded HyDE\nretriever.py + guarded_hyde.py"]
        RR["Cross-Encoder Reranker\nreranker.py"]
        SR["Self-RAG 4-Gate Engine\nself_rag.py"]
        LLM["LLM Router\nGroq Primary -> Ollama Fallback\nllm_client.py"]
    end

    API --> RET --> RR --> SR --> LLM
    API -.-> LF["Langfuse Observability\nlangfuse_tracer.py"]
```

---

## Self-RAG Reflection & Self-Correction Loop

Unlike standard single-pass RAG pipelines, every legal query passes through **four explicit Self-RAG reflection gates** implemented in [`self_rag.py`](self_rag.py):

```mermaid
flowchart TD
    Q["User Legal Query"] --> G1["Gate 1: [Retrieve]\nDirect PDF Lookup vs. Statutory Search"]
    G1 -->|"Direct PDF / Header"| DL["Return Direct PDF Link (#page=N)"]
    G1 -->|"Statutory Search"| R1["Hybrid Qdrant + BM25 + Cross-Encoder"]
    R1 --> G2["Gate 2: [ISREL]\nCritique Relevance, Section Match & Overlap"]
    G2 -->|"Strong Relevance"| GEN["Stream Draft Answer (Groq -> Ollama)"]
    G2 -->|"Weak / Missing Section"| RW["Corrective Query Rewrite\n(Formal Indian Bare Act Terminology)"]
    RW --> R2["Second-Pass Retrieval + Score Fusion"] --> GEN
    GEN --> G3["Gate 3: [ISSUP] & Gate 4: [ISUSE]\nVerify Cited Sections & Claim Grounding"]
    G3 -->|"Fully Supported"| OUT["Persist Audit & Render Self-RAG Badges"]
    G3 -->|"Unverified Section / Unsupported Claim"| SC["Self-Correction Pass\n(Regenerate & Prune Hallucinated Citations)"]
    SC --> OUT
```

Every assistant response displays a live **Self-RAG Reflection Bar** (`[Retrieve]`, `[ISREL]`, `[ISSUP]`, `[ISUSE]`, plus `🔄 Query Rewritten` and `🛠️ Auto-Corrected` pills) and an expandable audit panel showing Cross-Encoder score progression and claim-level grounding ratios.

---

## 4-Page Streamlit Studio Overview

1. **💬 Legal Assistant**:
   - Persistent SQLite multi-session chat with auto-titling and multi-turn conversational query condensation ([`query_condenser.py`](query_condenser.py)).
   - Faceted pre-filters (Source Type, Act Name, Court, Year) enforced as native Qdrant payload filters before vector search.
   - Voice query recorder (Hindi / Hinglish / English via Groq Whisper).
   - Citation cards with Re-rank scores, clickable `#page=N` deep-links with dynamic yellow highlighting, and inline embedded PDF previews.
   - **Sidebar Legal Memo Export**: Preview and download the consultation as `.md` or Official A4 `.pdf`.
2. **🛡️ Contract & Doc Auditor**:
   - Upload any contract PDF or paste agreement clauses (or load the built-in Indian Employment & Non-Compete sample).
   - Audits each clause against retrieved Bare Act sections, assigns risk severity (`HIGH RISK / VOID`, `MEDIUM RISK`, `COMPLIANT`), explains the statutory violation, suggests legally compliant redlines, and exports an Official A4 PDF Audit Report.
3. **📚 Corpus Explorer**:
   - Direct Document Code & Header Lookup bar (e.g., `"Mh-02 online src"`, `"Arbitration"`, `"Section 43"`).
   - Incremental PDF upload (parses and indexes a new PDF into SQLite, Qdrant, and BM25 without rebuilding the whole corpus).
   - Browse indexed Bare Acts, Supreme Court precedents, and inspect individual statutory sections/clauses.
4. **📊 Benchmark & Evaluation**:
   - Runs live retrieval + generation benchmarks on the 50-question [`golden_eval_suite.json`](golden_eval_suite.json) across Cyber Law, Commercial Arbitration, Civil Procedure, Supreme Court Precedents, and Negative Denial tests.
   - Computes **Hit Rate @ 3**, **Hit Rate @ 5**, **MRR**, **Avg Faithfulness**, **Grounded Ratio**, and flags hallucinations (`< 0.70`).

---

## Indexed Legal Corpus

Local Bare Act PDFs stored in `law books/` (mapped to canonical names in [`config.py`](config.py)):

- **Constitution of India** (`Constitution_of_India.pdf`)
- **Bharatiya Nyaya Sanhita, 2023** (`Bharatiya_Nyaya_Sanhita.pdf`)
- **Information Technology Act, 2000** (`Information_technology_act.pdf`)
- **Indian Contract Act, 1872** (`inidan_contract_act.pdf`)
- **Arbitration and Conciliation Act, 1996** (`the_arbitration_and_conciliation_act,_1996_act_no._26_of_1996.pdf`)
- **Code of Civil Procedure, 1908** (`the_code_of_civil_procedure,_1908.pdf`)
- **Companies Act, 2013** (`companies_act.pdf`)
- **Consumer Protection Act, 2019** (`consumer_protection_act_2019.pdf`)
- **Special Marriage Act, 1954** (`special_marriage_act.pdf`)
- **Transfer of Property Act, 1882** (`transfer_act_of_property.pdf`)
- **Protection of Children from Sexual Offences (POCSO) Act, 2012** (`protection_of_children.pdf`)
- **Ministry of Law and Justice Compendium** (`MINISTRY_OF_LAW_AND_JUSTICE.pdf`)
- **Supreme Court Judicial Precedents** (ingested via [`court_judgment_loader.py`](court_judgment_loader.py))

---

## Project Structure

```text
Legal RAG/
├── app.py                      # 4-Page Dark-Edition Streamlit Studio UI
├── api_client.py               # Lightweight httpx SSE/REST client for FastAPI
├── config.py                   # Centralized paths, models & canonical Act name mappings
├── database.py                 # SQLite WAL store (documents, headers, parents, sessions, Self-RAG)
├── injection.py                # Dual-mode PDF parser (Bare Act state-machine + general PDF fallback)
├── indexing.py                 # Qdrant child vector indexer + legal-aware BM25Okapi builder
├── retriever.py                # Direct doc/header resolver, auto hard-filtering & RRF parent hydration
├── reranker.py                 # MS-Marco Cross-Encoder reranker (BAAI/MiniLM)
├── guarded_hyde.py             # Guarded HyDE expansion, Self-RAG [ISREL] hook & Denial Gate
├── self_rag.py                 # 4-Gate Self-RAG engine ([Retrieve],[ISREL],[ISSUP],[ISUSE]) + Memo export
├── generator.py                # Prompt builder & post-generation statutory citation verifier
├── llm_client.py               # Resilient LLMRouter (Groq primary -> Ollama local fallback)
├── query_condenser.py          # Multi-turn conversational follow-up query rewriter
├── contract_auditor.py         # Clause-by-clause statutory risk auditor & Official A4 PDF compiler
├── court_judgment_loader.py    # HuggingFace Supreme Court judgment dataset loader
├── law_notes_loader.py         # External 384-dim Qdrant collection importer (law_Notes_local)
├── langfuse_tracer.py          # Optional Langfuse Cloud/self-hosted span instrumentation
├── build_unified_index.py      # Full corpus indexing CLI (Bare Acts + Judgments)
├── evaluator.py                # Automated Hit@K, MRR, and Faithfulness evaluation runner
├── golden_eval_suite.json      # 50-question curated Indian legal benchmark dataset
├── main.py                     # Interactive CLI runner
├── backend/
│   ├── server.py               # FastAPI application (SSE chat, PDF highlight, audit, memos, eval)
│   ├── service.py              # Core LegalRAGService orchestration layer
│   └── schemas.py              # Pydantic request/response schemas
├── tests/
│   └── test_self_rag.py        # Unit tests for Self-RAG gates, rewrite loop, self-correction & memo
├── .streamlit/config.toml      # Streamlit theme & static serving configuration
├── start.ps1 / start.bat / start.sh  # One-command full-stack launchers (FastAPI 8000 + Streamlit 8501)
├── Dockerfile & docker-compose.yml   # Containerized Qdrant + FastAPI deployment
└── requirements.txt            # Python dependencies
```

---

## FastAPI REST & SSE Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Backend health, SQLite corpus stats, LLM router & Langfuse status |
| `POST` | `/api/chat/stream` | SSE streaming RAG chat (`metadata` → `token` → `done` with Self-RAG audit) |
| `POST` | `/api/chat/transcribe` | Voice-to-text transcription (Hindi / Hinglish / English via Groq Whisper) |
| `GET` | `/api/documents` | List indexed documents or search by filename/code/header (`?q=...`) |
| `POST` | `/api/documents/upload` | Upload & incrementally index a new PDF into SQLite, Qdrant & BM25 |
| `DELETE` | `/api/documents/{doc_id}` | Remove a document from SQLite, Qdrant & BM25 |
| `GET` | `/api/documents/{doc_id}/pdf` | Inline PDF stream with optional dynamic yellow highlighting (`?highlight=...&page=N`) |
| `GET` | `/api/documents/{doc_id}/sections` | Inspect parent sections/clauses of a specific document |
| `GET / POST / DELETE` | `/api/sessions[/{id}]` | Persistent SQLite consultation session CRUD |
| `GET` | `/api/sessions/{id}/memo` | Export consultation as structured Markdown Legal Research Memorandum |
| `GET` | `/api/sessions/{id}/memo.pdf` | Export consultation as Official A4 PDF Legal Research Memorandum |
| `POST` | `/api/contracts/audit` | Audit an uploaded contract PDF against Indian Bare Acts |
| `POST` | `/api/contracts/audit/text` | Audit pasted contract text against Indian Bare Acts |
| `GET / POST` | `/api/evaluation/report` & `/run` | View saved evaluation report or trigger a live golden-suite benchmark |

---

## Local Setup & Quick Start

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv legal_rag
.\legal_rag\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(If using a local wheel cache, e.g., `D:\local_wheels`, run: `pip install --find-links="D:\local_wheels" -r requirements.txt`)*

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and set your keys:
```powershell
Copy-Item .env.example .env
```
Key variables in `.env`:
```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=llama-3.3-70b-versatile
OLLAMA_MODEL=llama3.1
OLLAMA_BASE_URL=http://localhost:11434
LANGFUSE_PUBLIC_KEY=        # Optional
LANGFUSE_SECRET_KEY=        # Optional
LANGFUSE_HOST=https://cloud.langfuse.com
```

### 3. Build the Unified Index (Qdrant + SQLite + BM25)
```powershell
# Index all local Bare Act PDFs + Supreme Court Judgments:
python build_unified_index.py

# Or index local PDFs only (offline):
python build_unified_index.py --skip-judgments
```

### 4. Launch Full Stack (FastAPI + Streamlit Studio)
Run the unified launcher script:
- **Windows PowerShell**:
  ```powershell
  .\start.ps1
  ```
- **Windows Double-Click**: `start.bat`
- **Git Bash / Linux / macOS**:
  ```bash
  chmod +x start.sh && ./start.sh
  ```

Or start each service manually in two terminals:
```powershell
# Terminal 1: FastAPI Backend (Port 8000)
python -m uvicorn backend.server:app --host 0.0.0.0 --port 8000

# Terminal 2: Streamlit Studio (Port 8501)
streamlit run app.py --server.port 8501
```

Access the app:
- **Streamlit Studio**: `http://localhost:8501`
- **FastAPI Interactive Docs (Swagger)**: `http://127.0.0.1:8000/docs`

---

## Docker Deployment

To spin up Qdrant and the FastAPI backend via Docker Compose:
```bash
docker compose up --build
```
- Qdrant Dashboard: `http://localhost:6333/dashboard`
- FastAPI API: `http://localhost:8000/docs`

---

## Testing & Quantitative Evaluation

```powershell
# Run Self-RAG & Legal Memo unit tests
python -m unittest tests/test_self_rag.py -v

# Run CLI quantitative evaluation over the 50-question Golden Suite
python evaluator.py --faithfulness-sample 10
```
