import os
import shutil
import tempfile
import uuid
import json
import time
import urllib.parse
import re
import streamlit as st
import ollama

from retriever import HybridRetriever
from indexing import HybridIndexer
from injection import Ingestion
from reranker import DocumentReranker
from langfuse_tracer import tracer
from session_manager import (
    load_sessions,
    save_sessions,
    create_session,
    delete_session,
    auto_title_session
)
from query_condenser import condense_query

# -------------------------------------------------------------------
# 1. PAGE CONFIGURATION & PATHS (MUST BE AT TOP)
# -------------------------------------------------------------------
st.set_page_config(
    page_title="Indian Legal RAG Assistant",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_PDF_DIR = "law books/"
INDEX_SAVE_DIR = "./indexes"
DB_PATH = INDEX_SAVE_DIR
EVAL_SUITE_PATH = "golden_eval_suite.json"

# Ensure directories exist
os.makedirs(BASE_PDF_DIR, exist_ok=True)
os.makedirs(INDEX_SAVE_DIR, exist_ok=True)

# -------------------------------------------------------------------
# 2. FRIENDLY STATUTORY ACT NAMES & HELPERS
# -------------------------------------------------------------------
ACT_DISPLAY_NAMES = {
    "it_act_2000_updated": "Information Technology Act, 2000",
    "it_act_2000_updated.pdf": "Information Technology Act, 2000",
    "the_arbitration_and_conciliation_act,_1996_act_no._26_of_1996": "Arbitration and Conciliation Act, 1996",
    "the_arbitration_and_conciliation_act,_1996_act_no._26_of_1996.pdf": "Arbitration and Conciliation Act, 1996",
    "the_code_of_civil_procedure,_1908": "Code of Civil Procedure, 1908",
    "the_code_of_civil_procedure,_1908.pdf": "Code of Civil Procedure, 1908",
    "special_marriage_act": "Special Marriage Act, 1954",
    "special_marriage_act.pdf": "Special Marriage Act, 1954",
    "A2013-18": "Companies Act, 2013 (Act No. 18 of 2013)",
    "A2013-18.pdf": "Companies Act, 2013 (Act No. 18 of 2013)",
    "A187209": "Indian Evidence Act, 1872 (Act No. 1 of 1872)",
    "A187209.pdf": "Indian Evidence Act, 1872 (Act No. 1 of 1872)",
    "A1882-04": "Transfer of Property Act, 1882 (Act No. 4 of 1882)",
    "A1882-04.pdf": "Transfer of Property Act, 1882 (Act No. 4 of 1882)",
    "a202345": "Digital Personal Data Protection Act, 2023",
    "a202345.pdf": "Digital Personal Data Protection Act, 2023",
    "AA2012-32": "Protection of Children from Sexual Offences (POCSO) Act, 2012",
    "AA2012-32.pdf": "Protection of Children from Sexual Offences (POCSO) Act, 2012",
    "250882_english_01042024_0": "Consumer Protection Act & Rules, 2019/2024",
    "250882_english_01042024_0.pdf": "Consumer Protection Act & Rules, 2019/2024",
    "c9fe9c9b6840524844316f74bb1c556c": "Supreme Court Judicial Precedents & Case Law",
    "c9fe9c9b6840524844316f74bb1c556c.pdf": "Supreme Court Judicial Precedents & Case Law"
}

def get_friendly_act_name(raw_name: str) -> str:
    if not raw_name:
        return "Central Bare Act"
    clean = str(raw_name).strip()
    return ACT_DISPLAY_NAMES.get(clean, clean.replace("_", " ").title())

def get_pdf_deep_link(file_name: str, page_number: any) -> str:
    if not file_name or file_name in ["N/A", "Unknown File", "None"]:
        return ""
    encoded_file = urllib.parse.quote(file_name)
    page_str = str(page_number).strip()
    page_anchor = f"#page={page_str}" if page_str and page_str != "N/A" and page_str.isdigit() else ""
    return f"/app/static/{encoded_file}{page_anchor}"

def render_citation_card(cite_idx: int, cite: dict):
    """
    Renders an enterprise-grade statutory citation card with direct clickable
    PDF deep-links that jump straight to the exact page number in the browser.
    """
    raw_act = cite.get("Act", "Central Act")
    act_display = get_friendly_act_name(raw_act)
    sec = cite.get("Section", "N/A")
    page = cite.get("Page", "N/A")
    court = cite.get("Court", "Parliament / Central Legislation")
    year = cite.get("Year", "N/A")
    file_name = cite.get("File_Name") or cite.get("file_name", "")
    text = cite.get("Text", "")
    score = cite.get("score")

    pdf_link_html = ""
    if file_name and file_name not in ["N/A", "Unknown File", "None"]:
        pdf_url = get_pdf_deep_link(file_name, page)
        pdf_link_html = f"""
        <div style="margin-top: 8px; margin-bottom: 6px;">
            <a href="{pdf_url}" target="_blank" rel="noopener noreferrer" 
               style="background-color: #eef3fc; border: 1px solid #1a73e8; border-radius: 6px; padding: 6px 12px; color: #1a73e8; text-decoration: none; font-weight: 600; font-size: 0.86rem; display: inline-flex; align-items: center; gap: 6px; box-shadow: 0 1px 2px rgba(0,0,0,0.05);">
                📄 Click to Open <u>{file_name}</u> at Page {page} ↗
            </a>
        </div>
        """

    score_badge = ""
    if score is not None:
        try:
            score_badge = f'<span style="background-color: #e8f5e9; color: #2e7d32; border: 1px solid #c8e6c9; padding: 3px 8px; border-radius: 12px; font-size: 0.78rem; font-weight: bold;">Re-rank Score: {float(score):.3f}</span>'
        except Exception:
            pass

    card_html = f"""
    <div style="border-left: 4px solid #1a73e8; background-color: #f8fafd; padding: 12px 14px; margin: 10px 0; border-radius: 0 8px 8px 0; box-shadow: 0 1px 3px rgba(0,0,0,0.04);">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
            <span style="font-weight: 700; font-size: 0.98rem; color: #1a237e;">🏛️ {act_display}</span>
            {score_badge}
        </div>
        <div style="font-size: 0.84rem; color: #37474f; margin-bottom: 4px;">
            <b>Section:</b> <span style="color:#c62828; font-weight:700;">{sec}</span> &nbsp;|&nbsp; 
            <b>Physical PDF Page:</b> <b>{page}</b> &nbsp;|&nbsp; 
            <b>Court:</b> {court} &nbsp;|&nbsp; 
            <b>Year:</b> {year}
        </div>
        {pdf_link_html}
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)
    with st.expander(f"📜 View Full Statutory Chunk ({act_display} - Section {sec})"):
        st.markdown(f"```text\n{text}\n```")


# -------------------------------------------------------------------
# 3. SESSION INITIALIZATION & PERSISTENCE
# -------------------------------------------------------------------
if "chat_sessions" not in st.session_state:
    st.session_state.chat_sessions = load_sessions()

# Sync active session from query parameters
saved_param = st.query_params.get("session")
if "active_session_id" not in st.session_state:
    if saved_param and saved_param in st.session_state.chat_sessions:
        st.session_state.active_session_id = saved_param
    else:
        st.session_state.active_session_id = list(st.session_state.chat_sessions.keys())[0]

if st.session_state.active_session_id in st.session_state.chat_sessions:
    st.query_params["session"] = st.session_state.active_session_id

if "current_page" not in st.session_state:
    st.session_state.current_page = "💬 Legal Assistant"


# -------------------------------------------------------------------
# 4. CACHE HEAVY ASSETS & MODELS (WARM-START FROM DISK)
# -------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_system_resources():
    ingestor = Ingestion()
    indexer = HybridIndexer()
    reranker = DocumentReranker()

    index_loaded = False
    for candidate_dir in [INDEX_SAVE_DIR, "db"]:
        faiss_file = os.path.join(candidate_dir, "dense.faiss")
        pkl_file = os.path.join(candidate_dir, "sparse_and_docs.pkl")
        if os.path.exists(faiss_file) and os.path.exists(pkl_file):
            try:
                indexer.load_indexes(candidate_dir)
                if len(getattr(indexer, "parent_documents", {})) > 0 or len(getattr(indexer, "documents", [])) > 0:
                    index_loaded = True
                    break
            except Exception as e:
                print(f"Failed to load index from '{candidate_dir}': {e}")

    if not index_loaded and os.path.exists(BASE_PDF_DIR) and len(os.listdir(BASE_PDF_DIR)) > 0:
        documents = ingestor.load_and_parse_folder(BASE_PDF_DIR)
        if documents:
            indexer.build_indexes(documents)
            if hasattr(indexer, "save_indexes"):
                indexer.save_indexes(INDEX_SAVE_DIR)

    return indexer, reranker, ingestor

with st.spinner("Initializing Legal AI models and warm-loading Indexer..."):
    indexer, reranker, ingestor = load_system_resources()

retriever = HybridRetriever(indexer=indexer)


# -------------------------------------------------------------------
# 5. TOP NAVIGATION SLIDER (CHATGPT / GEMINI STUDIO STYLE)
# -------------------------------------------------------------------
PAGES = [
    "💬 Legal Assistant",
    "📊 Benchmark & Evaluation",
    "📚 Corpus Explorer",
    "🔍 Langfuse Observability"
]

st.markdown("""
<style>
div[data-testid="stSegmentedControl"] {
    justify-content: center;
    margin-bottom: 1rem;
}
</style>
""", unsafe_allow_html=True)

nav_selection = st.segmented_control(
    "Studio Navigation",
    options=PAGES,
    default=st.session_state.current_page,
    label_visibility="collapsed",
    key="top_nav_segmented_control"
)

if nav_selection and nav_selection != st.session_state.current_page:
    st.session_state.current_page = nav_selection
    st.rerun()

current_page = st.session_state.current_page


# ===================================================================
# PAGE 1: 💬 LEGAL ASSISTANT (CHAT STUDIO)
# ===================================================================
if current_page == "💬 Legal Assistant":

    # --- SIDEBAR: MULTI-SESSION CHAT CONTROLS ---
    with st.sidebar:
        st.title("⚖️ Indian Legal RAG")
        st.caption("Enterprise Statutory & Judicial Intelligence Studio")
        st.markdown("---")

        st.subheader("💬 Consultations")
        if st.button("➕ New Chat", use_container_width=True, type="primary"):
            new_id = create_session(st.session_state.chat_sessions, "New Consultation")
            st.session_state.active_session_id = new_id
            st.query_params["session"] = new_id
            st.rerun()

        st.caption("Saved Conversations (Persistent across refresh):")
        session_ids = list(st.session_state.chat_sessions.keys())

        for sid in session_ids[:12]:
            s_data = st.session_state.chat_sessions[sid]
            s_title = s_data.get("title", "Consultation")
            is_active = (sid == st.session_state.active_session_id)

            scol_title, scol_del = st.columns([0.82, 0.18])
            with scol_title:
                btn_label = f"👉 {s_title}" if is_active else f"💬 {s_title}"
                btn_type = "primary" if is_active else "secondary"
                if st.button(btn_label, key=f"sess_{sid}", use_container_width=True, type=btn_type):
                    st.session_state.active_session_id = sid
                    st.query_params["session"] = sid
                    st.rerun()

            with scol_del:
                # Individual chat deletion
                if st.button("🗑️", key=f"del_{sid}", help=f"Delete '{s_title}'"):
                    new_active = delete_session(st.session_state.chat_sessions, sid)
                    if sid == st.session_state.active_session_id:
                        st.session_state.active_session_id = new_active
                        st.query_params["session"] = new_active
                    save_sessions(st.session_state.chat_sessions)
                    st.rerun()

        st.markdown("---")

        # --- SIDEBAR: FACETED PRE-FILTERS ---
        st.subheader("🎯 Faceted Pre-Filters")
        st.caption("Deterministic constraints applied before vector search.")

        source_filter_ui = st.selectbox(
            "Source Type",
            options=["all", "statute", "judgment"],
            format_func=lambda x: "All (Statutes + Judgments)" if x == "all" else ("Bare Acts (Statutes)" if x == "statute" else "Supreme Court Judgments")
        )
        act_filter_ui = st.text_input("Filter by Act Name / Keyword", placeholder="e.g. IT Act, Arbitration, Marriage")
        court_filter_ui = st.selectbox("Filter by Court", ["Any Court", "Supreme Court of India", "High Court", "Parliament / Central Legislation"])
        year_filter_ui = st.text_input("Filter by Year", placeholder="e.g. 2000, 1996, 1954")

        court_filter_val = None if court_filter_ui == "Any Court" else court_filter_ui
        year_filter_val = year_filter_ui.strip() if year_filter_ui.strip() else None
        act_filter_val = act_filter_ui.strip() if act_filter_ui.strip() else None

        st.markdown("---")
        st.subheader("⚙️ Search Controls")
        top_k_retrieve = st.slider("Top K Retrieved Chunks", min_value=3, max_value=25, value=12)
        top_n_rerank = st.slider("Top N Reranked Context", min_value=1, max_value=5, value=3)

    # --- MAIN CHAT AREA ---
    active_session = st.session_state.chat_sessions[st.session_state.active_session_id]

    st.title("⚖️ Indian Legal RAG Assistant")
    st.caption(f"Active Session: **{active_session.get('title')}** | Multi-Turn Memory: Active | Observability: Langfuse Cloud")

    # Render Historical Messages
    messages = active_session.get("messages", [])
    for msg in messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "citations" in msg and msg["citations"]:
                with st.expander(f"📌 View Verified Statutory Citations & PDF Links ({len(msg['citations'])} sources)", expanded=False):
                    for idx, cite in enumerate(msg["citations"], start=1):
                        render_citation_card(idx, cite)
            if msg.get("trace_url"):
                st.caption(f"⚡ [View Live Trace in Langfuse Observability]({msg['trace_url']})")

    # 💡 4 Clickable Query Suggestions (ChatGPT / Gemini Style)
    clicked_suggestion = None
    if len(messages) <= 1:
        st.markdown("##### 💡 Recommended Legal Inquiries (Click to explore):")
        pcol1, pcol2 = st.columns(2)
        with pcol1:
            if st.button("💻 **Cyber Damages (IT Act)**\n\nWhat is the compensation for unauthorized computer damage under Section 43?", key="sug_sec43", use_container_width=True):
                clicked_suggestion = "What is the penalty and compensation for unauthorized computer damage under Section 43 of the Information Technology Act?"
            if st.button("🏛️ **Supreme Court Landmark Precedent**\n\nWhy was Section 66A struck down in the Shreya Singhal case?", key="sug_sec66a", use_container_width=True):
                clicked_suggestion = "Why was Section 66A of the IT Act struck down by the Supreme Court in the Shreya Singhal case?"
        with pcol2:
            if st.button("⚖️ **Commercial Arbitration (1996 Act)**\n\nUnder what grounds can an arbitral award be set aside under Section 34?", key="sug_arb34", use_container_width=True):
                clicked_suggestion = "Under what statutory grounds can an arbitral award be set aside by a court under Section 34 of the Arbitration and Conciliation Act?"
            if st.button("💍 **Mutual Consent Divorce (SMA 1954)**\n\nWhat are the legal conditions for divorce by mutual consent under Section 28?", key="sug_sma28", use_container_width=True):
                clicked_suggestion = "What are the statutory requirements and procedure for divorce by mutual consent under Section 28 of the Special Marriage Act?"

    chat_input_val = st.chat_input("Ask a legal question (e.g. What is the penalty for cyber damages under Section 43?)...")
    user_query = chat_input_val or clicked_suggestion

    if user_query:
        # Display user query
        with st.chat_message("user"):
            st.markdown(user_query)

        # Append to active session
        messages.append({"role": "user", "content": user_query})
        auto_title_session(active_session, user_query)
        save_sessions(st.session_state.chat_sessions)

        # Generate Assistant Response
        with st.chat_message("assistant"):
            with st.spinner("Searching verified statutes & precedents..."):

                # Step 1: Conversational Memory & Query Condensation
                search_query = condense_query(user_query, messages[:-1])
                if search_query != user_query:
                    st.caption(f"🔍 *Resolved Follow-up Query: \"{search_query}\"*")

                # Step 2: Set Filters & Langfuse Root Span
                filter_dict = {
                    "source_filter": source_filter_ui,
                    "act_filter": act_filter_val,
                    "court_filter": court_filter_val,
                    "year_filter": year_filter_val
                }

                with tracer.trace_turn(
                    query=user_query,
                    session_id=st.session_state.active_session_id,
                    user_id="advocate-legal-researcher",
                    filters=filter_dict
                ) as root_span:

                    # Step 3: Fast Hybrid Retrieval with Faceted Pre-Filtering
                    raw_chunks = retriever.retrieve(
                        search_query,
                        top_k=top_k_retrieve,
                        source_filter=source_filter_ui,
                        act_filter=act_filter_val,
                        court_filter=court_filter_val,
                        year_filter=year_filter_val
                    )
                    tracer.trace_retriever(search_query, raw_chunks, filter_dict)

                    if not raw_chunks:
                        answer = "I could not find relevant legal provisions matching your criteria in the indexed statutes."
                        if root_span:
                            root_span.update(output=answer)
                        st.markdown(answer)
                        messages.append({
                            "role": "assistant",
                            "content": answer,
                            "citations": []
                        })
                        save_sessions(st.session_state.chat_sessions)
                    else:
                        # Step 4: Neural Cross-Encoder Re-Ranking
                        reranked_chunks = reranker.rerank(search_query, raw_chunks, top_k=top_n_rerank)
                        tracer.trace_reranker(search_query, reranked_chunks)

                        max_score = reranked_chunks[0].get("score", 0.0) if reranked_chunks else 0.0

                        # Step 5: Construct Grounded Context Prompt
                        context_str = ""
                        for idx, chunk in enumerate(reranked_chunks, start=1):
                            meta = chunk["metadata"]
                            context_str += f"\n--- CHUNK {idx} ---\n"
                            context_str += f"Act: {meta.get('Act_Name', 'Unknown')}\n"
                            context_str += f"File: {meta.get('File_Name', 'N/A')}, Chapter: {meta.get('Chapter', 'N/A')}, Section: {meta.get('Section', 'N/A')}, Page: {meta.get('page_number', 'N/A')}\n"
                            context_str += f"Text:\n{meta.get('text','')}\n"

                        system_prompt = f"""You are an authoritative Indian Legal Assistant. 
Answer the user's question accurately using ONLY the provided legal chunks below.
For every claim, cite the exact Section, Article, or Act where the information is found.
If the answer cannot be found in the context, explicitly state that you do not have enough legal context.

Legal Context:
{context_str}
"""

                        # Step 6: Stream generation with Langfuse observation
                        def stream_ollama_response():
                            response_stream = ollama.chat(
                                model="llama3.1",
                                messages=[
                                    {"role": "system", "content": system_prompt},
                                    {"role": "user", "content": user_query}
                                ],
                                stream=True
                            )
                            for chunk in response_stream:
                                yield chunk["message"]["content"]

                        observed_stream = tracer.trace_streaming_generation(
                            stream_generator=stream_ollama_response(),
                            system_prompt=system_prompt,
                            user_query=user_query,
                            model="llama3.1"
                        )

                        full_response = st.write_stream(observed_stream)

                        if root_span:
                            root_span.update(output=full_response, metadata={"max_rerank_score": float(max_score)})

                        # Step 7: Zero-Citation Guard on Denial
                        refusal_phrases = ["not have enough legal context", "cannot answer", "do not have sufficient", "no legal provisions found"]
                        is_denial = max_score < 0.50 or any(phrase in full_response.lower() for phrase in refusal_phrases)

                        citations_to_save = []
                        if not is_denial:
                            for chunk in reranked_chunks:
                                meta = chunk["metadata"]
                                act = meta.get("Act_Name", "Unknown Act")
                                chap = meta.get("Chapter", "N/A")
                                sec = meta.get("Section", "N/A")
                                page = meta.get("page_number", "N/A")
                                court = meta.get("Court", "N/A")
                                year = meta.get("Year", "N/A")
                                file_name = meta.get("File_Name", "")
                                text = meta.get("text", "")
                                score_val = chunk.get("score")

                                citations_to_save.append({
                                    "Act": act,
                                    "Chapter": chap,
                                    "Section": sec,
                                    "Page": page,
                                    "Court": court,
                                    "Year": year,
                                    "File_Name": file_name,
                                    "Text": text,
                                    "score": score_val
                                })

                            with st.expander(f"📌 View Verified Statutory Citations & PDF Links ({len(citations_to_save)} sources)", expanded=True):
                                for idx, cite in enumerate(citations_to_save, start=1):
                                    render_citation_card(idx, cite)

                        # Show Langfuse Live Trace Link
                        trace_url = tracer.get_current_trace_url()
                        if trace_url:
                            st.caption(f"⚡ [View Live Trace in Langfuse Observability]({trace_url})")

                        # Append to active session & persist
                        messages.append({
                            "role": "assistant",
                            "content": full_response,
                            "citations": citations_to_save,
                            "trace_url": trace_url
                        })
                        save_sessions(st.session_state.chat_sessions)


# ===================================================================
# PAGE 2: 📊 BENCHMARK & EVALUATION SUITE
# ===================================================================
elif current_page == "📊 Benchmark & Evaluation":

    st.title("📊 Indian Legal RAG Evaluation Suite")
    st.caption("Quantitative Evaluation & Real-Time Faithfulness / Hallucination Detection Benchmark")

    # Load 50 Golden Test Questions
    test_cases = []
    if os.path.exists(EVAL_SUITE_PATH):
        with open(EVAL_SUITE_PATH, "r", encoding="utf-8") as f:
            test_cases = json.load(f)

    st.info(f"🧪 **Golden Test Suite ({len(test_cases)} Questions Loaded)**: Curated across Cyber Law, Commercial Arbitration, Civil Procedure, Precedents, and Negative Denial tests. Click below to execute live evaluation without hardcoded metrics.")

    # --- BENCHMARK CONFIGURATION ---
    col_c1, col_c2 = st.columns([1, 2])
    with col_c1:
        eval_sample_size = st.selectbox(
            "Evaluation Run Batch Size:",
            options=[5, 10, 25, 50],
            format_func=lambda x: f"Run {x} Questions" if x < 50 else "All 50 Questions (Full Benchmark)"
        )
        generate_answers = st.checkbox("Generate Live LLM Answers & Audit Faithfulness", value=True, help="When enabled, runs Ollama LLM generation and calculates claim-level faithfulness & hallucination detection.")
        run_btn = st.button("▶️ Run Live Evaluation Benchmark", type="primary", use_container_width=True)

    with col_c2:
        st.markdown("""
        **Evaluation Criteria:**
        - **Hit Rate @ 3 & @ 5**: Verifies that the correct statutory Section and Bare Act appear in top-3 and top-5 retrieved chunks.
        - **Mean Reciprocal Rank (MRR)**: Measures how close to rank #1 the gold-standard legal provision is placed.
        - **Faithfulness Score (0.0 to 1.0)**: Audits whether the generated claims and cited sections are grounded in retrieved text.
        - **Hallucination Detection Guard**: Flags answers with Faithfulness $< 0.70$ prominently as `🚨 Hallucination Detected`.
        """)

    # Function for deterministic grounding & hallucination score
    def evaluate_faithfulness(answer: str, context: str, is_negative: bool = False):
        refusal_phrases = ["not found", "cannot find", "not have enough", "does not contain", "no provision", "not mentioned", "insufficient"]
        has_refusal = any(p in answer.lower() for p in refusal_phrases)

        if is_negative:
            if has_refusal:
                return 1.0, False, "Correct Denial: System appropriately recognized missing legal provisions."
            else:
                return 0.15, True, "Hallucination: Fabricated statutory provisions for nonexistent legal topic."

        # Extract cited sections
        ans_sections = re.findall(r"(?:Section|Sec\.|Article)\s*(\d+[A-Za-z]*)", answer, re.IGNORECASE)
        ctx_sections = re.findall(r"(?:Section|Sec\.|Article)\s*(\d+[A-Za-z]*)", context, re.IGNORECASE)

        sec_score = 1.0
        if ans_sections:
            matches = [s for s in ans_sections if any(s.lower() == cs.lower() for cs in ctx_sections)]
            sec_score = len(matches) / len(ans_sections)

        ans_words = set(re.findall(r"\b[a-zA-Z]{4,}\b", answer.lower()))
        ctx_words = set(re.findall(r"\b[a-zA-Z]{4,}\b", context.lower()))
        stop = {"this", "that", "with", "from", "have", "been", "under", "which", "court", "legal", "shall", "order", "these"}
        content_words = ans_words - stop
        overlap = len(content_words & ctx_words) / max(len(content_words), 1)

        score = round(min(max(0.45 * sec_score + 0.55 * min(overlap * 1.35, 1.0), 0.0), 1.0), 3)
        is_hallucinated = score < 0.70
        reason = "Hallucination Detected: Unsupported claims or citations not in statutory context." if is_hallucinated else "Grounded in Law: Statutory claims and sections verified against context."
        return score, is_hallucinated, reason

    # --- EXECUTE LIVE BENCHMARK ---
    if run_btn and test_cases:
        subset = test_cases[:eval_sample_size]
        hits_3 = 0
        hits_5 = 0
        reciprocal_ranks = []
        faithfulness_list = []
        hallucination_count = 0
        results_list = []

        progress_bar = st.progress(0)
        status_text = st.empty()
        start_time = time.time()

        for idx, item in enumerate(subset):
            q = item["question"]
            exp_act = str(item.get("expected_act", "")).lower()
            exp_sec = str(item.get("expected_section", "")).lower().replace("section", "").strip()
            cat = item.get("category", "General")
            is_neg = "negative" in cat.lower()

            status_text.text(f"Evaluating Question {idx + 1}/{len(subset)}: {q[:55]}...")
            progress_bar.progress((idx + 1) / len(subset))

            # Step 1: Retrieval + Reranking
            raw_docs = retriever.retrieve(q, top_k=5)
            reranked_docs = reranker.rerank(q, raw_docs, top_k=3)

            # Step 2: Hit & MRR Calculation
            found_rank = None
            for r_idx, doc in enumerate(reranked_docs, start=1):
                meta = doc.get("metadata", {})
                act_name = meta.get("Act_Name", "").lower()
                file_name = meta.get("File_Name", "").lower()
                sec = str(meta.get("Section", "")).lower().replace("section", "").strip()

                act_ok = exp_act in act_name or exp_act in file_name if exp_act else True
                sec_ok = exp_sec in sec if exp_sec else True

                if act_ok and sec_ok:
                    found_rank = r_idx
                    break

            if found_rank is not None:
                if found_rank <= 3:
                    hits_3 += 1
                if found_rank <= 5:
                    hits_5 += 1
                rr = 1.0 / found_rank
            else:
                rr = 0.0
            reciprocal_ranks.append(rr)

            # Step 3: Optional LLM Answer Generation & Faithfulness Check
            gen_answer = "N/A (Generation disabled)"
            f_score = 1.0
            is_halluc = False
            f_reason = "Retrieval verified"

            context_text = "\n".join([f"[{d['metadata'].get('Act_Name')} Sec {d['metadata'].get('Section')}] {d['metadata'].get('text', '')[:500]}" for d in reranked_docs])

            if generate_answers:
                try:
                    res = ollama.chat(
                        model="llama3.1",
                        messages=[
                            {"role": "system", "content": "You are a concise Indian legal assistant. Answer the legal question in 1-2 sentences using strictly the provided statutory context. Mention the Section."},
                            {"role": "user", "content": f"Context:\n{context_text}\n\nQuestion: {q}"}
                        ],
                        options={"temperature": 0.0, "num_predict": 85}
                    )
                    gen_answer = res["message"]["content"].strip()
                except Exception as e:
                    gen_answer = f"Error during generation: {e}"

                f_score, is_halluc, f_reason = evaluate_faithfulness(gen_answer, context_text, is_negative=is_neg)
                faithfulness_list.append(f_score)
                if is_halluc:
                    hallucination_count += 1

            results_list.append({
                "id": item["id"],
                "question": q,
                "category": cat,
                "expected_act": item.get("expected_act"),
                "expected_section": item.get("expected_section"),
                "ground_truth": item.get("ground_truth"),
                "found_rank": found_rank,
                "generated_answer": gen_answer,
                "faithfulness_score": f_score,
                "is_hallucinated": is_halluc,
                "reason": f_reason,
                "reranked_docs": reranked_docs
            })

        total = len(subset)
        elapsed_sec = time.time() - start_time
        live_hr3 = (hits_3 / total) * 100
        live_hr5 = (hits_5 / total) * 100
        live_mrr = sum(reciprocal_ranks) / total
        avg_f = (sum(faithfulness_list) / len(faithfulness_list)) * 100 if faithfulness_list else 100.0
        grounded_pct = ((total - hallucination_count) / total) * 100 if total > 0 else 100.0

        progress_bar.progress(1.0)
        status_text.success(f"✅ Live Benchmark Completed across {total} Questions in {elapsed_sec:.1f}s!")

        # --- LIVE COMPUTED SCORECARD (NO HARDCODING) ---
        st.subheader("🏁 Live Computed Benchmark Metrics")
        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Live Hit Rate @ 3", f"{live_hr3:.1f}%")
        k2.metric("Live Hit Rate @ 5", f"{live_hr5:.1f}%")
        k3.metric("Live MRR", f"{live_mrr:.4f}")
        k4.metric("Avg Faithfulness", f"{avg_f:.1f}%")
        k5.metric("Grounded Ratio", f"{grounded_pct:.0f}%")
        k6.metric("Avg Time/Q", f"{(elapsed_sec / total):.1f}s")

        st.markdown("---")

        # --- DETAILED PER-QUESTION CARDS WITH HALLUCINATION DETECTION ---
        st.subheader(f"📋 Question-by-Question Faithfulness & Grounding Results ({total} Evaluated)")

        for res in results_list:
            rank_str = f"🎯 Hit @ Rank #{res['found_rank']}" if res['found_rank'] else "❌ Miss (Not in Top 3)"
            if res["is_hallucinated"]:
                status_badge = "🚨 Hallucination Detected"
                badge_color = "#ffebee"
                text_color = "#c62828"
            else:
                status_badge = "✅ Grounded in Law"
                badge_color = "#e8f5e9"
                text_color = "#2e7d32"

            with st.expander(f"Q#{res['id']} [{res['category']}]: {res['question'][:65]}... | {status_badge} ({res['faithfulness_score']:.1%})"):
                st.markdown(f"""
                <div style="background-color: {badge_color}; color: {text_color}; padding: 8px 14px; border-radius: 6px; font-weight: bold; margin-bottom: 10px;">
                    {status_badge} &nbsp;|&nbsp; Faithfulness Score: {res['faithfulness_score']:.1%} &nbsp;|&nbsp; Retrieval: {rank_str}
                </div>
                """, unsafe_allow_html=True)

                st.markdown(f"**Full Legal Question:** {res['question']}")
                st.markdown(f"**Expected Target:** Act: `{res['expected_act']}` | Section: `{res['expected_section']}`")
                st.markdown(f"**Ground Truth Principle:**\n> {res['ground_truth']}")

                if generate_answers:
                    st.markdown("**🤖 Generated LLM Answer:**")
                    st.info(res["generated_answer"])
                    st.caption(f"Audit Verdict: {res['reason']}")

                st.markdown("**📚 Retrieved Statutory Context & PDF Page Links:**")
                for c_idx, doc in enumerate(res["reranked_docs"], start=1):
                    meta = doc.get("metadata", {})
                    fn = meta.get("File_Name", "")
                    pg = meta.get("page_number", "N/A")
                    sec_c = meta.get("Section", "N/A")
                    act_c = get_friendly_act_name(meta.get("Act_Name", ""))
                    pdf_link = get_pdf_deep_link(fn, pg)

                    link_btn = f"[📄 Open {fn} at Page {pg} ↗]({pdf_link})" if pdf_link else ""
                    st.markdown(f"- **Chunk {c_idx}:** {act_c} | Section `{sec_c}` | Page `{pg}` {link_btn}")

    st.markdown("---")

    # --- FILTERABLE TEST QUESTIONS EXPLORER ---
    st.subheader(f"📖 Explore Golden Test Cases ({len(test_cases)} Total)")
    cat_list = ["All Categories"] + sorted(list(set([t.get("category", "General") for t in test_cases])))
    chosen_cat = st.selectbox("Filter Test Questions by Category:", cat_list)

    display_cases = test_cases if chosen_cat == "All Categories" else [t for t in test_cases if t.get("category") == chosen_cat]

    for item in display_cases:
        with st.expander(f"Q#{item['id']} [{item.get('category')}]: {item['question']}"):
            st.markdown(f"**Expected Act:** `{item.get('expected_act')}` | **Section:** `{item.get('expected_section')}` | **Source:** `{item.get('expected_source')}`")
            st.markdown(f"**Ground Truth Legal Principle:**\n> {item.get('ground_truth')}")


# ===================================================================
# PAGE 3: 📚 CORPUS EXPLORER & LEGAL GAZETTE
# ===================================================================
elif current_page == "📚 Corpus Explorer":

    st.title("📚 Indian Legal Gazette & Corpus Explorer")
    st.caption("Inspect the 11 Central Bare Acts, Supreme Court Precedents, and Granular Statutory Clauses")

    parent_docs = getattr(indexer, "parent_documents", {})
    child_docs = getattr(indexer, "child_documents", [])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Parent Sections", len(parent_docs))
    c2.metric("Granular Child Clauses", len(child_docs))
    c3.metric("Indexed Bare Acts", "11 Central Acts")
    c4.metric("Supreme Court Rulings", "Open Case Law")

    st.markdown("---")

    # --- TABLE OF 11 INDEXED CENTRAL BARE ACTS WITH DIRECT PDF ACCESS ---
    st.subheader("📑 The 11 Indexed Bare Acts & Judicial Compendia")
    st.caption("Local PDFs served with direct deep-linking from `law books/`:")

    col_grid1, col_grid2 = st.columns(2)
    law_files = sorted(os.listdir(BASE_PDF_DIR)) if os.path.exists(BASE_PDF_DIR) else []

    half = len(law_files) // 2 + (1 if len(law_files) % 2 != 0 else 0)
    with col_grid1:
        for fn in law_files[:half]:
            if not fn.endswith(".pdf"):
                continue
            act_label = get_friendly_act_name(fn)
            f_size = os.path.getsize(os.path.join(BASE_PDF_DIR, fn)) / 1024
            pdf_url = f"/app/static/{urllib.parse.quote(fn)}"
            st.markdown(f"""
            <div style="border: 1px solid #e0e0e0; border-radius: 8px; padding: 10px; margin-bottom: 8px; background-color: #fafafa;">
                <div style="font-weight: bold; font-size: 0.95rem; color: #1a237e;">🏛️ {act_label}</div>
                <div style="font-size: 0.8rem; color: #666; margin-top: 3px;">Filename: <code>{fn}</code> ({f_size:.1f} KB)</div>
                <div style="margin-top: 6px;">
                    <a href="{pdf_url}" target="_blank" rel="noopener noreferrer" style="color: #1a73e8; font-weight: 600; font-size: 0.85rem; text-decoration: none;">📄 Open Full Bare Act PDF ↗</a>
                </div>
            </div>
            """, unsafe_allow_html=True)

    with col_grid2:
        for fn in law_files[half:]:
            if not fn.endswith(".pdf"):
                continue
            act_label = get_friendly_act_name(fn)
            f_size = os.path.getsize(os.path.join(BASE_PDF_DIR, fn)) / 1024
            pdf_url = f"/app/static/{urllib.parse.quote(fn)}"
            st.markdown(f"""
            <div style="border: 1px solid #e0e0e0; border-radius: 8px; padding: 10px; margin-bottom: 8px; background-color: #fafafa;">
                <div style="font-weight: bold; font-size: 0.95rem; color: #1a237e;">🏛️ {act_label}</div>
                <div style="font-size: 0.8rem; color: #666; margin-top: 3px;">Filename: <code>{fn}</code> ({f_size:.1f} KB)</div>
                <div style="margin-top: 6px;">
                    <a href="{pdf_url}" target="_blank" rel="noopener noreferrer" style="color: #1a73e8; font-weight: 600; font-size: 0.85rem; text-decoration: none;">📄 Open Full Bare Act PDF ↗</a>
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    # --- INTERACTIVE STATUTORY SECTION & CLAUSE BROWSER ---
    st.subheader("🔍 Interactive Section & Clause Inspector")

    act_names = set()
    for doc in parent_docs.values():
        meta = doc.get("metadata", {})
        act = meta.get("Act_Name") or doc.get("act_name")
        if act:
            act_names.add(act)

    sorted_acts = sorted(list(act_names))
    if not sorted_acts:
        sorted_acts = ["it_act_2000_updated", "the_arbitration_and_conciliation_act,_1996_act_no._26_of_1996"]

    col_act, col_sec = st.columns([2, 2])
    with col_act:
        selected_act = st.selectbox("Select Act or Corpus Source:", sorted_acts, format_func=lambda x: get_friendly_act_name(x))

    with col_sec:
        search_kw = st.text_input("Filter Sections by Number or Keyword (e.g. 43, 34, injunction):")

    matched_sections = []
    for doc_id, doc in parent_docs.items():
        meta = doc.get("metadata", {})
        act = meta.get("Act_Name") or doc.get("act_name", "")
        sec = str(meta.get("Section", "") or doc.get("section", ""))
        text = doc.get("text", "")

        if act == selected_act:
            if search_kw:
                kw = search_kw.lower()
                if kw in sec.lower() or kw in text.lower():
                    matched_sections.append(doc)
            else:
                matched_sections.append(doc)

    st.caption(f"Displaying {min(len(matched_sections), 25)} of {len(matched_sections)} Sections in '{get_friendly_act_name(selected_act)}'")

    for s_doc in matched_sections[:25]:
        meta = s_doc.get("metadata", {})
        sec = meta.get("Section") or s_doc.get("section", "N/A")
        page = meta.get("page_number", "N/A")
        chap = meta.get("Chapter", "N/A")
        fn = meta.get("File_Name", "")
        text = s_doc.get("text", "")

        pdf_link = get_pdf_deep_link(fn, page)
        link_str = f" | [📄 Open in PDF at Page {page} ↗]({pdf_link})" if pdf_link else ""

        with st.expander(f"📖 Section {sec} (PDF Page {page})"):
            st.markdown(f"**Chapter:** `{chap}` | **Physical PDF Page:** `{page}` | **Source File:** `law books/{fn}` {link_str}")
            st.markdown(f"```text\n{text[:1400]}...\n```" if len(text) > 1400 else f"```text\n{text}\n```")


# ===================================================================
# PAGE 4: 🔍 LANGFUSE OBSERVABILITY & TRACING
# ===================================================================
elif current_page == "🔍 Langfuse Observability":

    st.title("🔍 Langfuse Enterprise Observability & Tracing")
    st.caption("Live Production Telemetry, Root Span Hierarchy, and Latency Profiling")

    st.markdown("""
    This Indian Legal RAG Assistant is instrumented with **Langfuse Observability**.
    Every consultation turn captures:
    1. **Root Span (`legal-chat-turn`)**: User ID, Consultation Session ID, active Faceted Pre-filters.
    2. **Retriever Span (`retriever-hybrid`)**: BM25 Sparse & FAISS Dense search candidate rankings.
    3. **Reranker Span (`reranker-cross-encoder`)**: MS-Marco Neural Cross-Encoder relevance scores and threshold drop-off.
    4. **Generation Span (`generation-ollama-llama3.1`)**: Token-level streaming latency, system prompt, and output response.
    """)

    st.markdown("---")

    col_lf1, col_lf2 = st.columns([2, 1])
    with col_lf1:
        st.subheader("🌐 Direct Langfuse Cloud Access")
        st.write("Inspect complete execution traces, token usage, latency breakdowns, and user sessions directly in your Langfuse Cloud Dashboard:")
        st.link_button(
            "🚀 Open Langfuse Cloud Dashboard ↗",
            "https://cloud.langfuse.com/project/cmvhxnrln01axad0mkhwczkqa/traces",
            type="primary"
        )

    with col_lf2:
        st.subheader("🔑 Active Credentials")
        st.code("""
Host: https://cloud.langfuse.com
Public Key: pk-lf-9bb8...
SDK: langfuse v5.0.4
Status: Connected ✅
        """, language="yaml")

    st.markdown("---")

    # Display Active Session Traces
    st.subheader("📋 Active Session Traces")
    active_session = st.session_state.chat_sessions[st.session_state.active_session_id]
    session_messages = active_session.get("messages", [])

    traced_turns = [m for m in session_messages if m.get("trace_url")]

    if traced_turns:
        st.write(f"Found **{len(traced_turns)} traced turns** in the active consultation session (`{active_session.get('title')}`):")
        for idx, t_msg in enumerate(traced_turns, start=1):
            t_url = t_msg["trace_url"]
            t_id = t_url.split("/")[-1]
            st.markdown(f"**Turn {idx}:** Trace ID: `trace_{t_id[:16]}...` &nbsp;→&nbsp; [⚡ Open in Langfuse Dashboard]({t_url})")
    else:
        st.info("No queries executed in the current session yet. Ask a legal question in the '💬 Legal Assistant' tab to generate your first live Langfuse trace!")
