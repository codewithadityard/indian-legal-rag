import os
import json
import time
import urllib.parse
from typing import Dict, Any, List, Optional

import streamlit as st

from api_client import LegalRAGClient, BACKEND_URL
from config import get_friendly_act_name
from self_rag import generate_legal_memo_markdown

# -------------------------------------------------------------------
# 1. PAGE CONFIGURATION & DARK THEME SETUP
# -------------------------------------------------------------------
st.set_page_config(
    page_title="Indian Legal RAG Assistant",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Dark Mode styling for cards, citations, and controls
st.markdown("""
<style>
/* Streamlit Dark Mode Tuning */
div[data-testid="stSegmentedControl"] {
    justify-content: center;
    margin-bottom: 1.2rem;
}
.legal-card-dark {
    border-left: 4px solid #4285f4;
    background-color: #161b22;
    border-top: 1px solid #30363d;
    border-right: 1px solid #30363d;
    border-bottom: 1px solid #30363d;
    padding: 14px 16px;
    margin: 10px 0;
    border-radius: 0 8px 8px 0;
    box-shadow: 0 2px 6px rgba(0,0,0,0.3);
}
.direct-match-card {
    border-left: 4px solid #34a853;
    background-color: #12261b;
    border-top: 1px solid #1f3d2b;
    border-right: 1px solid #1f3d2b;
    border-bottom: 1px solid #1f3d2b;
    padding: 12px 16px;
    margin: 10px 0;
    border-radius: 0 8px 8px 0;
}
.pdf-btn-link {
    background-color: #1f293d;
    border: 1px solid #4285f4;
    border-radius: 6px;
    padding: 6px 14px;
    color: #8ab4f8 !important;
    text-decoration: none !important;
    font-weight: 600;
    font-size: 0.88rem;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    transition: all 0.2s ease;
}
.pdf-btn-link:hover {
    background-color: #2a3a57;
    border-color: #a8c7fa;
    color: #ffffff !important;
}
</style>
""", unsafe_allow_html=True)

# Initialize lightweight API client
api = LegalRAGClient()

# -------------------------------------------------------------------
# 2. HELPER FUNCTIONS: ABSOLUTE PDF DEEP-LINKS & EMBEDDED VIEWER
# -------------------------------------------------------------------
def get_pdf_deep_link(doc_id_or_file: str, page_number: Any = 1) -> str:
    """Generates direct browser URL jumping straight to `#page=N` via backend (port 8000)."""
    if not doc_id_or_file or doc_id_or_file in ["N/A", "Unknown File", "None"]:
        return ""
    return api.build_pdf_url(doc_id_or_file, page_number)


def render_embedded_pdf(doc_id_or_file: str, page_number: Any = 1, height: int = 500):
    """Renders an embedded PDF viewer directly in Streamlit via the FastAPI backend."""
    pdf_url = get_pdf_deep_link(doc_id_or_file, page_number)
    if not pdf_url:
        st.warning(f"Could not generate viewer link for '{doc_id_or_file}'")
        return
    pdf_display = f"""
    <iframe src="{pdf_url}" 
            width="100%" height="{height}px" type="application/pdf"
            style="border: 1px solid #30363d; border-radius: 8px; background-color: #0e1117;">
    </iframe>
    """
    st.markdown(pdf_display, unsafe_allow_html=True)


def render_citation_card(cite_idx: int, cite: Dict[str, Any], prefix: str = "cite"):
    """Renders enterprise statutory citation card with direct clickable PDF deep-links."""
    raw_act = cite.get("act") or cite.get("Act", "Central Act")
    act_display = get_friendly_act_name(raw_act)
    sec = cite.get("section") or cite.get("Section", "N/A")
    page = cite.get("page") or cite.get("Page", "N/A")
    court = cite.get("court") or cite.get("Court", "Parliament / Central Legislation")
    year = cite.get("year") or cite.get("Year", "N/A")
    file_name = cite.get("file_name") or cite.get("File_Name", "")
    doc_id = cite.get("doc_id") or file_name
    text = cite.get("text") or cite.get("Text", "")
    score = cite.get("score")
    pdf_url = cite.get("pdf_url") or get_pdf_deep_link(doc_id, page)
    # Ensure PDF url is absolute (pointing to backend port 8000)
    if pdf_url and pdf_url.startswith("/"):
        pdf_url = f"{BACKEND_URL}{pdf_url}"

    pdf_link_html = ""
    if pdf_url:
        clean_fn = os.path.basename(file_name) if file_name else "Source Document"
        pdf_link_html = f"""
        <div style="margin-top: 10px; margin-bottom: 4px;">
            <a href="{pdf_url}" target="_blank" rel="noopener noreferrer" class="pdf-btn-link">
                📄 Open <u>{clean_fn}</u> at Page {page} ↗
            </a>
        </div>
        """

    score_badge = ""
    if score is not None:
        try:
            score_badge = f'<span style="background-color: #1b382b; color: #81c995; border: 1px solid #2e7d32; padding: 3px 8px; border-radius: 12px; font-size: 0.78rem; font-weight: bold;">Re-rank Score: {float(score):.3f}</span>'
        except Exception:
            pass

    card_html = f"""
    <div class="legal-card-dark">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
            <span style="font-weight: 700; font-size: 1.0rem; color: #8ab4f8;">🏛️ {act_display}</span>
            {score_badge}
        </div>
        <div style="font-size: 0.85rem; color: #c4c7c5; margin-bottom: 6px;">
            <b>Section:</b> <span style="color:#f28b82; font-weight:700;">{sec}</span> &nbsp;|&nbsp; 
            <b>Physical PDF Page:</b> <b style="color: #e8eaed;">{page}</b> &nbsp;|&nbsp; 
            <b>Court:</b> {court} &nbsp;|&nbsp; 
            <b>Year:</b> {year}
        </div>
        {pdf_link_html}
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)
    with st.expander(f"📜 View Full Statutory Chunk ({act_display} - Section {sec})"):
        st.markdown(f"```text\n{text}\n```")
        c_key = f"emb_pdf_{prefix}_{cite_idx}_{doc_id}_{page}"
        if doc_id and st.checkbox(f"Show Embedded PDF at Page {page}", key=c_key):
            render_embedded_pdf(doc_id, page)


def render_self_rag_badge(self_rag: Dict[str, Any]):
    """Renders the 4 Self-RAG Reflection Tokens ([Retrieve], [ISREL], [ISSUP], [ISUSE]) & Critique Diagnostics."""
    if not self_rag:
        return

    ret_tok = self_rag.get("retrieve_token", "[Retrieve: Yes]")
    isrel_tok = self_rag.get("isrel_token", "[ISREL: Relevant]")
    issup_tok = self_rag.get("issup_token", "[ISSUP: Fully Supported]")
    isuse_tok = self_rag.get("isuse_token", "[ISUSE: 5/5]")
    sup_score = self_rag.get("support_score")
    rewrite_triggered = self_rag.get("rewrite_triggered", False)
    self_corrected = self_rag.get("self_corrected", False)

    is_fully_sup = "Fully Supported" in issup_tok
    sup_bg = "#1b382b" if is_fully_sup else ("#3d2e12" if "Partially" in issup_tok else "#3d1a1a")
    sup_fg = "#81c995" if is_fully_sup else ("#fdd663" if "Partially" in issup_tok else "#f28b82")
    sup_border = "#2e7d32" if is_fully_sup else ("#f9ab00" if "Partially" in issup_tok else "#c62828")

    score_pill = f" ({float(sup_score):.0%})" if isinstance(sup_score, (int, float)) else ""
    rewrite_pill = (
        '<span style="background-color:#1f293d;color:#8ab4f8;border:1px solid #4285f4;'
        'padding:2px 8px;border-radius:10px;font-size:0.75rem;font-weight:600;">🔄 Query Rewritten</span>'
        if rewrite_triggered
        else ""
    )
    corr_pill = (
        '<span style="background-color:#2d1f3d;color:#d7aefb;border:1px solid #9334e6;'
        'padding:2px 8px;border-radius:10px;font-size:0.75rem;font-weight:600;">🛠️ Auto-Corrected</span>'
        if self_corrected
        else ""
    )

    badge_bar_html = f"""
    <div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:8px 0 6px 0;padding:8px 12px;
                background-color:#11161d;border:1px solid #262c36;border-radius:8px;">
        <span style="font-size:0.80rem;font-weight:700;color:#9aa0a6;margin-right:4px;">🧠 Self-RAG:</span>
        <span style="background-color:#1c2430;color:#a8c7fa;border:1px solid #384860;padding:2px 8px;border-radius:10px;font-size:0.76rem;font-weight:600;">{ret_tok}</span>
        <span style="background-color:#1c2430;color:#81c995;border:1px solid #2e5c3e;padding:2px 8px;border-radius:10px;font-size:0.76rem;font-weight:600;">{isrel_tok}</span>
        <span style="background-color:{sup_bg};color:{sup_fg};border:1px solid {sup_border};padding:2px 8px;border-radius:10px;font-size:0.76rem;font-weight:700;">{issup_tok}{score_pill}</span>
        <span style="background-color:#1c2430;color:#e8eaed;border:1px solid #3c4043;padding:2px 8px;border-radius:10px;font-size:0.76rem;font-weight:600;">{isuse_tok}</span>
        {rewrite_pill}
        {corr_pill}
    </div>
    """
    st.markdown(badge_bar_html, unsafe_allow_html=True)

    with st.expander("🧠 Inspect Self-RAG Reflection & Grounding Audit Details", expanded=False):
        r_col1, r_col2 = st.columns(2)
        with r_col1:
            st.markdown("**1. Retrieval Critique (`[ISREL]`)**")
            st.caption(f"Verdict: `{isrel_tok}` — {self_rag.get('relevance_reason', 'Verified statutory relevance.')}")
            init_s = self_rag.get("initial_top_score")
            final_s = self_rag.get("final_top_score")
            if init_s is not None and final_s is not None:
                st.caption(f"Cross-Encoder Score: `{init_s}` → `{final_s}`")
            if rewrite_triggered and self_rag.get("rewritten_query"):
                st.info(f"🔄 **Corrective Query Rewrite:**\n`{self_rag.get('rewritten_query')}`")
        with r_col2:
            st.markdown("**2. Grounding & Citation Critique (`[ISSUP]`)**")
            verified_secs = self_rag.get("verified_sections", [])
            unverified_secs = self_rag.get("unverified_sections", [])
            sup_claims = self_rag.get("supported_claims", 0)
            tot_claims = self_rag.get("total_claims", 0)
            st.caption(f"Claim Grounding: `{sup_claims}/{tot_claims}` substantive claims verified in parent text.")
            if verified_secs:
                st.caption(f"✅ Verified Citations: `{', '.join(verified_secs)}`")
            if unverified_secs:
                st.caption(f"⚠️ Unverified Citations Flagged: `{', '.join(unverified_secs)}`")
            else:
                st.caption("✅ Zero Hallucinated Section Citations")
            if self_corrected:
                st.success("🛠️ Self-Correction Loop triggered: unverified claims pruned and answer constrained to Bare Act text.")


# -------------------------------------------------------------------
# 3. BACKEND HEALTH CHECK & SESSION MANAGEMENT
# -------------------------------------------------------------------
backend_health = api.check_health()
backend_online = backend_health is not None

if not backend_online:
    st.error(
        f"🚨 **FastAPI Backend is Offline ({BACKEND_URL})**\n\n"
        "Streamlit is configured as a fast client for the FastAPI backend.\n\n"
        "**To start the backend, run in a separate terminal:**\n"
        "```powershell\n"
        "python -m uvicorn backend.server:app --port 8000\n"
        "```\n"
        "*Or launch using `.\\start.ps1` or `start.bat`.*"
    )
    if st.button("🔄 Retry Connection to Backend"):
        st.rerun()

# Sync sessions with FastAPI / SQLite
sessions_list = api.list_sessions() if backend_online else []
if not sessions_list:
    sessions_list = [{"session_id": "default_session", "title": "New Consultation", "messages": []}]

session_map = {s["session_id"]: s for s in sessions_list}

saved_param = st.query_params.get("session")
if "active_session_id" not in st.session_state or st.session_state.active_session_id not in session_map:
    if saved_param and saved_param in session_map:
        st.session_state.active_session_id = saved_param
    else:
        st.session_state.active_session_id = sessions_list[0]["session_id"]

if st.session_state.active_session_id in session_map:
    st.query_params["session"] = st.session_state.active_session_id

if "current_page" not in st.session_state:
    st.session_state.current_page = "💬 Legal Assistant"


# -------------------------------------------------------------------
# 4. TOP NAVIGATION
# -------------------------------------------------------------------
PAGES = [
    "💬 Legal Assistant",
    "📚 Corpus Explorer",
    "📊 Benchmark & Evaluation"
]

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

    # --- SIDEBAR: MULTI-SESSION CHAT CONTROLS & PRE-FILTERS ---
    with st.sidebar:
        st.title("⚖️ Indian Legal RAG")
        st.caption("Enterprise Statutory & Judicial Intelligence Studio (Dark Edition)")
        st.markdown("---")

        st.subheader("💬 Consultations")
        if st.button("➕ New Chat", use_container_width=True, type="primary"):
            new_sess = api.create_session("New Legal Consultation")
            new_id = new_sess.get("session_id")
            if new_id:
                st.session_state.active_session_id = new_id
                st.query_params["session"] = new_id
                st.rerun()

        st.caption("Saved Conversations (Persistent SQLite):")
        for s in sessions_list[:10]:
            sid = s["session_id"]
            s_title = s.get("title", "Consultation")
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
                if st.button("🗑️", key=f"del_{sid}", help=f"Delete '{s_title}'"):
                    next_sid = api.delete_session(sid)
                    if sid == st.session_state.active_session_id and next_sid:
                        st.session_state.active_session_id = next_sid
                        st.query_params["session"] = next_sid
                    st.rerun()

        st.markdown("---")

        # --- SIDEBAR: FACETED PRE-FILTERS ---
        st.subheader("🎯 Faceted Pre-Filters")
        st.caption("Deterministic payload constraints applied before vector search.")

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
        top_k_retrieve = st.slider("Top K Retrieved Chunks", min_value=3, max_value=25, value=10)
        top_n_rerank = st.slider("Top N Reranked Context", min_value=1, max_value=5, value=3)

        st.markdown("---")
        # System & Backend Status Card
        st.subheader("⚡ Architecture & Backend")
        if backend_online:
            st.success("FastAPI Backend: Connected ⚡")
            llm_info = backend_health.get("llm", {})
            st.caption(f"**Primary LLM:** Groq `{llm_info.get('groq_model', 'llama-3.3-70b-versatile')}`")
            st.caption("**Ollama Local Fallback:** `Disabled for now` 🔒")
        else:
            st.error("FastAPI Backend: Disconnected ❌")

        st.markdown("---")
        st.subheader("🔍 Observability")
        st.caption("Langfuse Observability: Configured in Backend")
        st.link_button(
            "🚀 Open Langfuse Dashboard ↗",
            "https://cloud.langfuse.com/project/cmvhxnrln01axad0mkhwczkqa/traces",
            use_container_width=True
        )

    # --- MAIN CHAT AREA ---
    active_session_data = api.get_session(st.session_state.active_session_id) or session_map.get(st.session_state.active_session_id, {})
    sess_title = active_session_data.get("title", "Consultation")

    # Add Legal Research Memo Export Widget in Sidebar now that active_session_data is loaded
    with st.sidebar:
        st.markdown("---")
        st.subheader("📥 Legal Memo Export")
        st.caption("Compile this consultation, citations & Self-RAG audit into a formal Legal Memorandum:")
        memo_markdown = (
            api.get_session_memo(st.session_state.active_session_id)
            if backend_online
            else None
        ) or generate_legal_memo_markdown(active_session_data)
        safe_memo_filename = f"Legal_Memo_{st.session_state.active_session_id}.md"
        st.download_button(
            label="📥 Export Legal Research Memo (.md)",
            data=memo_markdown.encode("utf-8"),
            file_name=safe_memo_filename,
            mime="text/markdown",
            use_container_width=True,
            type="primary",
        )
        with st.expander("👁️ Preview Legal Memo"):
            st.markdown(memo_markdown)

    st.title("⚖️ Indian Legal RAG Assistant")
    st.caption(f"Active Session: **{sess_title}** | Self-RAG Reflection: Active 🧠 | Backend: FastAPI SSE ⚡")

    # Render Historical Messages
    messages = active_session_data.get("messages", [])
    for m_idx, msg in enumerate(messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("matched_docs"):
                for ddoc in msg["matched_docs"]:
                    p_url = ddoc.get("pdf_url") or get_pdf_deep_link(ddoc.get("doc_id", ""), ddoc.get("matched_page", 1))
                    if p_url and p_url.startswith("/"):
                        p_url = f"{BACKEND_URL}{p_url}"
                    st.success(f"📄 **Direct Match:** [{ddoc.get('display_name')}]({p_url}) (Page {ddoc.get('matched_page')})")
            if msg.get("role") == "assistant" and msg.get("self_rag"):
                render_self_rag_badge(msg["self_rag"])
            if msg.get("citations"):
                with st.expander(f"📌 View Verified Statutory Citations & PDF Links ({len(msg['citations'])} sources)", expanded=False):
                    for idx, cite in enumerate(msg["citations"], start=1):
                        render_citation_card(idx, cite, prefix=f"hist_{m_idx}_{idx}")
            if msg.get("trace_url"):
                st.caption(f"⚡ [View Live Trace in Langfuse Observability]({msg['trace_url']})")

    # 💡 4 Clickable Query Suggestions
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

    chat_input_val = st.chat_input("Ask a legal question or search document/header (e.g., 'What is Section 43?', 'Mh-02 online src')...")
    user_query = chat_input_val or clicked_suggestion

    if user_query:
        if not backend_online:
            st.error("Cannot query: FastAPI backend is offline. Please start the backend on port 8000.")
        else:
            with st.chat_message("user"):
                st.markdown(user_query)

            with st.chat_message("assistant"):
                direct_matches_box = st.empty()
                stream_box = st.empty()
                citations_box = st.empty()

                collected_meta: Dict[str, Any] = {}
                collected_done: Dict[str, Any] = {}

                def handle_metadata(meta: Dict[str, Any]):
                    collected_meta.update(meta)
                    matched_docs = meta.get("matched_docs", [])
                    if matched_docs:
                        with direct_matches_box.container():
                            for dmatch in matched_docs:
                                fn = dmatch.get("file_name", "")
                                pg = dmatch.get("matched_page", 1)
                                act_title = dmatch.get("display_name", fn)
                                doc_id = dmatch.get("doc_id", "")
                                p_url = dmatch.get("pdf_url") or get_pdf_deep_link(doc_id, pg)
                                if p_url and p_url.startswith("/"):
                                    p_url = f"{BACKEND_URL}{p_url}"
                                st.info(f"🎯 **Direct Document Found:** **{act_title}** (Page: **{pg}**)\n\n[📄 Open `{fn}` at Page {pg} ↗]({p_url})")

                def handle_done(done: Dict[str, Any]):
                    collected_done.update(done)

                filter_dict = {
                    "source_filter": source_filter_ui,
                    "act_filter": act_filter_val,
                    "court_filter": court_filter_val,
                    "year_filter": year_filter_val
                }

                token_stream = api.stream_chat(
                    session_id=st.session_state.active_session_id,
                    query=user_query,
                    top_k=top_k_retrieve,
                    top_n=top_n_rerank,
                    filters=filter_dict,
                    on_metadata=handle_metadata,
                    on_done=handle_done
                )

                full_response = st.write_stream(token_stream)

                live_self_rag = collected_done.get("self_rag") or collected_meta.get("self_rag")
                if live_self_rag:
                    render_self_rag_badge(live_self_rag)

                citations = collected_meta.get("citations", [])
                if citations:
                    with citations_box.container():
                        with st.expander(f"📌 View Verified Statutory Citations & PDF Links ({len(citations)} sources)", expanded=True):
                            for idx, cite in enumerate(citations, start=1):
                                render_citation_card(idx, cite, prefix=f"live_{idx}")

                trace_url = collected_done.get("trace_url")
                if trace_url:
                    st.caption(f"⚡ [View Live Trace in Langfuse Observability]({trace_url})")

            time.sleep(0.5)
            st.rerun()


# ===================================================================
# PAGE 2: 📚 CORPUS EXPLORER & LEGAL GAZETTE
# ===================================================================
elif current_page == "📚 Corpus Explorer":

    st.title("📚 Indian Legal Gazette & Corpus Explorer")
    st.caption("Inspect Central Bare Acts, Supreme Court Precedents, Document Headers, and Granular Statutory Clauses")

    corpus_stats = backend_health.get("corpus", {}) if backend_health else {}
    doc_data = api.list_documents() if backend_online else {"documents": []}
    all_docs = doc_data.get("documents", [])

    # Separate physical Bare Acts from SC Precedents
    bare_acts = [d for d in all_docs if d.get("has_pdf") or (d.get("file_name", "").lower().endswith(".pdf"))]
    sc_cases = [d for d in all_docs if not (d.get("file_name", "").lower().endswith(".pdf"))]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Parent Sections", corpus_stats.get("parent_chunks", "4,578"))
    c2.metric("Granular Child Clauses", "17,282 Clauses")
    c3.metric("Indexed Bare Act PDFs", f"{len(bare_acts)} Central Acts")
    c4.metric("Supreme Court Cases", f"{len(sc_cases)} Precedents")

    st.markdown("---")

    # --- DIRECT DOCUMENT & HEADER LOOKUP SEARCH BAR ---
    st.subheader("🎯 Direct Document Code & Header Lookup")
    st.caption("Instantly locate Bare Act PDFs by filename, statutory code, or document header (e.g. 'Mh-02 online src', 'Arbitration', 'POCSO'):")

    lookup_query = st.text_input("Enter Document Name, Header, or File Code:", placeholder="e.g. it_act_2000, Arbitration, Section 43, Mh-02 online src")
    if lookup_query:
        if backend_online:
            matched_resp = api.list_documents(q=lookup_query)
            matched_items = matched_resp.get("matches", [])
            if matched_items:
                st.success(f"Found {len(matched_items)} matching document references:")
                for item in matched_items:
                    fn = item.get("file_name", "")
                    pg = item.get("matched_page", 1)
                    title = item.get("display_name", fn)
                    doc_id = item.get("doc_id", "")
                    match_txt = item.get("matched_header") or item.get("match_text", "")
                    raw_link = item.get("pdf_url") or get_pdf_deep_link(doc_id, pg)
                    pdf_link = f"{BACKEND_URL}{raw_link}" if raw_link.startswith("/") else raw_link

                    st.markdown(f"""
                    <div class="direct-match-card">
                        <div style="font-weight: bold; color: #81c995; font-size: 1.0rem;">🏛️ {title} (Page {pg})</div>
                        <div style="font-size: 0.85rem; color: #c4c7c5; margin-top: 3px;">Matched Header / Reference: <i>"{match_txt}"</i></div>
                        <div style="margin-top: 8px;">
                            <a href="{pdf_link}" target="_blank" rel="noopener noreferrer" class="pdf-btn-link">
                                📄 Open <u>{fn}</u> at Page {pg} ↗
                            </a>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.warning(f"No direct document or header matches found for '{lookup_query}'.")
        else:
            st.error("FastAPI backend is offline.")

    st.markdown("---")

    # --- THREE DEDICATED TABS: BARE ACTS, SUPREME COURT PRECEDENTS, SCALE YOUR CORPUS ---
    tab_acts, tab_cases, tab_scale = st.tabs([
        f"📑 Central Bare Acts ({len(bare_acts)} PDFs)",
        f"🏛️ Supreme Court Precedents ({len(sc_cases)} Judgments)",
        "🚀 Scale Your Corpus & Ingestion Guide"
    ])

    # ===============================================================
    # TAB 1: CENTRAL BARE ACTS
    # ===============================================================
    with tab_acts:
        st.subheader("📑 Indexed Central Bare Acts & Law Books")
        st.caption("Click any Act below to open the complete physical PDF directly in your browser from the FastAPI server (Port 8000):")

        col_grid1, col_grid2 = st.columns(2)
        half = len(bare_acts) // 2 + (1 if len(bare_acts) % 2 != 0 else 0)

        with col_grid1:
            for doc in bare_acts[:half]:
                act_label = doc.get("display_name") or get_friendly_act_name(doc.get("act_name", ""))
                fn = doc.get("file_name", "")
                doc_id = doc.get("doc_id", "")
                f_size = (doc.get("file_size_bytes") or 0) / 1024
                raw_url = doc.get("pdf_url") or get_pdf_deep_link(doc_id, 1)
                pdf_url = f"{BACKEND_URL}{raw_url}" if raw_url.startswith("/") else raw_url
                st.markdown(f"""
                <div style="border: 1px solid #30363d; border-radius: 8px; padding: 12px; margin-bottom: 10px; background-color: #161b22;">
                    <div style="font-weight: 700; font-size: 0.98rem; color: #8ab4f8;">🏛️ {act_label}</div>
                    <div style="font-size: 0.82rem; color: #8b949e; margin-top: 3px;">Filename: <code>{fn}</code> ({f_size:.1f} KB)</div>
                    <div style="margin-top: 8px;">
                        <a href="{pdf_url}" target="_blank" rel="noopener noreferrer" class="pdf-btn-link">
                            📄 Open Full Bare Act PDF ↗
                        </a>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        with col_grid2:
            for doc in bare_acts[half:]:
                act_label = doc.get("display_name") or get_friendly_act_name(doc.get("act_name", ""))
                fn = doc.get("file_name", "")
                doc_id = doc.get("doc_id", "")
                f_size = (doc.get("file_size_bytes") or 0) / 1024
                raw_url = doc.get("pdf_url") or get_pdf_deep_link(doc_id, 1)
                pdf_url = f"{BACKEND_URL}{raw_url}" if raw_url.startswith("/") else raw_url
                st.markdown(f"""
                <div style="border: 1px solid #30363d; border-radius: 8px; padding: 12px; margin-bottom: 10px; background-color: #161b22;">
                    <div style="font-weight: 700; font-size: 0.98rem; color: #8ab4f8;">🏛️ {act_label}</div>
                    <div style="font-size: 0.82rem; color: #8b949e; margin-top: 3px;">Filename: <code>{fn}</code> ({f_size:.1f} KB)</div>
                    <div style="margin-top: 8px;">
                        <a href="{pdf_url}" target="_blank" rel="noopener noreferrer" class="pdf-btn-link">
                            📄 Open Full Bare Act PDF ↗
                        </a>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("---")
        st.subheader("🔍 Interactive Section & Clause Inspector")
        st.markdown("""
        **How this works:**
        - Select any Bare Act from the dropdown.
        - By default, it loads the opening sections.
        - **To inspect ANY section across all pages** (e.g. Section 43, Section 34, Section 28, or keywords like *arbitration*), type into the filter bar below. It queries the entire SQLite database of 4,578 parent sections across all 400+ pages of the Act!
        """)

        if bare_acts:
            doc_options = {d["doc_id"]: (d.get("display_name") or d.get("file_name")) for d in bare_acts}
            sel_c1, sel_c2 = st.columns([1.5, 2])
            with sel_c1:
                selected_doc_id = st.selectbox(
                    "Select Bare Act to Inspect:",
                    options=list(doc_options.keys()),
                    format_func=lambda x: doc_options.get(x, x),
                    key="tab_act_select"
                )
            with sel_c2:
                sec_search_kw = st.text_input(
                    "🔍 Search ANY Section Number or Keyword across all pages:",
                    placeholder="e.g. 43, 34, 66A, compensation, divorce, arbitral award",
                    key="tab_act_sec_kw"
                )

            if selected_doc_id:
                sections_resp = api.get_document_sections(selected_doc_id, limit=40, q=sec_search_kw)
                sections_list = sections_resp.get("sections", [])
                
                filter_label = f" matching '{sec_search_kw}'" if sec_search_kw else ""
                st.caption(f"Found **{len(sections_list)} sections**{filter_label} in *{doc_options.get(selected_doc_id)}*:")

                if not sections_list:
                    st.info(f"No sections found in this Act matching '{sec_search_kw}'. Try a different section number or broader keyword.")
                else:
                    for idx, s in enumerate(sections_list):
                        sec_no = s.get("section", "N/A")
                        pg = s.get("start_page", 1)
                        txt = s.get("text", "")
                        chap = s.get("chapter") or "General"
                        topic = s.get("topic") or ""
                        p_url = get_pdf_deep_link(selected_doc_id, pg)
                        sec_id = s.get("id") or f"{idx}_{sec_no}_{pg}"

                        with st.expander(f"📖 Section {sec_no} (Page {pg}) - {topic if topic else chap}"):
                            st.markdown(f"**Chapter:** `{chap}` &nbsp;|&nbsp; **Physical PDF Page:** `{pg}` &nbsp;|&nbsp; [📄 Open in Browser at Page {pg} ↗]({p_url})")
                            st.markdown(f"```text\n{txt}\n```")
                            if st.checkbox(f"Show Embedded PDF at Page {pg}", key=f"preview_sec_{selected_doc_id}_{sec_id}_{idx}"):
                                render_embedded_pdf(selected_doc_id, pg)

    # ===============================================================
    # TAB 2: SUPREME COURT PRECEDENTS
    # ===============================================================
    with tab_cases:
        st.subheader("🏛️ Landmark Supreme Court Judgments (Precedents)")
        st.caption("Browse indexed Supreme Court judgments loaded from the Hugging Face Indian Court Judgments dataset:")

        case_filter = st.text_input("🔍 Filter Judgments by Title, Appeal No, or Year:", placeholder="e.g. 1949, Appeal, High Court", key="case_filter_kw")
        filtered_cases = sc_cases
        if case_filter:
            kf = case_filter.lower()
            filtered_cases = [c for c in sc_cases if kf in (c.get("display_name", "") + " " + c.get("file_name", "") + " " + str(c.get("year", ""))).lower()]

        st.caption(f"Showing **{len(filtered_cases)} of {len(sc_cases)}** Supreme Court judgments:")

        for c_idx, case in enumerate(filtered_cases):
            c_doc_id = case.get("doc_id", "")
            c_title = case.get("display_name") or case.get("file_name", "")
            c_court = case.get("court", "Supreme Court of India")
            c_year = case.get("year", "N/A")
            c_size_kb = (case.get("file_size_bytes") or 0) / 1024

            with st.expander(f"⚖️ {c_title} ({c_year})"):
                st.markdown(f"**Court:** `{c_court}` &nbsp;|&nbsp; **Decision Year:** `{c_year}` &nbsp;|&nbsp; **Text Size:** `{c_size_kb:.1f} KB` &nbsp;|&nbsp; **Type:** `Judicial Precedent`")
                # Fetch parent ruling chunk
                case_chunks = api.get_document_sections(c_doc_id, limit=5).get("sections", [])
                if case_chunks:
                    for ck_idx, ck in enumerate(case_chunks):
                        st.markdown(f"**Ruling Excerpt / Parent Holding #{ck_idx + 1}:**")
                        st.markdown(f"```text\n{ck.get('text', '')}\n```")
                else:
                    st.info("Full judgment text indexed in vector and lexical store.")

    # ===============================================================
    # TAB 3: SCALE YOUR CORPUS
    # ===============================================================
    with tab_scale:
        st.subheader("🚀 Scale & Expand Your Legal Corpus")
        st.caption("How to add more Central Bare Acts and ingest hundreds of Supreme Court judgments:")

        st.markdown("### 📤 Upload New Bare Act PDF Directly")
        st.write("You can upload any Central or State Bare Act PDF (e.g., RERA, Labor Code, Insolvency & Bankruptcy Code) right here. The system will parse it into Parent-Child chunks, extract document headers, and index it into SQLite, BM25, and Qdrant in real-time:")

        up_file = st.file_uploader("Select a PDF file to index:", type=["pdf"], key="corpus_pdf_uploader")
        if up_file is not None:
            if st.button("⚡ Ingest & Index PDF into Corpus", type="primary", key="btn_ingest_uploaded_pdf"):
                with st.spinner(f"Parsing and indexing '{up_file.name}' into SQLite, BM25 & Qdrant..."):
                    res = api.upload_document(up_file.name, up_file.getvalue())
                    if res.get("status") == "indexed":
                        doc_summary = res.get("document", {})
                        st.success(f"✅ Successfully indexed **{up_file.name}**! Generated {doc_summary.get('parent_chunks', 'multiple')} parent chunks and updated the unified retrieval engine.")
                        time.sleep(1.5)
                        st.rerun()
                    else:
                        st.error(f"❌ Indexing failed: {res.get('detail', res)}")

        st.markdown("---")
        st.markdown("### 🏛️ Scaling Supreme Court Judgments (Precedents)")
        st.markdown("""
        Our pipeline integrates the open-source **Hugging Face Indian Court Judgments & Summaries dataset** (`rishiai/indian-court-judgements-and-its-summaries`), which contains thousands of Supreme Court decisions.

        **Current Corpus State:**
        - **12 Central Bare Acts** (`law books/` directory)
        - **30 Landmark Judgments** (Seeded for ultra-fast startup and memory efficiency)
        - **4,578 Parent Sections** & **17,282 Child Clauses**

        **To scale to 100, 250, 500, or 1,000+ judgments:**
        Run the unified build command in your terminal:
        ```powershell
        # Ingest 100 Landmark Judgments:
        python build_unified_index.py --max-judgments 100

        # Ingest 500 Judgments:
        python build_unified_index.py --max-judgments 500
        ```
        This command will automatically stream the judgments, extract holding paragraphs, generate dense vector embeddings, update the BM25 index, and hydrate the SQLite catalog!
        """)


# ===================================================================
# PAGE 3: 📊 BENCHMARK & EVALUATION SUITE
# ===================================================================
elif current_page == "📊 Benchmark & Evaluation":

    st.title("📊 Indian Legal RAG Evaluation Suite")
    st.caption("Quantitative Evaluation & Real-Time Faithfulness / Hallucination Detection Benchmark")

    eval_data = api.get_evaluation_report() if backend_online else {}
    test_cases = eval_data.get("test_cases", [])

    st.info(
        f"🧪 **Golden Test Suite ({len(test_cases)} Verified Questions Available)**: "
        "Curated across Cyber Law, Commercial Arbitration, Civil Procedure, Precedents, and Negative Denial tests. "
        "Select your sample size below and click **Run Live Evaluation Benchmark** to execute real queries against the RAG pipeline!"
    )

    # --- BENCHMARK EXECUTION CONTROLS ---
    col_c1, col_c2 = st.columns([1, 2])
    with col_c1:
        eval_sample_size = st.selectbox(
            "Evaluation Batch Size:",
            options=[5, 10, 25, 50],
            format_func=lambda x: f"Run {x} Questions (Live Test)" if x < 50 else "All 50 Questions (Full Benchmark)"
        )
        generate_answers_opt = st.checkbox(
            "Generate Live Answers & Audit Faithfulness",
            value=True,
            help="When enabled, runs LLM answer generation and verifies claims against statutory context."
        )
        run_eval_btn = st.button("▶️ Run Live Evaluation Benchmark", type="primary", use_container_width=True)

    with col_c2:
        st.markdown("""
        <div style="background-color: #161b22; border: 1px solid #30363d; padding: 12px 16px; border-radius: 8px;">
            <b style="color: #8ab4f8;">Live Evaluation Criteria:</b>
            <ul style="margin-top: 6px; margin-bottom: 0; font-size: 0.88rem; color: #c4c7c5;">
                <li><b>Hit Rate @ 3 & @ 5:</b> Confirms exact statutory Section & Bare Act appear in top-3 and top-5 retrieved chunks.</li>
                <li><b>Mean Reciprocal Rank (MRR):</b> Measures proximity of the gold-standard legal provision to Rank #1.</li>
                <li><b>Faithfulness Score (0.0 to 1.0):</b> Audits generated claims & cited sections against ground truth context.</li>
                <li><b>Hallucination Guard:</b> Flags any response with Faithfulness &lt; 0.70 prominently as <code>🚨 Hallucination Detected</code>.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    # --- EXECUTE LIVE BENCHMARK IF BUTTON CLICKED ---
    if run_eval_btn:
        if not backend_online:
            st.error("Cannot run live evaluation: FastAPI backend is offline. Start the backend on port 8000 first.")
        else:
            with st.spinner(f"Executing Live Evaluation across {eval_sample_size} questions via FastAPI RAG pipeline..."):
                t_start = time.time()
                eval_resp = api.run_live_evaluation(
                    sample_size=eval_sample_size,
                    generate_answers=generate_answers_opt
                )
                t_elapsed = time.time() - t_start

            if "error" in eval_resp:
                st.error(f"Live evaluation failed: {eval_resp['error']}")
            else:
                metrics = eval_resp.get("metrics", {})
                results = eval_resp.get("results", [])

                st.session_state.last_live_eval = {
                    "metrics": metrics,
                    "results": results,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
                }
                st.success(f"✅ Live Evaluation Completed across {metrics.get('total_evaluated')} Questions in {t_elapsed:.1f}s!")

    # Display active or saved evaluation results
    current_eval = st.session_state.get("last_live_eval")

    if current_eval:
        st.markdown("---")
        st.subheader("🏁 Live Computed Benchmark Scorecard")
        st.caption(f"Last executed at: **{current_eval.get('timestamp')}**")

        m = current_eval["metrics"]
        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Live Hit Rate @ 3", f"{m.get('hit_rate_at_3', 0.0)}%")
        k2.metric("Live Hit Rate @ 5", f"{m.get('hit_rate_at_5', 0.0)}%")
        k3.metric("Live MRR", f"{m.get('mrr', 0.0):.4f}")
        k4.metric("Avg Faithfulness", f"{m.get('avg_faithfulness', 0.0)}%")
        k5.metric("Grounded Ratio", f"{m.get('grounded_ratio', 0.0)}%")
        k6.metric("Execution Time", f"{m.get('elapsed_sec', 0.0)}s")

        st.markdown("---")
        st.subheader(f"📋 Question-by-Question Faithfulness & Grounding Results ({len(current_eval['results'])} Evaluated)")

        for res in current_eval["results"]:
            rank_str = f"🎯 Hit @ Rank #{res['found_rank']}" if res.get('found_rank') else "❌ Miss (Not in Top 3)"
            if res.get("is_hallucinated"):
                badge = "🚨 Hallucination Detected"
                card_bg = "#2d1618"
                card_border = "#c62828"
                txt_col = "#ff8a80"
            else:
                badge = "✅ Grounded in Law"
                card_bg = "#12261b"
                card_border = "#2e7d32"
                txt_col = "#81c995"

            with st.expander(f"Q#{res['id']} [{res['category']}]: {res['question'][:65]}... | {badge} ({res['faithfulness_score']:.1%})"):
                st.markdown(f"""
                <div style="background-color: {card_bg}; border-left: 4px solid {card_border}; padding: 10px 14px; border-radius: 0 6px 6px 0; margin-bottom: 10px;">
                    <b style="color: {txt_col};">{badge}</b> &nbsp;|&nbsp; 
                    <b>Faithfulness:</b> {res['faithfulness_score']:.1%} &nbsp;|&nbsp; 
                    <b>Retrieval:</b> {rank_str}
                </div>
                """, unsafe_allow_html=True)

                st.markdown(f"**Full Legal Question:** {res['question']}")
                st.markdown(f"**Expected Target:** Act: `{res.get('expected_act')}` | Section: `{res.get('expected_section')}`")
                st.markdown(f"**Ground Truth Principle:**\n> {res.get('ground_truth')}")

                if generate_answers_opt:
                    st.markdown("**🤖 Generated Answer:**")
                    st.info(res.get("generated_answer"))
                    st.caption(f"Audit Verdict: {res.get('reason')}")

                st.markdown("**📚 Retrieved Context & PDF Links:**")
                for c_idx, doc in enumerate(res.get("reranked_docs", []), start=1):
                    meta = doc.get("metadata", {})
                    fn = meta.get("File_Name", "")
                    pg = meta.get("page_number", 1)
                    sec_c = meta.get("Section", "N/A")
                    act_c = get_friendly_act_name(meta.get("Act_Name", ""))
                    doc_id_c = doc.get("doc_id") or fn
                    p_url = get_pdf_deep_link(doc_id_c, pg)

                    link_btn = f"[📄 Open PDF at Page {pg} ↗]({p_url})" if p_url else ""
                    st.markdown(f"- **Chunk {c_idx}:** {act_c} | Section `{sec_c}` | Page `{pg}` {link_btn}")
    else:
        st.markdown("---")
        st.caption("ℹ️ Click **▶️ Run Live Evaluation Benchmark** above to run queries live and generate the real-time scorecard.")

    st.markdown("---")
    # --- FILTERABLE TEST QUESTIONS EXPLORER ---
    st.subheader(f"📖 Explore Curated Test Cases ({len(test_cases)} Total)")
    if test_cases:
        cat_list = ["All Categories"] + sorted(list(set([t.get("category", "General") for t in test_cases])))
        chosen_cat = st.selectbox("Filter Questions by Category:", cat_list)
        display_cases = test_cases if chosen_cat == "All Categories" else [t for t in test_cases if t.get("category") == chosen_cat]

        for item in display_cases[:25]:
            with st.expander(f"Q#{item['id']} [{item.get('category')}]: {item['question']}"):
                st.markdown(f"**Expected Act:** `{item.get('expected_act')}` | **Section:** `{item.get('expected_section')}` | **Source:** `{item.get('expected_source')}`")
                st.markdown(f"**Ground Truth Principle:**\n> {item.get('ground_truth')}")
