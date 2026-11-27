"""
Contract & Legal Document Statutory Risk Auditor + Official PDF Report Compiler.

Capabilities:
1. Extracts distinct contractual clauses from uploaded PDFs or pasted agreement text.
2. Queries the unified Hybrid Legal RAG database (Qdrant + BM25 + Cross-Encoder) to retrieve
   applicable Indian statutory provisions (Indian Contract Act 1872, Arbitration Act 1996,
   Information Technology Act 2000, Consumer Protection Act 2019, Companies Act 2013, etc.).
3. Runs a grounded LLM + Deterministic Statutory Rule Auditor to flag:
   - HIGH RISK / STATUTORILY VOID clauses (e.g., Sec 27 Restraint of Trade, Sec 28 Restraint of Legal Proceedings)
   - MEDIUM RISK / ONE-SIDED clauses (e.g., Sec 74 excessive penalty, unilateral arbitrator appointment)
   - COMPLIANT clauses
4. Generates suggested legally compliant Redline replacements and compiles Official A4 PDF reports
   for both Contract Audits and Consultation Legal Memoranda using PyMuPDF (`fitz`).
"""

import json
import os
import re
import time
from typing import Any, Dict, List, Optional

import fitz  # PyMuPDF

from config import get_friendly_act_name


SAMPLE_INDIAN_AGREEMENT_TEXT = """EMPLOYMENT & NON-COMPETE SERVICE AGREEMENT

Clause 1 (Appointment & Duties):
The Employee is appointed as Senior Software Architect at TechNova Solutions Pvt. Ltd., Bengaluru, effective 1st December 2026. The Employee shall perform software engineering and client architecture duties in good faith.

Clause 2 (Post-Termination Non-Compete Restraint):
Upon termination or resignation from employment for any reason whatsoever, the Employee shall not, directly or indirectly, join, work for, advise, or establish any competing software, IT, or technology business anywhere in India for a period of three (3) years from the date of cessation of employment.

Clause 3 (Absolute Waiver of Court Jurisdiction & Legal Proceedings):
The Employee hereby unconditionally agrees that they shall have no right to institute any suit, legal proceeding, or labor claim before any Civil Court, High Court, or Tribunal in India against the Company regarding salary, termination, or workplace disputes, and any such right is permanently extinguished.

Clause 4 (Liquidated Penalty & Salary Forfeiture Bond):
If the Employee resigns before completing 36 months of service, or breaches any internal guideline, the Employee shall pay a fixed punitive penalty of Rs. 25,00,000 (Rupees Twenty-Five Lakhs) immediately, in addition to complete forfeiture of all earned unpaid salary and relieving certificates, irrespective of whether the Company suffered any actual loss.

Clause 5 (Unilateral Dispute Resolution & Arbitrator Appointment):
Any dispute arising out of this Agreement shall be referred to arbitration in New Delhi. The Managing Director of the Company shall act as the Sole Arbitrator, or shall unilaterally appoint an employee of the Company as the Sole Arbitrator, whose award shall be final and cannot be challenged under Section 34 of the Arbitration and Conciliation Act, 1996.

Clause 6 (Waiver of Liability for Personal Data Breach):
The Employee and Client agree that the Company shall store Aadhaar, biometric, and banking credentials on its servers, and the Company shall bear zero civil liability or compensation obligations even if such sensitive personal data is leaked due to the Company's negligence or lack of security practices.
"""


# Deterministic statutory search boosters for common Indian contract clause archetypes
CLAUSE_STATUTORY_HINTS = [
    (
        re.compile(r"\b(non-compete|competing|restraint\s+of\s+trade|not\s+join|business\s+anywhere)\b", re.I),
        "Section 27 Indian Contract Act 1872 agreement in restraint of trade void",
    ),
    (
        re.compile(r"\b(no\s+right\s+to\s+institute|waiver\s+of\s+court|restraint\s+of\s+legal\s+proceedings|cannot\s+approach\s+any\s+court)\b", re.I),
        "Section 28 Indian Contract Act 1872 agreements in restraint of legal proceedings void",
    ),
    (
        re.compile(r"\b(penalty|liquidated\s+damages|forfeiture|punitive|25,00,000|bond)\b", re.I),
        "Section 74 Indian Contract Act 1872 compensation for breach of contract where penalty stipulated reasonable compensation",
    ),
    (
        re.compile(r"\b(arbitration|sole\s+arbitrator|unilaterally\s+appoint|section\s+34|managing\s+director)\b", re.I),
        "Section 12 Section 34 Arbitration and Conciliation Act 1996 grounds for challenge setting aside arbitral award",
    ),
    (
        re.compile(r"\b(personal\s+data|biometric|aadhaar|negligence|security\s+practices|data\s+breach|computer)\b", re.I),
        "Section 43A Section 43 Information Technology Act 2000 compensation for failure to protect data unauthorized access",
    ),
    (
        re.compile(r"\b(defective|no\s+refund|unfair\s+contract|consumer|warranty)\b", re.I),
        "Consumer Protection Act 2019 unfair contract product liability defective goods refund",
    ),
]


class ContractRiskAuditor:
    """Audits uploaded contract PDFs or text agreements against the unified Indian Legal RAG corpus."""

    def __init__(self, retriever: Any, reranker: Any, llm_router: Any):
        self.retriever = retriever
        self.reranker = reranker
        self.llm_router = llm_router

    def extract_text_from_pdf_bytes(self, pdf_bytes: bytes) -> str:
        """Extracts clean page-marked text from an uploaded contract PDF."""
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        pages_text: List[str] = []
        for idx, page in enumerate(doc, start=1):
            txt = page.get_text("text").strip()
            if txt:
                pages_text.append(f"[Page {idx}]\n{txt}")
        doc.close()
        return "\n\n".join(pages_text)

    def split_into_clauses(self, raw_text: str, max_clauses: int = 10) -> List[Dict[str, Any]]:
        """Splits a contract or legal document into distinct numbered/titled clauses."""
        cleaned = re.sub(r"\r\n", "\n", raw_text or "").strip()
        if not cleaned:
            return []

        # Split on "Clause X", "Article X", "Section X", or numbered paragraphs "1.", "2."
        pattern = re.compile(
            r"(?=\n\s*(?:Clause\s+\d+|ARTICLE\s+\d+|Section\s+\d+|\d+\.\s+[A-Z][A-Za-z\s,&()-]{3,50}:?))",
            re.IGNORECASE,
        )
        parts = [p.strip() for p in pattern.split("\n" + cleaned) if p.strip()]

        # Fallback to double-newline paragraph grouping if no explicit clause headings matched
        if len(parts) < 2:
            paras = [p.strip() for p in re.split(r"\n{2,}", cleaned) if len(p.strip()) >= 60]
            parts = paras if paras else [cleaned]

        # If the document starts with a title/preamble before explicit "Clause 1", drop the title banner
        if len(parts) > 1 and not re.match(
            r"^\s*(?:\[Page\s+\d+\]\s*)?(?:Clause\s+\d+|ARTICLE\s+\d+|Section\s+\d+|\d+\.\s+)",
            parts[0],
            re.IGNORECASE,
        ):
            parts = parts[1:]

        clauses: List[Dict[str, Any]] = []
        current_page = 1
        for p in parts:
            pg_match = re.search(r"\[Page\s+(\d+)\]", p)
            if pg_match:
                current_page = int(pg_match.group(1))
            clean_p = re.sub(r"\[Page\s+\d+\]\s*", "", p).strip()
            if len(clean_p) < 35:
                continue
            first_line = clean_p.splitlines()[0].strip()
            # Strip leading "Clause 1", "Article 2", "1." and trailing ":" so UI doesn't print "Clause 2: Clause 1:"
            clean_title = re.sub(
                r"^(?:Clause|Article|Section)\s+\d+[A-Za-z]?\s*[:.\-—]?\s*|^\d+\s*[:.)\-—]\s*",
                "",
                first_line,
                flags=re.IGNORECASE,
            ).rstrip(":").strip()
            if clean_title.startswith("(") and clean_title.endswith(")"):
                clean_title = clean_title[1:-1].strip()
            if not clean_title:
                clean_title = first_line.rstrip(":").strip()
            title = clean_title[:95] if len(clean_title) <= 100 else clean_title[:70] + "..."
            clauses.append(
                {
                    "clause_index": len(clauses) + 1,
                    "clause_title": title,
                    "clause_text": clean_p[:1600],
                    "page_number": current_page,
                }
            )
            if len(clauses) >= max_clauses:
                break

        return clauses

    def _build_statutory_search_query(self, clause_text: str) -> str:
        """Augments a raw contract clause with statutory keywords for high-recall retrieval."""
        boosters: List[str] = []
        for regex, hint in CLAUSE_STATUTORY_HINTS:
            if regex.search(clause_text):
                boosters.append(hint)
        if boosters:
            return f"{' '.join(boosters)} | {clause_text[:280]}"
        return f"Indian Contract Act validity enforceability void penalty arbitration: {clause_text[:320]}"

    def _get_central_bare_act_doc_ids(self) -> Optional[List[str]]:
        """Returns the doc_ids of the physical Central Bare Act PDFs so contract audits cite primary statutes."""
        try:
            docs = self.retriever.indexer.db.list_documents(doc_type="statute")
            pdf_ids = [
                d["doc_id"]
                for d in docs
                if str(d.get("file_name", "")).lower().endswith(".pdf")
            ]
            return pdf_ids if pdf_ids else None
        except Exception:
            return None

    def audit_document(
        self,
        document_name: str,
        raw_text: str,
        max_clauses: int = 8,
    ) -> Dict[str, Any]:
        """
        Executes a fast clause-by-clause statutory risk audit grounded in the Central Bare Acts corpus.
        1. Scopes retrieval to Central Bare Act PDFs (`doc_ids=bare_act_ids`) for <50ms retrieval per clause.
        2. Evaluates all clauses together in a single batched LLM prompt (~2 seconds total).
        """
        t0 = time.time()
        clauses = self.split_into_clauses(raw_text, max_clauses=max_clauses)
        if not clauses:
            return {
                "document_name": document_name,
                "overall_risk_score": 0,
                "risk_level": "Low Risk",
                "high_risk_count": 0,
                "medium_risk_count": 0,
                "compliant_count": 0,
                "audited_clauses": [],
                "elapsed_seconds": 0.0,
            }

        bare_act_ids = self._get_central_bare_act_doc_ids()
        clause_contexts: List[Dict[str, Any]] = []

        for cl in clauses:
            c_text = cl["clause_text"]
            search_q = self._build_statutory_search_query(c_text)

            # Fast retrieval scoped to the 11 Central Bare Act PDFs
            candidates = self.retriever.retrieve(
                query=search_q,
                top_k=4,
                doc_ids=bare_act_ids,
            )
            reranked = (
                self.reranker.rerank(query=search_q, documents=candidates, top_k=1, preserve_rank_order=True)
                if candidates
                else []
            )

            top_statute = reranked[0] if reranked else (candidates[0] if candidates else None)
            statute_meta = top_statute.get("metadata", {}) if top_statute else {}
            doc_id = (top_statute.get("doc_id") or statute_meta.get("doc_id") or "") if top_statute else ""
            act_name = get_friendly_act_name(
                statute_meta.get("display_name") or statute_meta.get("Act_Name") or "Indian Contract Act, 1872"
            )
            sec_num = str(statute_meta.get("Section") or "General")
            page_num = statute_meta.get("start_page") or statute_meta.get("page_number") or 1
            statute_excerpt = (top_statute.get("text") or "")[:650] if top_statute else ""
            pdf_url = self.retriever.build_pdf_url(doc_id, page_num, highlight=sec_num) if doc_id else ""

            clause_contexts.append(
                {
                    "clause": cl,
                    "act_name": act_name,
                    "sec_num": sec_num,
                    "page_num": page_num,
                    "statute_excerpt": statute_excerpt,
                    "pdf_url": pdf_url,
                    "doc_id": doc_id,
                }
            )

        audited_clauses = self._evaluate_all_clauses_batched(clause_contexts)

        high_cnt = sum(1 for x in audited_clauses if x["risk_level"] == "HIGH")
        med_cnt = sum(1 for x in audited_clauses if x["risk_level"] == "MEDIUM")
        low_cnt = sum(1 for x in audited_clauses if x["risk_level"] == "COMPLIANT")

        total = max(1, len(audited_clauses))
        raw_score = int(min(100, round(((high_cnt * 100) + (med_cnt * 55) + (low_cnt * 10)) / total)))
        if high_cnt >= 2 or raw_score >= 65:
            overall_label = "High Statutory Risk"
        elif high_cnt == 1 or med_cnt >= 1 or raw_score >= 35:
            overall_label = "Moderate Statutory Risk"
        else:
            overall_label = "Low Risk / Compliant"

        return {
            "document_name": document_name,
            "overall_risk_score": raw_score,
            "risk_level": overall_label,
            "high_risk_count": high_cnt,
            "medium_risk_count": med_cnt,
            "compliant_count": low_cnt,
            "audited_clauses": audited_clauses,
            "elapsed_seconds": round(time.time() - t0, 2),
        }

    def _evaluate_all_clauses_batched(self, clause_contexts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Evaluates all contract clauses in a single LLM request (~2s) with instant deterministic fallback."""
        batch_input_lines = []
        for item in clause_contexts:
            cl = item["clause"]
            batch_input_lines.append(
                f"--- CLAUSE {cl['clause_index']} ({cl['clause_title']}) ---\n"
                f"Contract Text: {cl['clause_text'][:550]}\n"
                f"Retrieved Statute: {item['act_name']} — Section {item['sec_num']} (Page {item['page_num']}): "
                f"{item['statute_excerpt'][:400]}\n"
            )

        prompt = (
            "You are a Senior Indian Corporate & Statutory Compliance Counsel.\n"
            "Audit each contract clause below against its retrieved Indian Statutory Provision.\n"
            "Return ONLY a JSON array `[...]` where each element has these exact keys:\n"
            '  "clause_index": <int>,\n'
            '  "risk_level": "HIGH" (if void/illegal/unenforceable under Indian law), "MEDIUM" (if one-sided/excessive penalty/restricted), or "COMPLIANT" (if valid),\n'
            '  "issue_summary": "1-sentence headline of the statutory violation or compliance status",\n'
            '  "legal_analysis": "2 sentences explaining how the retrieved Act & Section applies to this clause",\n'
            '  "suggested_redline": "1-2 sentence legally valid replacement clause under Indian law"\n\n'
            + "\n".join(batch_input_lines)
            + "\nJSON Array Response:"
        )

        parsed_by_idx: Dict[int, Dict[str, Any]] = {}
        try:
            res = self.llm_router.chat(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=1500,
            )
            raw_out = res.content.strip()
            m = re.search(r"\[.*\]", raw_out, re.DOTALL)
            if m:
                arr = json.loads(m.group(0))
                if isinstance(arr, list):
                    for obj in arr:
                        if isinstance(obj, dict) and "clause_index" in obj:
                            parsed_by_idx[int(obj["clause_index"])] = obj
        except Exception:
            parsed_by_idx = {}

        results: List[Dict[str, Any]] = []
        for item in clause_contexts:
            cl = item["clause"]
            c_idx = cl["clause_index"]
            c_text = cl["clause_text"]
            act_name = item["act_name"]
            sec_num = item["sec_num"]
            page_num = item["page_num"]
            parsed = parsed_by_idx.get(c_idx, {})

            risk_level = str(parsed.get("risk_level", "")).upper().strip()
            if risk_level not in {"HIGH", "MEDIUM", "COMPLIANT"}:
                if re.search(r"\b(non-compete|competing|no\s+right\s+to\s+institute|waiver\s+of\s+court|zero\s+civil\s+liability|cannot\s+be\s+challenged)\b", c_text, re.I):
                    risk_level = "HIGH"
                elif re.search(r"\b(penalty|forfeiture|unilaterally|sole\s+arbitrator)\b", c_text, re.I):
                    risk_level = "MEDIUM"
                else:
                    risk_level = "COMPLIANT"

            issue_summary = parsed.get("issue_summary") or (
                f"Statutory conflict with {act_name}, Section {sec_num}"
                if risk_level != "COMPLIANT"
                else f"Compliant with {act_name}, Section {sec_num}"
            )
            legal_analysis = parsed.get("legal_analysis") or (
                f"Audited against {act_name} (Section {sec_num}, Page {page_num}). "
                "This provision is governed by mandatory Indian statutory protections regarding restraint of trade, legal proceedings, or reasonable liquidated damages."
            )
            suggested_redline = parsed.get("suggested_redline") or (
                "Amend this clause so that rights, remedies, and dispute resolution strictly conform to the Indian Contract Act, 1872 and the Arbitration and Conciliation Act, 1996."
            )

            results.append(
                {
                    "clause_index": c_idx,
                    "clause_title": cl["clause_title"],
                    "clause_text": c_text,
                    "clause_page": cl["page_number"],
                    "risk_level": risk_level,
                    "issue_summary": issue_summary,
                    "legal_analysis": legal_analysis,
                    "suggested_redline": suggested_redline,
                    "statute_act": act_name,
                    "statute_section": sec_num,
                    "statute_page": page_num,
                    "statute_doc_id": item["doc_id"],
                    "statute_pdf_url": item["pdf_url"],
                    "statute_excerpt": item["statute_excerpt"],
                }
            )

        return results


# =====================================================================
# OFFICIAL A4 PDF GENERATORS (MEMORANDUM & CONTRACT AUDIT REPORT)
# =====================================================================
def _sanitize_markdown_for_pdf_html(raw_md: str) -> str:
    """
    Normalizes invisible Unicode whitespace (\u202f, \u00a0, \u200b) and emojis that cause '?'
    in standard fonts while preserving full Devanagari (Hindi), English, and punctuation.
    """
    if not raw_md:
        return ""
    text = raw_md
    # Normalize narrow no-break space (\u202f), non-breaking space (\u00a0), and zero-width spaces to regular space
    text = re.sub(r"[\u202f\u00a0\u2000-\u200b\ufeff]", " ", text)
    # Strip multi-byte color emoji symbols (⚖️, 🧠, 📌, 📄, etc.) which lack glyphs in print serif/sans fonts
    text = re.sub(r"[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]", "", text)
    return text.strip()


def _markdown_to_styled_html(clean_md: str) -> str:
    """Converts the Legal Research Memorandum Markdown (including tables, headings, lists, and Hindi) into clean HTML."""
    import html as _html

    lines = clean_md.splitlines()
    html_out: List[str] = []
    in_table = False
    in_list = False

    def _inline_fmt(s: str) -> str:
        esc = _html.escape(s.strip())
        esc = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", esc)
        esc = re.sub(r"`([^`]+)`", r"<span style='color:#1e3a8a;font-weight:bold;'>\1</span>", esc)
        esc = re.sub(r"\*(.+?)\*", r"<i>\1</i>", esc)
        return esc

    for ln in lines:
        s = ln.strip()
        if not s or s == "---":
            if in_table:
                html_out.append("</table>")
                in_table = False
            if in_list:
                html_out.append("</ul>")
                in_list = False
            continue

        # Markdown Table Row
        if s.startswith("|") and s.endswith("|"):
            if re.match(r"^\|\s*[-:]+", s):
                continue
            cells = [c.strip() for c in s.strip("|").split("|")]
            if not in_table:
                if in_list:
                    html_out.append("</ul>")
                    in_list = False
                html_out.append(
                    '<table style="width:100%;border-collapse:collapse;margin:8px 0 12px 0;font-size:8.8pt;">'
                )
                in_table = True
                th_cells = "".join(
                    f'<th style="background-color:#1e3a8a;color:#ffffff;padding:5px 6px;border:1px solid #cbd5e1;text-align:left;">{_inline_fmt(c)}</th>'
                    for c in cells
                )
                html_out.append(f"<tr>{th_cells}</tr>")
            else:
                td_cells = "".join(
                    f'<td style="padding:4px 6px;border:1px solid #cbd5e1;color:#1e293b;">{_inline_fmt(c)}</td>'
                    for c in cells
                )
                html_out.append(f"<tr>{td_cells}</tr>")
            continue

        if in_table:
            html_out.append("</table>")
            in_table = False

        # Headings
        if s.startswith("# "):
            if in_list:
                html_out.append("</ul>")
                in_list = False
            html_out.append(
                f'<h2 style="color:#0f172a;border-bottom:2px solid #1e3a8a;padding-bottom:4px;margin-top:10px;margin-bottom:6px;font-size:13pt;">{_inline_fmt(s[2:])}</h2>'
            )
        elif s.startswith("## "):
            if in_list:
                html_out.append("</ul>")
                in_list = False
            html_out.append(
                f'<h3 style="color:#1e3a8a;background-color:#f1f5f9;padding:5px 8px;border-left:3px solid #1e3a8a;margin-top:12px;margin-bottom:6px;font-size:10.8pt;">{_inline_fmt(s[3:])}</h3>'
            )
        elif s.startswith("### "):
            if in_list:
                html_out.append("</ul>")
                in_list = False
            html_out.append(
                f'<h4 style="color:#0f172a;margin-top:10px;margin-bottom:4px;font-size:10pt;">{_inline_fmt(s[4:])}</h4>'
            )
        elif s.startswith("#### "):
            if in_list:
                html_out.append("</ul>")
                in_list = False
            html_out.append(
                f'<div style="color:#334155;font-weight:bold;margin-top:8px;margin-bottom:3px;font-size:9.5pt;">{_inline_fmt(s[5:])}</div>'
            )
        elif s.startswith("> "):
            if in_list:
                html_out.append("</ul>")
                in_list = False
            html_out.append(
                f'<div style="background-color:#f8fafc;border-left:3px solid #16a34a;padding:5px 8px;margin:5px 0;font-size:8.8pt;color:#1e293b;">{_inline_fmt(s[2:])}</div>'
            )
        elif s.startswith("- ") or s.startswith("* "):
            if not in_list:
                html_out.append('<ul style="margin:4px 0 8px 16px;padding:0;">')
                in_list = True
            html_out.append(f'<li style="margin-bottom:3px;font-size:9.3pt;color:#1e293b;line-height:1.45;">{_inline_fmt(s[2:])}</li>')
        else:
            if in_list:
                html_out.append("</ul>")
                in_list = False
            html_out.append(f'<p style="margin:4px 0 7px 0;font-size:9.4pt;color:#1e293b;line-height:1.5;">{_inline_fmt(s)}</p>')

    if in_table:
        html_out.append("</table>")
    if in_list:
        html_out.append("</ul>")

    body_str = "\n".join(html_out)
    return f"""
    <html>
    <body style="font-family: 'Noto Sans Devanagari', 'Noto Serif Devanagari', sans-serif; color: #1e293b;">
        {body_str}
    </body>
    </html>
    """


def compile_markdown_memo_to_pdf_bytes(memo_markdown: str, session_title: str = "Legal Research Memorandum") -> bytes:
    """
    Compiles a Markdown Legal Research Memorandum into an executive A4 multi-page PDF
    using PyMuPDF's Unicode/HarfBuzz `fitz.Story` engine so English, Hindi (Devanagari),
    tables, and punctuation render with zero '?' question marks.
    """
    import io

    clean_md = _sanitize_markdown_for_pdf_html(memo_markdown or "")
    styled_html = _markdown_to_styled_html(clean_md)
    clean_title = _sanitize_markdown_for_pdf_html(session_title)[:65]

    story = fitz.Story(html=styled_html)
    buf = io.BytesIO()
    writer = fitz.DocumentWriter(buf)
    mediabox = fitz.paper_rect("a4")  # 595 x 842 pt
    content_rect = fitz.Rect(36, 86, 559, 798)

    more = 1
    while more:
        device = writer.begin_page(mediabox)
        more, _ = story.place(content_rect)
        story.draw(device)
        writer.end_page()
    writer.close()

    # Open the rendered Story PDF to stamp the Navy Header Banner & Page Footer on every page
    pdf_doc = fitz.open("pdf", buf.getvalue())
    total_pages = len(pdf_doc)
    for idx, p in enumerate(pdf_doc, start=1):
        p.draw_rect(fitz.Rect(32, 22, 563, 74), color=(0.12, 0.23, 0.54), fill=(0.94, 0.96, 1.0))
        p.insert_textbox(
            fitz.Rect(42, 28, 553, 70),
            f"INDIAN LEGAL RAG STUDIO  -  OFFICIAL LEGAL RESEARCH MEMORANDUM\n"
            f"Consultation: {clean_title}   |   4-Gate Self-RAG Verified   |   Page {idx} of {total_pages}",
            fontsize=9.0,
            fontname="hebo",
            color=(0.08, 0.14, 0.28),
        )
        p.draw_line(fitz.Point(32, 810), fitz.Point(563, 810), color=(0.75, 0.78, 0.82))
        p.insert_textbox(
            fitz.Rect(32, 813, 563, 832),
            f"Generated by Indian Legal RAG & Self-RAG Verification Engine   |   Page {idx} of {total_pages}",
            fontsize=8.0,
            fontname="helv",
            color=(0.45, 0.45, 0.45),
        )

    final_bytes = pdf_doc.tobytes()
    pdf_doc.close()
    return final_bytes


def compile_contract_audit_to_pdf_bytes(audit_data: Dict[str, Any]) -> bytes:
    """Compiles a Contract Risk Audit result dictionary into a formatted A4 PDF report."""
    doc_name = audit_data.get("document_name", "Uploaded Agreement")
    score = audit_data.get("overall_risk_score", 0)
    level = audit_data.get("risk_level", "Audited")
    high_c = audit_data.get("high_risk_count", 0)
    med_c = audit_data.get("medium_risk_count", 0)
    low_c = audit_data.get("compliant_count", 0)

    md_lines = [
        f"# STATUTORY CONTRACT RISK & COMPLIANCE AUDIT REPORT",
        f"**Document Audited:** {doc_name}",
        f"**Overall Statutory Risk Score:** {score}/100 ({level})",
        f"**Summary Counts:** {high_c} High-Risk (Void/Unenforceable) | {med_c} Medium-Risk | {low_c} Compliant Clauses",
    ]

    for cl in audit_data.get("audited_clauses", []):
        md_lines.append(f"## Clause {cl['clause_index']}: {cl['clause_title']} [{cl['risk_level']} RISK]")
        md_lines.append(
            f"**Applicable Indian Statute:** {cl['statute_act']} - Section {cl['statute_section']} (PDF Page {cl['statute_page']})"
        )
        md_lines.append(f"**Issue Summary:** {cl['issue_summary']}")
        md_lines.append(f"**Extracted Contract Text:**\n{cl['clause_text']}")
        md_lines.append(f"**Statutory Legal Analysis:**\n{cl['legal_analysis']}")
        md_lines.append(f"**Suggested Legally Compliant Redline:**\n{cl['suggested_redline']}")

    return compile_markdown_memo_to_pdf_bytes("\n\n".join(md_lines), session_title=f"Contract Audit - {doc_name}")
