"""
Parent-Child Legal & General PDF Ingestion Pipeline.

Supports two complementary parsing modes:
1. Bare Act State-Machine Parser: Extracts Chapters, Topics, Sections, and
   child clauses/provisos/explanations from Indian statutory PDFs with exact
   start_page / end_page tracking.
2. General Header-Aware Fallback Parser: Handles non-Bare-Act PDFs (notifications,
   circulars, compendiums, custom docs like 'MH-02_online_src.pdf') by extracting
   prominent headings and building page-grounded parent-child chunks.

Also extracts normalized document headers (`document_headers`) for direct PDF
lookup and hard metadata filtering.
"""

import os
import re
from typing import Any, Dict, List, Optional, Tuple

from config import get_friendly_act_name
from database import make_doc_id


def infer_year_from_context(file_name: str, act_name: str, text_sample: str = "") -> Optional[str]:
    """Extracts a 4-digit statutory/document year from filename, title, or opening text."""
    combined = f"{file_name} {act_name}"
    match = re.search(r"(18\d{2}|19\d{2}|20\d{2})", combined)
    if match:
        return match.group(1)

    low = combined.lower()
    known_years = {
        "special_marriage": "1954",
        "bharatiya_nyaya_sanhita": "2023",
        "companies_act": "2013",
        "information_technology": "2000",
        "inidan_contract": "1872",
        "indian_contract": "1872",
        "protection_of_children": "2012",
        "transfer_act_of_property": "1882",
        "constitution_of_india": "1950",
    }
    for key, yr in known_years.items():
        if key in low:
            return yr

    if text_sample:
        act_yr = re.search(r"ACT\s+NO\.?\s*\d+\s+OF\s+(18\d{2}|19\d{2}|20\d{2})", text_sample[:2500], re.IGNORECASE)
        if act_yr:
            return act_yr.group(1)
    return None


def infer_court_from_context(doc_type: str, act_name: str, text_sample: str = "") -> str:
    """Infers issuing court or legislative body from document metadata."""
    low = f"{act_name} {text_sample[:800]}".lower()
    if doc_type == "judgment" or "supreme court" in low:
        return "Supreme Court of India"
    if "high court" in low:
        return "High Court"
    if doc_type == "general":
        return "Government / Regulatory Source"
    return "Parliament / Central Legislation"


class Ingestion:
    """Parses Bare Act and general PDFs into Document Bundles (Doc + Headers + Parents + Children)."""

    def __init__(self):
        # Section regex: Matches "58.", "59A.", "[60A.", "103."
        self.section_pattern = re.compile(r"^\[?(\d+[A-Z]?)\.\s+(.+)$")
        # Footnote regex: "1. Subs.", "2. Added..." — kept inside section, not a new section cut
        self.footnote_pattern = re.compile(r"^\d+\.\s+(Subs\.|Ins\.|Added|The words?|Section|Omitted)")
        # Deterministic page marker injected during PDF loading
        self.page_marker_pattern = re.compile(r"^--- PAGE_MARKER_(\d+) ---$")
        # Structural legal child boundary regex: (1), (a), Provided, Explanation
        self.clause_pattern = re.compile(
            r"(?=\n\s*(?:\([a-z0-9]+\)|Provided|Explanation))",
            re.IGNORECASE,
        )
        self.chapter_pattern = re.compile(r"^(CHAPTER|PART|ORDER|SCHEDULE)\s+[IVX0-9A-Z]+", re.IGNORECASE)

    # -----------------------------------------------------------------
    # PDF TEXT & FONT-AWARE HEADER EXTRACTION
    # -----------------------------------------------------------------
    def _load_pdf_pages(self, full_pdf_path: str) -> List[Dict[str, Any]]:
        """Reads a PDF page-by-page using PyMuPDF (fitz) with text & visual heading hints."""
        try:
            import fitz  # PyMuPDF
        except ImportError as exc:
            raise ImportError(
                "PyMuPDF ('pymupdf') is required to read PDFs. Run: pip install pymupdf"
            ) from exc

        pages_data: List[Dict[str, Any]] = []
        with fitz.open(full_pdf_path) as doc:
            for idx, page in enumerate(doc, start=1):
                text = page.get_text("text") or ""
                visual_headings = self._extract_visual_headings_from_page(page)
                pages_data.append({
                    "page_number": idx,
                    "text": text,
                    "visual_headings": visual_headings,
                })
        return pages_data

    def _extract_visual_headings_from_page(self, page) -> List[str]:
        """Detects visually prominent headings (larger font or bold first lines) on a PDF page."""
        headings: List[str] = []
        try:
            page_dict = page.get_text("dict")
            spans_info = []
            font_sizes = []
            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    line_text = "".join(s.get("text", "") for s in line.get("spans", [])).strip()
                    if not line_text or len(line_text) > 140 or len(line_text) < 3:
                        continue
                    sizes = [s.get("size", 0.0) for s in line.get("spans", []) if s.get("text", "").strip()]
                    flags = [s.get("flags", 0) for s in line.get("spans", []) if s.get("text", "").strip()]
                    if not sizes:
                        continue
                    avg_size = sum(sizes) / len(sizes)
                    is_bold = any((f & 16) != 0 for f in flags)
                    font_sizes.append(avg_size)
                    spans_info.append((line_text, avg_size, is_bold))

            if not font_sizes:
                return []
            sorted_sizes = sorted(font_sizes)
            median_size = sorted_sizes[len(sorted_sizes) // 2]

            for line_text, avg_size, is_bold in spans_info:
                if re.match(r"^\d+$", line_text):
                    continue
                if avg_size >= median_size * 1.15 or (is_bold and len(line_text) <= 90 and not line_text.endswith(".")):
                    headings.append(line_text)
        except Exception:
            return []
        return headings[:15]

    # -----------------------------------------------------------------
    # CHILD SPLITTING (SHARED ACROSS STATUTE & GENERAL PARENTS)
    # -----------------------------------------------------------------
    def split_section_into_children(self, parent_doc: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Decomposes a Parent Section into fine-grained Child Chunks
        (subsections, clauses, provisos, explanations, or paragraphs).
        Each child chunk carries the parent's statutory/document header for better embeddings.
        """
        text = parent_doc["text"]
        meta = parent_doc["metadata"]
        parent_id = parent_doc["id"]
        act_name = meta.get("Act_Name", "")
        display_name = meta.get("display_name") or get_friendly_act_name(act_name)
        sec_num = meta.get("Section", "")
        topic = meta.get("Topic") or ""

        header = f"[{display_name} | Section {sec_num}" + (f": {topic}" if topic else "") + "]\n"

        raw_parts = self.clause_pattern.split(text)
        parts = [p.strip() for p in raw_parts if p.strip()]

        children: List[Dict[str, Any]] = []
        if len(parts) <= 1:
            if len(text) > 700:
                paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
                if len(paragraphs) <= 1:
                    # Sentence/window chunking fallback for long unbroken blocks
                    paragraphs = self._sliding_word_windows(text, window_words=110, overlap_words=25)
                for idx, para in enumerate(paragraphs):
                    children.append(self._make_child_dict(parent_id, idx, "paragraph", para, header, meta))
            else:
                children.append(self._make_child_dict(parent_id, 0, "section", text, header, meta))
        else:
            for idx, part in enumerate(parts):
                child_type = "preamble" if idx == 0 else "clause"
                part_lower = part.lower()
                if part_lower.startswith("provided"):
                    child_type = "proviso"
                elif part_lower.startswith("explanation"):
                    child_type = "explanation"
                elif re.match(r"^\(\d+\)", part):
                    child_type = "subsection"
                elif re.match(r"^\([a-z]\)", part, re.IGNORECASE):
                    child_type = "clause"
                children.append(self._make_child_dict(parent_id, idx, child_type, part, header, meta))

        return children

    def _sliding_word_windows(self, text: str, window_words: int = 110, overlap_words: int = 25) -> List[str]:
        words = text.split()
        if len(words) <= window_words:
            return [text]
        chunks = []
        step = max(window_words - overlap_words, 20)
        for i in range(0, len(words), step):
            segment = " ".join(words[i : i + window_words])
            if segment:
                chunks.append(segment)
            if i + window_words >= len(words):
                break
        return chunks

    def _make_child_dict(
        self,
        parent_id: str,
        idx: int,
        child_type: str,
        raw_text: str,
        header: str,
        meta: Dict[str, Any],
    ) -> Dict[str, Any]:
        child_id = f"{parent_id}_c{idx}"
        return {
            "id": child_id,
            "parent_id": parent_id,
            "child_type": child_type,
            "raw_text": raw_text,
            "text": header + raw_text,
            "metadata": {
                **meta,
                "parent_id": parent_id,
                "child_id": child_id,
                "child_type": child_type,
            },
        }

    # -----------------------------------------------------------------
    # MODE 1: BARE ACT STATE-MACHINE PARSER
    # -----------------------------------------------------------------
    def parse_complex_law_act(
        self,
        text: str,
        act_name: str = "Unknown Act",
        file_name: str = "Unknown File",
        doc_id: Optional[str] = None,
        year: Optional[str] = None,
        court: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Parses Bare Act text using a state-machine parser into Parent Sections.
        Accurately records both start_page and end_page for each section.
        """
        resolved_doc_id = doc_id or make_doc_id(file_name)
        display_name = get_friendly_act_name(file_name if file_name != "Unknown File" else act_name)
        resolved_year = year or infer_year_from_context(file_name, act_name, text)
        resolved_court = court or infer_court_from_context("statute", act_name, text)

        # Skip Table of Contents / Arrangement of Sections when enactment clause is found
        enactment_match = re.search(
            r"(ACT NO\.\s+\d+\s+OF\s+\d+|An Act to\s+|BE it enacted by|WE, THE PEOPLE OF INDIA)",
            text,
            re.IGNORECASE,
        )
        if enactment_match:
            prev_marker = text[: enactment_match.start()].rfind("--- PAGE_MARKER_")
            start_pos = prev_marker if prev_marker != -1 else enactment_match.start()
            substantive_text = text[start_pos:]
        else:
            substantive_text = text

        current_chapter = None
        current_topic = None
        current_section = None
        current_page = 1
        section_start_page = 1

        current_chunk_text: List[str] = []
        parent_documents: List[Dict[str, Any]] = []

        def _flush_section():
            if not (current_section and current_chunk_text):
                return
            sec_clean = current_section.replace("[", "").replace("]", "")
            seq = len(parent_documents)
            pid = f"{resolved_doc_id}_sec_{sec_clean}_p{section_start_page}_{seq}"
            parent_documents.append({
                "id": pid,
                "doc_id": resolved_doc_id,
                "doc_type": "statute",
                "text": "\n".join(current_chunk_text),
                "metadata": {
                    "doc_id": resolved_doc_id,
                    "Act_Name": act_name,
                    "display_name": display_name,
                    "File_Name": file_name,
                    "Chapter": current_chapter,
                    "Topic": current_topic,
                    "Section": sec_clean,
                    "Court": resolved_court,
                    "Year": resolved_year or "N/A",
                    "start_page": section_start_page,
                    "end_page": current_page,
                    "page_number": section_start_page,
                    "doc_type": "statute",
                },
            })

        for line in substantive_text.split("\n"):
            line = line.strip()
            if not line:
                continue

            page_match = self.page_marker_pattern.match(line)
            if page_match:
                current_page = int(page_match.group(1))
                continue

            if re.match(r"^\d+$", line):
                continue

            if self.chapter_pattern.match(line):
                current_chapter = line
                current_topic = None
                continue

            if self.footnote_pattern.match(line):
                current_chunk_text.append(line)
                continue

            section_match = self.section_pattern.match(line)
            if section_match:
                _flush_section()
                current_section = section_match.group(1)
                section_start_page = current_page
                current_chunk_text = [line]
                continue

            is_topic = (
                len(line) < 90
                and not re.match(r"^\(?[a-z0-9]+\)", line)
                and not self.section_pattern.match(line)
                and not self.footnote_pattern.match(line)
                and not line.endswith((".", ";", ":"))
            )
            if is_topic and (line.isupper() or line.istitle()):
                current_topic = line
                continue

            if current_section:
                current_chunk_text.append(line)

        _flush_section()
        return parent_documents

    # -----------------------------------------------------------------
    # MODE 2: HEADER-AWARE GENERAL PDF FALLBACK PARSER
    # -----------------------------------------------------------------
    def parse_general_pdf_pages(
        self,
        pages_data: List[Dict[str, Any]],
        file_name: str,
        act_name: str,
        doc_id: str,
        year: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Fallback parser for non-Bare-Act PDFs (notices, circulars, compendiums,
        custom user documents like 'MH-02_online_src.pdf').
        Produces page-grounded Parent sections so any PDF is searchable and deep-linkable.
        """
        display_name = get_friendly_act_name(file_name)
        resolved_court = infer_court_from_context("general", act_name)
        parent_documents: List[Dict[str, Any]] = []

        for page_item in pages_data:
            page_num = page_item["page_number"]
            text = (page_item.get("text") or "").strip()
            if not text:
                continue

            visual_headings = page_item.get("visual_headings") or []
            page_heading = visual_headings[0] if visual_headings else self._first_meaningful_line(text)
            pid = f"{doc_id}_page_{page_num}"

            parent_documents.append({
                "id": pid,
                "doc_id": doc_id,
                "doc_type": "general",
                "text": text,
                "metadata": {
                    "doc_id": doc_id,
                    "Act_Name": act_name,
                    "display_name": display_name,
                    "File_Name": file_name,
                    "Chapter": page_heading or f"Page {page_num}",
                    "Topic": page_heading,
                    "Section": f"Page {page_num}",
                    "Court": resolved_court,
                    "Year": year or "N/A",
                    "start_page": page_num,
                    "end_page": page_num,
                    "page_number": page_num,
                    "doc_type": "general",
                },
            })

        return parent_documents

    def _first_meaningful_line(self, text: str) -> str:
        for line in text.splitlines():
            clean = line.strip()
            if len(clean) >= 4 and not re.match(r"^\d+$", clean):
                return clean[:120]
        return ""

    # -----------------------------------------------------------------
    # HEADER EXTRACTION FOR DIRECT PDF LOOKUP
    # -----------------------------------------------------------------
    def extract_document_headers(
        self,
        pages_data: List[Dict[str, Any]],
        parent_sections: List[Dict[str, Any]],
        file_name: str,
        display_name: str,
    ) -> List[Dict[str, Any]]:
        """
        Collects document title, page visual headings, chapters, topics, and section titles
        so queries mentioning a document code or header resolve straight to the PDF + page.
        """
        headers: List[Dict[str, Any]] = [
            {
                "header_text": display_name,
                "header_level": "title",
                "page_number": 1,
            },
            {
                "header_text": os.path.splitext(file_name)[0],
                "header_level": "filename",
                "page_number": 1,
            },
        ]

        # 1. Prominent visual headings & top lines from early pages
        for page_item in pages_data:
            pnum = page_item["page_number"]
            for vh in page_item.get("visual_headings", []):
                headers.append({
                    "header_text": vh,
                    "header_level": "heading",
                    "page_number": pnum,
                })
            if pnum <= 3:
                first_line = self._first_meaningful_line(page_item.get("text", ""))
                if first_line:
                    headers.append({
                        "header_text": first_line,
                        "header_level": "page_title",
                        "page_number": pnum,
                    })

        # 2. Structural headers extracted from Parent sections
        for parent in parent_sections:
            meta = parent.get("metadata", {})
            pnum = int(meta.get("start_page") or 1)
            if meta.get("Chapter"):
                headers.append({
                    "header_text": str(meta["Chapter"]),
                    "header_level": "chapter",
                    "page_number": pnum,
                })
            if meta.get("Topic"):
                headers.append({
                    "header_text": str(meta["Topic"]),
                    "header_level": "topic",
                    "page_number": pnum,
                })
            # Extract first line of section (e.g., "43. Penalty and compensation for damage...")
            first_sec_line = self._first_meaningful_line(parent.get("text", ""))
            if first_sec_line and meta.get("Section"):
                headers.append({
                    "header_text": first_sec_line[:160],
                    "header_level": "section",
                    "page_number": pnum,
                })

        return headers

    # -----------------------------------------------------------------
    # SINGLE-PDF & FOLDER INGESTION ENTRYPOINTS
    # -----------------------------------------------------------------
    def parse_single_pdf(self, full_pdf_path: str) -> Dict[str, Any]:
        """
        Parses one PDF into a complete structured bundle:
        {
            "document": {...},
            "headers": [...],
            "parents": {parent_id: parent_doc},
            "children": [child_docs]
        }
        """
        file_name = os.path.basename(full_pdf_path)
        act_name = os.path.splitext(file_name)[0]
        doc_id = make_doc_id(file_name)
        display_name = get_friendly_act_name(file_name)
        file_size = os.path.getsize(full_pdf_path) if os.path.exists(full_pdf_path) else 0

        pages_data = self._load_pdf_pages(full_pdf_path)
        page_count = len(pages_data)

        marked_pages = [
            f"--- PAGE_MARKER_{p['page_number']} ---\n{p['text']}"
            for p in pages_data
        ]
        single_act_text = "\n".join(marked_pages)
        year = infer_year_from_context(file_name, act_name, single_act_text)

        parent_sections = self.parse_complex_law_act(
            single_act_text,
            act_name=act_name,
            file_name=file_name,
            doc_id=doc_id,
            year=year,
        )

        # Automatic fallback for non-Bare-Act PDFs (e.g., circulars, custom docs like MH-02)
        doc_type = "statute"
        if len(parent_sections) < 2:
            general_sections = self.parse_general_pdf_pages(
                pages_data,
                file_name=file_name,
                act_name=act_name,
                doc_id=doc_id,
                year=year,
            )
            if general_sections:
                parent_sections = general_sections
                doc_type = "general"

        headers = self.extract_document_headers(
            pages_data=pages_data,
            parent_sections=parent_sections,
            file_name=file_name,
            display_name=display_name,
        )

        parent_map: Dict[str, Dict[str, Any]] = {}
        all_children: List[Dict[str, Any]] = []
        for parent_doc in parent_sections:
            pid = parent_doc["id"]
            children = self.split_section_into_children(parent_doc)
            parent_doc["metadata"]["child_count"] = len(children)
            parent_map[pid] = parent_doc
            all_children.extend(children)

        return {
            "document": {
                "doc_id": doc_id,
                "file_name": file_name,
                "act_name": act_name,
                "display_name": display_name,
                "doc_type": doc_type,
                "court": infer_court_from_context(doc_type, act_name, single_act_text),
                "year": year,
                "page_count": page_count,
                "file_size_bytes": file_size,
                "file_path": full_pdf_path,
            },
            "headers": headers,
            "parents": parent_map,
            "children": all_children,
        }

    def load_and_parse_folder(self, folder_path: str) -> Dict[str, Any]:
        """
        Loads all PDFs in `folder_path`, producing merged documents, headers,
        Parent Sections, and Child Chunks ready for SQLite + Qdrant + BM25 indexing.
        """
        all_documents: List[Dict[str, Any]] = []
        headers_by_doc: Dict[str, List[Dict[str, Any]]] = {}
        all_parent_map: Dict[str, Dict[str, Any]] = {}
        all_children: List[Dict[str, Any]] = []

        if not os.path.exists(folder_path):
            print(f"Warning: PDF folder '{folder_path}' does not exist.")
            return {
                "documents": [],
                "headers_by_doc": {},
                "parents": {},
                "children": [],
            }

        for file_name in sorted(os.listdir(folder_path)):
            if not file_name.lower().endswith(".pdf"):
                continue

            full_pdf_path = os.path.join(folder_path, file_name)
            print(f"Parsing PDF (Parent-Child + Headers): {file_name}...")
            bundle = self.parse_single_pdf(full_pdf_path)

            doc_info = bundle["document"]
            all_documents.append(doc_info)
            headers_by_doc[doc_info["doc_id"]] = bundle["headers"]
            all_parent_map.update(bundle["parents"])
            all_children.extend(bundle["children"])

            print(
                f"  -> {doc_info['file_name']} [{doc_info['doc_type']}]: "
                f"{len(bundle['parents'])} parents, {len(bundle['children'])} children, "
                f"{len(bundle['headers'])} headers ({doc_info['page_count']} pages)"
            )

        print(
            f"-> Folder Ingestion Complete: {len(all_documents)} PDFs | "
            f"{len(all_parent_map)} Parents | {len(all_children)} Child Chunks."
        )
        return {
            "documents": all_documents,
            "headers_by_doc": headers_by_doc,
            "parents": all_parent_map,
            "children": all_children,
        }
