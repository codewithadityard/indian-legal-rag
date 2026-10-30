import re
import os 
import os
import shutil
from langchain_community.document_loaders import PyMuPDFLoader


class Ingestion:
    def __init__(self):
        # Section regex: Matches "58.", "59A.", "[60A.", "[69A."
        self.section_pattern = re.compile(r"^\[?(\d+[A-Z]?)\.\s+")
        # Footnote regex
        self.footnote_pattern = re.compile(r"^\d+\.\s+(Subs\.|Ins\.|Added|The words?|Section)")
        # Deterministic page marker injected during PDF loading
        self.page_marker_pattern = re.compile(r"^--- PAGE_MARKER_(\d+) ---$")
        # Structural legal child boundary regex: (1), (a), Provided, Explanation
        self.clause_pattern = re.compile(r'(?=\n\s*(?:\([a-z0-9]+\)|Provided|Explanation))', re.IGNORECASE)

    def split_section_into_children(self, parent_doc: dict) -> list:
        """
        Decomposes a Parent Section into fine-grained Child Chunks
        (subsections, clauses, provisos, explanations, or paragraphs).
        Each child chunk is enriched with the parent's statutory header.
        """
        text = parent_doc["text"]
        meta = parent_doc["metadata"]
        parent_id = parent_doc["id"]
        act_name = meta.get("Act_Name", "")
        sec_num = meta.get("Section", "")
        topic = meta.get("Topic") or ""

        header = f"[{act_name} | Section {sec_num}" + (f": {topic}" if topic else "") + "]\n"

        # Split on structural clauses
        raw_parts = self.clause_pattern.split(text)
        parts = [p.strip() for p in raw_parts if p.strip()]

        children = []
        if len(parts) <= 1:
            # If no numbered sub-clauses, check if text is long (> 700 chars)
            if len(text) > 700:
                paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
                if len(paragraphs) > 1:
                    for idx, para in enumerate(paragraphs):
                        child_id = f"{parent_id}_c{idx}"
                        children.append({
                            "id": child_id,
                            "parent_id": parent_id,
                            "child_type": "paragraph",
                            "raw_text": para,
                            "text": header + para,
                            "metadata": {**meta, "parent_id": parent_id, "child_id": child_id, "child_type": "paragraph"}
                        })
                else:
                    child_id = f"{parent_id}_c0"
                    children.append({
                        "id": child_id,
                        "parent_id": parent_id,
                        "child_type": "section",
                        "raw_text": text,
                        "text": header + text,
                        "metadata": {**meta, "parent_id": parent_id, "child_id": child_id, "child_type": "section"}
                    })
            else:
                child_id = f"{parent_id}_c0"
                children.append({
                    "id": child_id,
                    "parent_id": parent_id,
                    "child_type": "section",
                    "raw_text": text,
                    "text": header + text,
                    "metadata": {**meta, "parent_id": parent_id, "child_id": child_id, "child_type": "section"}
                })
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

                child_id = f"{parent_id}_c{idx}"
                children.append({
                    "id": child_id,
                    "parent_id": parent_id,
                    "child_type": child_type,
                    "raw_text": part,
                    "text": header + part,
                    "metadata": {**meta, "parent_id": parent_id, "child_id": child_id, "child_type": child_type}
                })

        return children

    def parse_complex_law_act(self, text: str, act_name: str = "Unknown Act", file_name: str = "Unknown File"):
        """
        Parses Bare Act text using a state-machine parser into Parent Sections.
        Automatically skips Table of Contents / Arrangement of Sections.
        """
        # Skip Table of Contents / ARRANGEMENT OF SECTIONS if present
        enactment_match = re.search(r'(ACT NO\.\s+\d+\s+OF\s+\d+|An Act to\s+|BE it enacted by)', text, re.IGNORECASE)
        if enactment_match:
            prev_marker = text[:enactment_match.start()].rfind('--- PAGE_MARKER_')
            start_pos = prev_marker if prev_marker != -1 else enactment_match.start()
            substantive_text = text[start_pos:]
        else:
            substantive_text = text

        current_chapter = None
        current_topic = None
        current_section = None
        current_page = 1
        
        current_chunk_text = []
        parent_documents = []
        
        for line in substantive_text.split('\n'):
            line = line.strip()
            if not line:
                continue

            page_match = self.page_marker_pattern.match(line)
            if page_match:
                current_page = int(page_match.group(1))
                continue
                
            # Ignore stray standalone page numbers
            if re.match(r"^\d+$", line):
                continue 
                
            # Chapter header
            if re.match(r"^(CHAPTER|PART|ORDER)\s+[IVX]+", line, re.IGNORECASE):
                current_chapter = line
                current_topic = None
                continue
                
            # Footnotes
            if self.footnote_pattern.match(line):
                current_chunk_text.append(line)
                continue
                
            # New Section trigger
            section_match = self.section_pattern.match(line)
            if section_match:
                if current_section and current_chunk_text:
                    sec_clean = current_section.replace("[", "").replace("]", "")
                    pid = f"{re.sub(r'[^a-zA-Z0-9_]', '_', act_name)}_sec_{sec_clean}_p{current_page}"
                    parent_documents.append({
                        "id": pid,
                        "metadata": {
                            "Act_Name": act_name,
                            "File_Name": file_name,
                            "Chapter": current_chapter,
                            "Topic": current_topic,
                            "Section": sec_clean,
                            "page_number": current_page,
                            "doc_type": "statute"
                        },
                        "text": "\n".join(current_chunk_text)
                    })
                
                current_section = section_match.group(1) 
                current_chunk_text = [line]
                continue
                
            # Topic Header
            is_topic = (
                len(line) < 80 
                and not re.match(r"^\(?[a-z]\)", line)
                and not self.section_pattern.match(line)
                and not self.footnote_pattern.match(line)
                and not line.endswith((".", ";", ":"))
            )
            
            if is_topic and (line.isupper() or line.istitle()):
                current_topic = line
                continue
                
            if current_section:
                current_chunk_text.append(line)

        # Final section chunk
        if current_section and current_chunk_text:
            sec_clean = current_section.replace("[", "").replace("]", "")
            pid = f"{re.sub(r'[^a-zA-Z0-9_]', '_', act_name)}_sec_{sec_clean}_p{current_page}"
            parent_documents.append({
                "id": pid,
                "metadata": {
                    "Act_Name": act_name,
                    "File_Name": file_name,
                    "Chapter": current_chapter,
                    "Topic": current_topic,
                    "Section": sec_clean,
                    "page_number": current_page,
                    "doc_type": "statute"
                },
                "text": "\n".join(current_chunk_text)
            })
            
        return parent_documents
    
    def load_and_parse_folder(self, folder_path: str):
        """
        Loads all Bare Act PDFs from a folder with accurate page markers,
        parses them into Parent Sections, and decomposes into Child Chunks.
        Returns a dict: {"parents": {parent_id: parent_doc}, "children": [child_docs]}
        """
        all_parent_map = {}
        all_children = []
        
        for file_name in os.listdir(folder_path):
            if not file_name.endswith('.pdf'):
                continue
                
            full_pdf_path = os.path.join(folder_path, file_name)
            act_name = os.path.splitext(file_name)[0]
            
            print(f"Loading and extracting with Parent-Child chunking: {file_name}...")
            loader = PyMuPDFLoader(full_pdf_path)
            pages = loader.load()
            
            # Inject deterministic page markers
            marked_pages = []
            for i, page in enumerate(pages):
                marked_pages.append(f"--- PAGE_MARKER_{i+1} ---\n" + page.page_content)
            single_act_text = "\n".join(marked_pages)
            
            parent_sections = self.parse_complex_law_act(single_act_text, act_name=act_name, file_name=file_name)
            
            for parent_doc in parent_sections:
                pid = parent_doc["id"]
                all_parent_map[pid] = parent_doc
                children = self.split_section_into_children(parent_doc)
                all_children.extend(children)
                parent_doc["metadata"]["child_count"] = len(children)

        print(f"-> Parent-Child Ingestion Complete! Extracted {len(all_parent_map)} Parent Sections and {len(all_children)} granular Child Chunks across all acts.")
        return {
            "parents": all_parent_map,
            "children": all_children
        }

