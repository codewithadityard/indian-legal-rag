"""
Court Judgment Ingestion Adapter:
Loads Indian Supreme Court judgments, decomposes them into Parent-Child chunks,
and produces document + header metadata compatible with SQLite + Qdrant + BM25.
"""

import re
from typing import Any, Dict, List

from database import make_doc_id


class CourtJudgmentLoader:
    def __init__(self, dataset_name: str = "rishiai/indian-court-judgements-and-its-summaries"):
        self.dataset_name = dataset_name
        self.dataset = None

    def load_dataset(self):
        """Loads the Hugging Face Indian court judgments dataset lazily."""
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError(
                "The 'datasets' library is required to load Hugging Face judgments. Run: pip install datasets"
            ) from exc

        print(f"Loading Indian Court Judgments from Hugging Face ({self.dataset_name})...")
        self.dataset = load_dataset(self.dataset_name, split="train")
        print(f"-> Successfully accessed {len(self.dataset)} total Supreme Court judgments!")
        return self.dataset

    def parse_judgments(self, max_cases: int = 25) -> Dict[str, Any]:
        """
        Parses `max_cases` judgments into:
        - `documents`: Virtual document registry entries per case
        - `headers_by_doc`: Case title & citation headers for direct lookup
        - `parents`: Parent case documents
        - `children`: Fine-grained summary & paragraph child chunks
        """
        if self.dataset is None:
            self.load_dataset()

        documents: List[Dict[str, Any]] = []
        headers_by_doc: Dict[str, List[Dict[str, Any]]] = {}
        parent_map: Dict[str, Dict[str, Any]] = {}
        all_children: List[Dict[str, Any]] = []

        print(f"\nProcessing up to {max_cases} Supreme Court judgments into Parent-Child chunks...")

        for idx, item in enumerate(self.dataset):
            if idx >= max_cases:
                break

            case_id = str(item.get("ID", idx + 1))
            judgment_text = (item.get("Judgment") or "").strip()
            summary_text = (item.get("Summary") or "").strip()

            first_line = judgment_text.split("\n")[0][:120].strip() if judgment_text else ""
            title = first_line if first_line else f"Supreme Court Case #{case_id}"
            file_name = f"SC_Case_{case_id}"
            doc_id = make_doc_id(file_name)
            parent_id = f"sc_judgment_{case_id}"

            year_match = re.search(r"(19\d{2}|20\d{2})", f"{title} {judgment_text[:800]}")
            year = year_match.group(1) if year_match else "N/A"

            doc_record = {
                "doc_id": doc_id,
                "file_name": file_name,
                "act_name": "Supreme Court of India",
                "display_name": f"SC Judgment #{case_id}: {title[:70]}",
                "doc_type": "judgment",
                "court": "Supreme Court of India",
                "year": year if year != "N/A" else None,
                "page_count": 1,
                "file_size_bytes": len(judgment_text.encode("utf-8")),
                "file_path": None,
            }
            documents.append(doc_record)
            headers_by_doc[doc_id] = [
                {"header_text": title, "header_level": "title", "page_number": 1},
                {"header_text": f"Case #{case_id}", "header_level": "case_id", "page_number": 1},
            ]

            parent_doc = {
                "id": parent_id,
                "doc_id": doc_id,
                "doc_type": "judgment",
                "text": judgment_text,
                "summary": summary_text,
                "metadata": {
                    "doc_id": doc_id,
                    "Act_Name": "Supreme Court of India",
                    "display_name": doc_record["display_name"],
                    "File_Name": file_name,
                    "Section": f"Case #{case_id}",
                    "Chapter": "Judicial Precedent",
                    "Court": "Supreme Court of India",
                    "Year": year,
                    "start_page": 1,
                    "end_page": 1,
                    "page_number": 1,
                    "title": title,
                    "doc_type": "judgment",
                    "case_id": case_id,
                },
            }
            parent_map[parent_id] = parent_doc

            if summary_text:
                summary_child_id = f"{parent_id}_c_summary"
                summary_header = f"[Supreme Court of India | Case #{case_id}: {title} | Legal Ratio Summary]\n"
                all_children.append({
                    "id": summary_child_id,
                    "parent_id": parent_id,
                    "child_type": "ratio_summary",
                    "raw_text": summary_text,
                    "text": summary_header + summary_text,
                    "metadata": {
                        **parent_doc["metadata"],
                        "parent_id": parent_id,
                        "child_id": summary_child_id,
                        "child_type": "ratio_summary",
                    },
                })

            raw_paragraphs = [
                p.strip()
                for p in re.split(r"\n\s*\n|\.\s{2,}", judgment_text)
                if len(p.strip()) > 100
            ]
            for c_idx, para in enumerate(raw_paragraphs[:15]):
                child_id = f"{parent_id}_c{c_idx}"
                header = f"[Supreme Court of India | Case #{case_id} | Paragraph {c_idx + 1}]\n"
                all_children.append({
                    "id": child_id,
                    "parent_id": parent_id,
                    "child_type": "judgment_paragraph",
                    "raw_text": para,
                    "text": header + para,
                    "metadata": {
                        **parent_doc["metadata"],
                        "parent_id": parent_id,
                        "child_id": child_id,
                        "child_type": "judgment_paragraph",
                    },
                })

        print(
            f"-> Judgment Ingestion Complete: {len(parent_map)} Parent Judgments, "
            f"{len(all_children)} Child Chunks."
        )
        return {
            "documents": documents,
            "headers_by_doc": headers_by_doc,
            "parents": parent_map,
            "children": all_children,
        }
