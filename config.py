"""
Centralized configuration and statutory metadata mappings for Indian Legal RAG.
"""

import os
import re

try:
    from dotenv import load_dotenv
    load_dotenv()
    if not os.getenv("GROQ_API_KEY") and os.path.exists(".env.example"):
        load_dotenv(".env.example")
except ImportError:
    pass

# Ensure offline huggingface loading without 5 retries / network freezes
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
if os.getenv("HF_HUB_OFFLINE") is None:
    os.environ["HF_HUB_OFFLINE"] = "1"
if os.getenv("TRANSFORMERS_OFFLINE") is None:
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


# --- Storage & Index Paths ---
BASE_PDF_DIR = os.getenv("PDF_STORAGE_DIR", "law books")
PDF_DIR = BASE_PDF_DIR
INDEX_DIR = os.getenv("INDEX_DIR", "indexes")
SQLITE_DB_PATH = os.getenv("SQLITE_DB_PATH", os.path.join("data", "legal_rag.db"))
QDRANT_PATH = os.getenv("QDRANT_PATH", "qdrant_storage")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "legal_child_chunks")
BM25_INDEX_PATH = os.getenv("BM25_INDEX_PATH", os.path.join("data", "bm25_index.pkl"))
EVAL_SUITE_PATH = os.getenv("EVAL_SUITE_PATH", "golden_eval_suite.json")
EVAL_REPORT_PATH = os.getenv("EVAL_REPORT_PATH", "evaluation_report.md")

# --- Model Configuration ---
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# --- Canonical Display Names for Actual `law books/` Files + Legacy Aliases ---
ACT_DISPLAY_NAMES = {
    # Current files in `law books/`
    "Bharatiya_Nyaya_Sanhita": "Bharatiya Nyaya Sanhita, 2023",
    "Bharatiya_Nyaya_Sanhita.pdf": "Bharatiya Nyaya Sanhita, 2023",
    "companies_act": "Companies Act, 2013",
    "companies_act.pdf": "Companies Act, 2013",
    "Constitution_of_India": "Constitution of India",
    "Constitution_of_India.pdf": "Constitution of India",
    "consumer_protection_act_2019": "Consumer Protection Act, 2019",
    "consumer_protection_act_2019.pdf": "Consumer Protection Act, 2019",
    "Information_technology_act": "Information Technology Act, 2000",
    "Information_technology_act.pdf": "Information Technology Act, 2000",
    "inidan_contract_act": "Indian Contract Act, 1872",
    "inidan_contract_act.pdf": "Indian Contract Act, 1872",
    "MINISTRY_OF_LAW_AND_JUSTICE": "Ministry of Law and Justice Compendium",
    "MINISTRY_OF_LAW_AND_JUSTICE.pdf": "Ministry of Law and Justice Compendium",
    "protection_of_children": "Protection of Children from Sexual Offences (POCSO) Act, 2012",
    "protection_of_children.pdf": "Protection of Children from Sexual Offences (POCSO) Act, 2012",
    "special_marriage_act": "Special Marriage Act, 1954",
    "special_marriage_act.pdf": "Special Marriage Act, 1954",
    "the_arbitration_and_conciliation_act,_1996_act_no._26_of_1996": "Arbitration and Conciliation Act, 1996",
    "the_arbitration_and_conciliation_act,_1996_act_no._26_of_1996.pdf": "Arbitration and Conciliation Act, 1996",
    "the_code_of_civil_procedure,_1908": "Code of Civil Procedure, 1908",
    "the_code_of_civil_procedure,_1908.pdf": "Code of Civil Procedure, 1908",
    "transfer_act_of_property": "Transfer of Property Act, 1882",
    "transfer_act_of_property.pdf": "Transfer of Property Act, 1882",
    # Legacy aliases (for backward compatibility with older indexes/evals)
    "it_act_2000_updated": "Information Technology Act, 2000",
    "it_act_2000_updated.pdf": "Information Technology Act, 2000",
    "A2013-18": "Companies Act, 2013 (Act No. 18 of 2013)",
    "A2013-18.pdf": "Companies Act, 2013 (Act No. 18 of 2013)",
    "A187209": "Indian Contract Act, 1872",
    "A187209.pdf": "Indian Contract Act, 1872",
    "A1882-04": "Transfer of Property Act, 1882",
    "A1882-04.pdf": "Transfer of Property Act, 1882",
    "a202345": "Digital Personal Data Protection Act, 2023",
    "a202345.pdf": "Digital Personal Data Protection Act, 2023",
    "AA2012-32": "Protection of Children from Sexual Offences (POCSO) Act, 2012",
    "AA2012-32.pdf": "Protection of Children from Sexual Offences (POCSO) Act, 2012",
    "250882_english_01042024_0": "Consumer Protection Act & Rules, 2019/2024",
    "250882_english_01042024_0.pdf": "Consumer Protection Act & Rules, 2019/2024",
}


_LOWER_ACT_DISPLAY_NAMES = {k.lower(): v for k, v in ACT_DISPLAY_NAMES.items()}


def get_friendly_act_name(raw_name: str) -> str:
    """Maps a raw file stem or filename to a readable statutory title (case-insensitive)."""
    if not raw_name:
        return "Legal Document"
    clean = str(raw_name).strip()
    low = clean.lower()
    if low in _LOWER_ACT_DISPLAY_NAMES:
        return _LOWER_ACT_DISPLAY_NAMES[low]
    stem = os.path.splitext(clean)[0]
    if stem.lower() in _LOWER_ACT_DISPLAY_NAMES:
        return _LOWER_ACT_DISPLAY_NAMES[stem.lower()]
    return stem.replace("_", " ").replace("-", " ").strip().title()


def normalize_lookup_text(text: str) -> str:
    """
    Normalizes document names, codes, and headers for reliable matching.
    Example: 'MH-02_online_src.pdf' -> 'mh 02 online src'
    """
    if not text:
        return ""
    text = re.sub(r"\.pdf$", "", text.strip(), flags=re.IGNORECASE)
    text = re.sub(r"[^a-zA-Z0-9]+", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()
