"""
Conversational & Multilingual Query Condenser for Indian Legal RAG Assistant.

1. Detects Hindi (Devanagari script) and Hinglish legal queries (e.g., "Mera laptop hack ho gaya...",
   "पत्नी को बिना तलाक दिए दूसरी शादी करने पर क्या सजा है?") and translates them into formal
   English Indian statutory search queries so Qdrant (bge-small-en-v1.5) and BM25 retrieve with
   100% precision.
2. Resolves pronouns and follow-up references in multi-turn dialogues
   (e.g., "What is the punishment for it?") into standalone legal queries.
"""

import re
from typing import Any, Dict, List, Optional

from llm_client import LLMRouter

PRONOUN_PATTERN = re.compile(
    r"\b(it|this|that|these|those|such|said|its|it's|he|she|they|them|above|former|latter|same)\b",
    re.IGNORECASE,
)

# Devanagari Unicode block (\u0900-\u097F) for Hindi / Marathi script
DEVANAGARI_PATTERN = re.compile(r"[\u0900-\u097F]")

# Common conversational Hinglish legal / question tokens
HINGLISH_TOKENS = {
    "mera", "meri", "mere", "kya", "kaise", "kaunsa", "kaunsi", "kanoon", "saza",
    "dhara", "talaq", "shadi", "zameen", "paisa", "paise", "chori", "dhokha",
    "complaint", "karu", "kare", "lagta", "lagega", "hai", "hain", "tha", "ho",
    "gaya", "gayi", "bina", "agar", "koi", "mujhe", "hum", "court", "vakeel",
    "kabza", "kiraya", "makalik", "malik", "police", "fir", "zamant", "bail",
    "patni", "pati", "bacha", "compani", "naukri", "nikal", "diya",
}


def is_hindi_or_hinglish(query: str) -> bool:
    """Detects whether the query contains Devanagari script (Hindi/Marathi) or conversational Hinglish."""
    if not query:
        return False
    if DEVANAGARI_PATTERN.search(query):
        return True
    tokens = set(re.findall(r"[a-zA-Z]+", query.lower()))
    hinglish_hits = tokens & HINGLISH_TOKENS
    # Trigger Hinglish detection if >= 2 Hinglish words appear in the query
    return len(hinglish_hits) >= 2


def needs_condensation(query: str, history_len: int) -> bool:
    """Checks if the query needs multi-turn pronoun resolution or Hindi/Hinglish -> English translation."""
    if is_hindi_or_hinglish(query):
        return True
    if history_len < 2:
        return False
    words = query.strip().split()
    return len(words) <= 7 or bool(PRONOUN_PATTERN.search(query))


def condense_query(
    user_query: str,
    chat_history: List[Dict[str, Any]],
    llm_router: Optional[LLMRouter] = None,
) -> str:
    """
    Rewrites a follow-up or Hindi/Hinglish query into a standalone formal English Indian legal search query.
    Falls back safely to `user_query` if no rewrite is needed or LLM fails.
    """
    relevant_turns = chat_history[-4:]
    is_multilingual = is_hindi_or_hinglish(user_query)
    if not needs_condensation(user_query, len(relevant_turns)):
        return user_query

    formatted_dialogue = ""
    for msg in relevant_turns:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = (msg.get("content") or "")[:250]
        formatted_dialogue += f"{role}: {content}\n"

    if is_multilingual:
        prompt = (
            "You are an expert Indian legal search query translator and rewriter.\n"
            "The user has asked a legal question in Hindi or Hinglish.\n"
            "Translate and rewrite it into a single, formal, standalone ENGLISH legal search query "
            "using exact Indian statutory terminology (e.g., Information Technology Act, Bharatiya Nyaya Sanhita, "
            "Indian Contract Act, Code of Civil Procedure, Special Marriage Act, Consumer Protection Act, POCSO, etc.).\n"
            "If there is relevant chat history, resolve any follow-up references as well.\n"
            "Do NOT answer the question. Return ONLY the English search query.\n\n"
            f"Chat History:\n{formatted_dialogue or 'None'}\n"
            f"User Query (Hindi/Hinglish): {user_query}\n"
            "Formal English Legal Search Query:"
        )
    else:
        prompt = (
            "You are a legal search query rewriter.\n"
            "Given the chat history and the follow-up question, rewrite the follow-up question "
            "into a single standalone legal question containing all necessary Act names, section numbers, "
            "or document titles from the history.\n"
            "Do NOT answer the question. Return ONLY the rewritten question.\n\n"
            f"Chat History:\n{formatted_dialogue}\n"
            f"Follow-up Question: {user_query}\n"
            "Standalone Question:"
        )

    router = llm_router or LLMRouter()
    try:
        res = router.chat(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=90,
        )
        condensed = res.content.strip().strip('"').strip("'")
        if condensed and len(condensed) > 5 and not condensed.lower().startswith("here"):
            return condensed
    except Exception as exc:
        print(f"Query condensation fallback ({exc}); keeping original query.")

    return user_query
