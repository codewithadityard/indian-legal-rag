"""
Conversational Query Condenser for Indian Legal RAG Assistant.

Resolves pronouns and follow-up references in multi-turn dialogues
(e.g., "What is the punishment for it?") into standalone legal queries
using LLMRouter (Groq primary -> Ollama local fallback).
"""

import re
from typing import Any, Dict, List, Optional

from llm_client import LLMRouter

PRONOUN_PATTERN = re.compile(
    r"\b(it|this|that|these|those|such|said|its|it's|he|she|they|them|above|former|latter|same)\b",
    re.IGNORECASE,
)


def needs_condensation(query: str, history_len: int) -> bool:
    """Checks if the query contains ambiguous follow-up pronouns and has prior turns."""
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
    Rewrites a follow-up query into an independent, self-contained legal question.
    Falls back safely to `user_query` if no prior context needs resolution or LLM fails.
    """
    relevant_turns = chat_history[-4:]
    if not needs_condensation(user_query, len(relevant_turns)):
        return user_query

    formatted_dialogue = ""
    for msg in relevant_turns:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = (msg.get("content") or "")[:250]
        formatted_dialogue += f"{role}: {content}\n"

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
            max_tokens=70,
        )
        condensed = res.content.strip().strip('"').strip("'")
        if condensed and len(condensed) > 5 and not condensed.lower().startswith("here"):
            return condensed
    except Exception as exc:
        print(f"Query condensation fallback ({exc}); keeping original query.")

    return user_query
