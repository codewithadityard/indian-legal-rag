"""
Conversational Query Condenser for Indian Legal RAG Assistant:
Resolves pronouns and context dependencies in multi-turn dialogues
(e.g., "Why was it struck down?") into standalone legal search queries.
"""

import re
from typing import List, Dict, Any
import ollama

PRONOUN_PATTERN = re.compile(r'\b(it|this|that|these|those|such|said|its|it\'s|he|she|they|them|above|former|latter)\b', re.IGNORECASE)


def needs_condensation(query: str, history_len: int) -> bool:
    """Checks if the query contains ambiguous context references and has history to resolve."""
    if history_len < 2:
        return False
    # If the query is very short or has pronouns
    words = query.strip().split()
    if len(words) <= 7 or PRONOUN_PATTERN.search(query):
        return True
    return False


def condense_query(user_query: str, chat_history: List[Dict[str, Any]], model: str = "llama3.1") -> str:
    """
    Rewrites a follow-up user query into an independent, self-contained legal question.
    If condensation is not needed or fails, safely falls back to original query.
    """
    # Filter only recent turns (last 3 messages)
    relevant_turns = chat_history[-3:]
    if not needs_condensation(user_query, len(relevant_turns)):
        return user_query

    # Format dialogue history
    formatted_dialogue = ""
    for msg in relevant_turns:
        role = "User" if msg["role"] == "user" else "Assistant"
        content = msg.get("content", "")[:250]  # truncate assistant text to avoid bloat
        formatted_dialogue += f"{role}: {content}\n"

    prompt = f"""You are a legal search query rewriter. 
Given the chat history and the user's follow-up question, rewrite the follow-up question into a single, standalone legal question that contains all necessary Act names, section numbers, or subject matter from the history.
Do NOT answer the question. Do NOT add pleasantries. Return ONLY the rewritten question.

Chat History:
{formatted_dialogue}

Follow-up Question: {user_query}
Standalone Question:"""

    try:
        response = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.0, "num_predict": 60}
        )
        condensed = response.get("message", {}).get("content", "").strip()
        # Clean up any surrounding quotes
        condensed = condensed.strip('"').strip("'")
        if condensed and len(condensed) > 5 and not condensed.startswith("Here"):
            return condensed
    except Exception as e:
        print(f"Query condensation fallback: {e}")

    return user_query
