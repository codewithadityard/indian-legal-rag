"""
Session Manager for Indian Legal RAG Assistant:
Provides ChatGPT-style persistent multi-session chat storage.
Saves conversations locally to 'chat_sessions.json' so users never lose history.
"""

import json
import os
import uuid
from datetime import datetime
from typing import Dict, Any, Optional

SESSIONS_FILE = "chat_sessions.json"


def load_sessions(filepath: str = SESSIONS_FILE) -> Dict[str, Any]:
    """Loads all chat sessions from disk. If not found, initializes a default session."""
    if os.path.exists(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict) and data:
                    return data
        except Exception as e:
            print(f"Warning: Failed to load {filepath}: {e}")

    # Create default initial session if missing
    default_id = f"session_{uuid.uuid4().hex[:8]}"
    return {
        default_id: {
            "id": default_id,
            "title": "Welcome Consultation",
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "messages": [
                {
                    "role": "assistant",
                    "content": "Namaste! I am your Indian Legal RAG Assistant. Ask me any question regarding Indian Central Bare Acts or Supreme Court Judgments.",
                    "citations": []
                }
            ]
        }
    }


def save_sessions(sessions: Dict[str, Any], filepath: str = SESSIONS_FILE) -> None:
    """Persists all chat sessions to disk."""
    try:
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(sessions, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"Error saving sessions to {filepath}: {e}")


def create_session(sessions: Dict[str, Any], title: str = "New Legal Consultation") -> str:
    """Creates a new empty chat session and returns its ID."""
    session_id = f"session_{uuid.uuid4().hex[:8]}"
    sessions[session_id] = {
        "id": session_id,
        "title": title,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "messages": [
            {
                "role": "assistant",
                "content": "Namaste! I am your Indian Legal RAG Assistant. Ask me any question regarding Indian Central Bare Acts or Supreme Court Judgments.",
                "citations": []
            }
        ]
    }
    save_sessions(sessions)
    return session_id


def delete_session(sessions: Dict[str, Any], session_id: str) -> str:
    """Deletes a session. If no sessions remain, creates a fresh default session."""
    if session_id in sessions:
        del sessions[session_id]

    if not sessions:
        return create_session(sessions, "New Consultation")

    save_sessions(sessions)
    return list(sessions.keys())[0]


def auto_title_session(session: Dict[str, Any], user_first_query: str) -> None:
    """Sets a concise title for the session based on the first user query."""
    if session.get("title") in ["New Legal Consultation", "Welcome Consultation"]:
        clean_q = user_first_query.strip().replace("\n", " ")
        if len(clean_q) > 38:
            clean_q = clean_q[:35] + "..."
        session["title"] = clean_q
