"""
Pydantic Request/Response Schemas for the Indian Legal RAG FastAPI Backend.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ChatFilters(BaseModel):
    source_filter: str = Field(default="all", description="'all', 'statute', 'judgment', or 'general'")
    act_filter: Optional[str] = None
    court_filter: Optional[str] = None
    year_filter: Optional[str] = None
    section_filter: Optional[str] = None
    doc_ids: Optional[List[str]] = None


class ChatStreamRequest(BaseModel):
    session_id: str
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=10, ge=3, le=25)
    top_n: int = Field(default=3, ge=1, le=8)
    filters: ChatFilters = Field(default_factory=ChatFilters)


class CreateSessionRequest(BaseModel):
    title: str = Field(default="New Legal Consultation", max_length=120)
