from pydantic import BaseModel, Field
from typing import Optional

class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    document_id: Optional[str] = None
    top_k: int = Field(default=5, ge=1, le=15)
    generate_answer: bool = True

class Source(BaseModel):
    document_id: str
    filename: str
    page_number: int
    chunk_id: int
    score: float
    text: str

class QueryResponse(BaseModel):
    answer: Optional[str]
    question: str
    sources: list[Source]
