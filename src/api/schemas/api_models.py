"""Pydantic request/response schemas for the CSM-B12 Financial Research API."""

from pydantic import BaseModel, Field


class DocumentResponse(BaseModel):
    doc_id: str
    company: str
    ticker: str
    form_type: str
    filing_year: str
    accession_number: str
    file_path: str
    status: str = "indexed"


class Citation(BaseModel):
    doc_name: str
    page: int
    snippet: str = ""


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Financial question to answer.")
    pdf_path: str | None = Field(default=None, description="Optional path relative to repo root.")
    top_k: int = Field(default=4, ge=1, le=10)


class QueryResponse(BaseModel):
    question: str
    answer: str
    citations: list[Citation]
    latency_ms: float


class ReportResponse(BaseModel):
    doc_id: str
    title: str
    body_markdown: str
    citations: list[Citation]
