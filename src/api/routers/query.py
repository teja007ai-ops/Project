"""Query router: run grounded ReAct RAG pipeline and return cited answers."""

import re
from pathlib import Path

from fastapi import APIRouter, HTTPException

from src.api.schemas import Citation, QueryRequest, QueryResponse

BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
SAMPLE_PDF = BASE_DIR / "data" / "sample_filings" / "APPLE_2015_10K.pdf"
PAGE_TAG_RE = re.compile(r"[\[\u3010]Page:\s*(\d+)[\]\u3011]")

router = APIRouter(prefix="/query", tags=["query"])


@router.post("", response_model=QueryResponse)
def query_filing(req: QueryRequest) -> QueryResponse:
    """Run the grounded two-pass ReAct pipeline (M0) and return cited answer."""
    from scripts.m0_tool_call import answer_question_with_trace

    target_pdf = (BASE_DIR / req.pdf_path).resolve() if req.pdf_path else SAMPLE_PDF
    if not target_pdf.is_relative_to(BASE_DIR.resolve()):
        raise HTTPException(status_code=400, detail="pdf_path must stay inside the project directory.")
    if not target_pdf.exists():
        raise HTTPException(status_code=404, detail=f"Filing not found: {target_pdf}")

    trace = answer_question_with_trace(req.question, pdf_path=target_pdf)
    pages = sorted({int(p) for p in PAGE_TAG_RE.findall(trace["final_answer"])})
    if not pages:
        pages = sorted({int(p) for p in PAGE_TAG_RE.findall(trace.get("retrieved_context", ""))})
    citations = [Citation(doc_name=target_pdf.stem, page=p, snippet="") for p in pages]
    return QueryResponse(
        question=req.question,
        answer=trace["final_answer"],
        citations=citations,
        latency_ms=trace["latency_ms"],
    )
