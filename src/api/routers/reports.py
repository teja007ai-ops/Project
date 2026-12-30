"""Reports router: return structured research reports."""

from fastapi import APIRouter

from src.api.schemas import ReportResponse

router = APIRouter(prefix="/reports", tags=["reports"])


@router.get("/{doc_id}", response_model=ReportResponse)
def get_report(doc_id: str) -> ReportResponse:
    """Return a structured report placeholder (wired to Postgres in later weeks)."""
    return ReportResponse(
        doc_id=doc_id,
        title=f"Research Report — {doc_id}",
        body_markdown=(
            f"## Executive Summary ({doc_id})\n\n"
            "Report generation pipeline will populate metrics, red flags, and "
            "peer comparisons from PostgreSQL once Modules M4–M8 are connected."
        ),
        citations=[],
    )
