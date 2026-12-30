"""Documents router: list indexed filings and upload PDFs."""

from pathlib import Path

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile

from src.api.schemas import DocumentResponse

BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
MANIFEST_PATH = BASE_DIR / "data" / "filing_manifest.csv"
UPLOADS_DIR = BASE_DIR / "data" / "uploads"

router = APIRouter(prefix="/documents", tags=["documents"])


@router.get("", response_model=list[DocumentResponse])
def list_documents() -> list[DocumentResponse]:
    """Return filings from data/filing_manifest.csv plus any PDFs in data/uploads/."""
    docs: list[DocumentResponse] = []
    if MANIFEST_PATH.exists() and MANIFEST_PATH.stat().st_size > 0:
        df = pd.read_csv(MANIFEST_PATH)
        for i, row in df.iterrows():
            docs.append(
                DocumentResponse(
                    doc_id=f"{row.get('ticker', 'DOC')}_{i}",
                    company=str(row.get("company", "")),
                    ticker=str(row.get("ticker", "")),
                    form_type=str(row.get("form_type", "10-K")),
                    filing_year=str(row.get("filing_year", "")),
                    accession_number=str(row.get("accession_number", "")),
                    file_path=str(row.get("file_path", "")),
                )
            )
    if UPLOADS_DIR.exists():
        for pdf in sorted(UPLOADS_DIR.glob("*.pdf")):
            docs.append(
                DocumentResponse(
                    doc_id=pdf.stem,
                    company=pdf.stem,
                    ticker=pdf.stem.upper()[:6],
                    form_type="PDF",
                    filing_year="upload",
                    accession_number="local-upload",
                    file_path=str(pdf.relative_to(BASE_DIR)),
                    status="uploaded",
                )
            )
    return docs


@router.post("", response_model=DocumentResponse, status_code=201)
async def upload_document(file: UploadFile = File(...)) -> DocumentResponse:
    """Save an uploaded PDF filing into data/uploads/."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename).name
    dest = UPLOADS_DIR / safe_name
    dest.write_bytes(await file.read())
    return DocumentResponse(
        doc_id=dest.stem,
        company=dest.stem,
        ticker=dest.stem.upper()[:6],
        form_type="PDF",
        filing_year="unknown",
        accession_number="local-upload",
        file_path=str(dest.relative_to(BASE_DIR)),
        status="uploaded",
    )
