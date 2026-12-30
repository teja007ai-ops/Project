"""Module M2.1 (SEC EDGAR Downloader + Manifest) & M2.3 (Page-Indexed Text Store).

Run from project root:
    python -m scripts.m2_ingest_edgar
"""

import json
import logging
import os
from pathlib import Path

import fitz  # PyMuPDF
import pandas as pd
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ------------------------------------------------------------------------------
# STEP 1: Constants & Directory Setup
# ------------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
EDGAR_DIR = BASE_DIR / "data" / "edgar_filings"
PARSED_PAGES_DIR = BASE_DIR / "data" / "parsed_pages"
MANIFEST_PATH = BASE_DIR / "data" / "filing_manifest.csv"

TICKERS = ["AAPL", "MSFT", "NVDA", "GOOGL", "META"]
COMPANY_NAMES = {
    "AAPL": "Apple Inc.",
    "MSFT": "Microsoft Corp.",
    "NVDA": "NVIDIA Corp.",
    "GOOGL": "Alphabet Inc.",
    "META": "Meta Platforms Inc.",
}
load_dotenv(BASE_DIR / ".env")
COMPANY_NAME = os.getenv("SEC_COMPANY_NAME", "CSM-B12-Research")
CONTACT_EMAIL = os.getenv("SEC_CONTACT_EMAIL", "")

# Real PDF filings already on disk for M2.3 page-indexed parsing
PDF_SOURCES = [
    BASE_DIR / "data" / "sample_filings" / "APPLE_2015_10K.pdf",
    BASE_DIR / "data" / "financebench" / "financebench" / "pdfs" / "BOEING_2022_10K.pdf",
    BASE_DIR / "data" / "financebench" / "financebench" / "pdfs" / "Pfizer_2023Q2_10Q.pdf",
    BASE_DIR / "data" / "financebench" / "financebench" / "pdfs" / "MGMRESORTS_2023Q2_10Q.pdf",
]


def setup_dirs() -> None:
    """Create output directories if they do not exist."""
    EDGAR_DIR.mkdir(parents=True, exist_ok=True)
    PARSED_PAGES_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------------------
# STEP 2: M2.1 — Download Latest 10-K Filings from SEC EDGAR
# ------------------------------------------------------------------------------
def download_edgar_filings() -> None:
    """Download the latest 10-K for each ticker (skips tickers already on disk)."""
    try:
        from sec_edgar_downloader import Downloader
    except ImportError:
        logger.warning(
            "sec-edgar-downloader is not installed. Run: pip install sec-edgar-downloader"
        )
        return

    if not CONTACT_EMAIL:
        logger.warning("SEC_CONTACT_EMAIL is not set in .env; skipping EDGAR download.")
        return

    dl = Downloader(COMPANY_NAME, CONTACT_EMAIL, str(EDGAR_DIR))
    for ticker in TICKERS:
        form_dir = EDGAR_DIR / "sec-edgar-filings" / ticker / "10-K"
        if form_dir.exists() and any(form_dir.iterdir()):
            logger.info("Skipping %s — 10-K already downloaded.", ticker)
            continue
        logger.info("Downloading latest 10-K for %s...", ticker)
        dl.get("10-K", ticker, limit=1, download_details=True)


# ------------------------------------------------------------------------------
# STEP 3: M2.1 — Build filing_manifest.csv
# ------------------------------------------------------------------------------
def build_manifest() -> pd.DataFrame:
    """Walk downloaded EDGAR folders and write data/filing_manifest.csv."""
    rows: list[dict] = []
    root = EDGAR_DIR / "sec-edgar-filings"

    if root.exists():
        for ticker in TICKERS:
            form_dir = root / ticker / "10-K"
            if not form_dir.exists():
                continue
            for acc_dir in sorted(form_dir.iterdir()):
                if not acc_dir.is_dir():
                    continue
                accession_number = acc_dir.name
                parts = accession_number.split("-")
                filing_year = f"20{parts[1]}" if len(parts) >= 2 else "unknown"

                primary_html = acc_dir / "primary-document.html"
                full_txt = acc_dir / "full-submission.txt"
                target_file = primary_html if primary_html.exists() else full_txt
                size_bytes = target_file.stat().st_size if target_file.exists() else 0

                rows.append({
                    "company": COMPANY_NAMES.get(ticker, ticker),
                    "ticker": ticker,
                    "form_type": "10-K",
                    "filing_year": filing_year,
                    "accession_number": accession_number,
                    "file_path": str(target_file.relative_to(BASE_DIR)),
                    "file_size_bytes": size_bytes,
                })
    else:
        logger.warning("No EDGAR folder found at %s yet.", root)

    df = pd.DataFrame(
        rows,
        columns=[
            "company",
            "ticker",
            "form_type",
            "filing_year",
            "accession_number",
            "file_path",
            "file_size_bytes",
        ],
    )
    df.to_csv(MANIFEST_PATH, index=False)
    logger.info("Saved manifest with %d rows to %s", len(df), MANIFEST_PATH)
    return df


# ------------------------------------------------------------------------------
# STEP 4: M2.3 — Build Page-Indexed Text Store (PyMuPDF / fitz)
# ------------------------------------------------------------------------------
def check_readability(pages: list[dict]) -> float:
    """Compute average (isalnum + isspace) ratio over up to 5 sampled pages."""
    sample_indices = sorted({int(len(pages) * f) for f in (0.2, 0.35, 0.5, 0.65, 0.8)})
    ratios = []
    for idx in sample_indices:
        text = pages[min(idx, len(pages) - 1)]["text"]
        if not text.strip():
            continue
        valid = sum(1 for ch in text if ch.isalnum() or ch.isspace())
        ratios.append(valid / len(text))
    return round(sum(ratios) / len(ratios), 4) if ratios else 0.0


def parse_pdf_to_pages(pdf_path: Path) -> Path:
    """Extract 1-indexed page text from a PDF and save as JSON."""
    out_path = PARSED_PAGES_DIR / f"{pdf_path.stem}.json"
    if not pdf_path.exists():
        logger.warning("PDF missing, skipping: %s", pdf_path)
        return out_path

    with fitz.open(str(pdf_path)) as doc:
        pages = [
            {"page": page_num, "text": page.get_text("text")}
            for page_num, page in enumerate(doc, start=1)
        ]

    readability = check_readability(pages)
    if readability < 0.70:
        raise ValueError(f"{pdf_path.name} failed readability check ({readability:.2%})")

    payload = {
        "doc_name": pdf_path.stem,
        "source_pdf": str(pdf_path.relative_to(BASE_DIR)),
        "num_pages": len(pages),
        "readability_ratio": readability,
        "pages": pages,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    logger.info("Parsed %s -> %d pages (readability %.2f%%)", pdf_path.name, len(pages), readability * 100)
    return out_path


if __name__ == "__main__":
    setup_dirs()
    download_edgar_filings()
    build_manifest()
    for pdf in PDF_SOURCES:
        parse_pdf_to_pages(pdf)
