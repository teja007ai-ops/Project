"""Module M2.2 (Table Extraction), M2.4 (Section Tree) & M2.5 (XBRL Cross-Check).

Run from project root (after m2_ingest_edgar):
    python -m scripts.m2_parse_and_verify
"""

import json
import logging
import re
from pathlib import Path

import pandas as pd
import pdfplumber

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
PARSED_PAGES_DIR = BASE_DIR / "data" / "parsed_pages"
PARSED_SECTIONS_DIR = BASE_DIR / "data" / "parsed_sections"
MANIFEST_PATH = BASE_DIR / "data" / "filing_manifest.csv"

TABLE_ACCURACY_CSV = BASE_DIR / "data" / "m2_table_accuracy.csv"
XBRL_CROSSCHECK_CSV = BASE_DIR / "data" / "m2_xbrl_crosscheck.csv"

# Balance-sheet ground-truth spots for quick M2.2 table-extraction verification (USD millions)
TABLE_CHECKS = [
    {
        "doc_name": "APPLE_2015_10K",
        "pdf_path": BASE_DIR / "data" / "sample_filings" / "APPLE_2015_10K.pdf",
        "search_term": "Consolidated Balance Sheets",
        "expected": {
            "Total current assets": "89,378",
            "Total assets": "290,479",
            "Total current liabilities": "80,610",
            "Total liabilities": "171,124",
            "Total shareholders’ equity": "119,355",
        },
    },
    {
        "doc_name": "BOEING_2022_10K",
        "pdf_path": BASE_DIR / "data" / "financebench" / "financebench" / "pdfs" / "BOEING_2022_10K.pdf",
        "search_term": "Consolidated Statements of Financial Position",
        "expected": {
            "Total current assets": "109,523",
            "Total assets": "137,100",
            "Inventories": "78,151",
        },
    },
    {
        "doc_name": "MGMRESORTS_2023Q2_10Q",
        "pdf_path": BASE_DIR / "data" / "financebench" / "financebench" / "pdfs" / "MGMRESORTS_2023Q2_10Q.pdf",
        "search_term": "Corporate bonds",
        "expected": {
            "Corporate bonds": "416,420",
            "Short-term investments": "507,726",
            "Total debt investments": "509,921",
        },
    },
]

# Regex for standard SEC 10-K / 10-Q Item headings
ITEM_HEADING_RE = re.compile(
    r"^\s*(Item\s+\d+[A-C]?\.)\s+([A-Za-z][^\n]{2,80})",
    re.IGNORECASE | re.MULTILINE,
)


# ------------------------------------------------------------------------------
# STEP 1: M2.2 — Balance-Sheet / Debt Table Extraction (pdfplumber)
# ------------------------------------------------------------------------------
def find_target_page(doc_name: str, search_term: str, expected_values: list[str]) -> int | None:
    """Locate the first non-TOC page containing search_term and at least one expected value."""
    json_path = PARSED_PAGES_DIR / f"{doc_name}.json"
    if not json_path.exists():
        return None
    data = json.loads(json_path.read_text(encoding="utf-8"))
    term_lower = search_term.lower()
    fallback_page: int | None = None
    for page_obj in data["pages"]:
        text = page_obj["text"]
        if page_obj["page"] <= 3 and "table of contents" in text.lower():
            continue
        if term_lower in text.lower():
            if fallback_page is None:
                fallback_page = page_obj["page"]
            if any(v in text for v in expected_values):
                return page_obj["page"]
    return fallback_page


def run_table_extraction_check() -> pd.DataFrame:
    """Extract tables via pdfplumber and compare against expected printed values."""
    rows: list[dict] = []
    for cfg in TABLE_CHECKS:
        doc_name = cfg["doc_name"]
        pdf_path = cfg["pdf_path"]
        page_no = find_target_page(doc_name, cfg["search_term"], list(cfg["expected"].values()))
        if not pdf_path.exists() or page_no is None:
            logger.warning("Skipping M2.2 check for %s (PDF or page missing).", doc_name)
            continue

        with pdfplumber.open(str(pdf_path)) as pdf:
            page = pdf.pages[page_no - 1]
            tables = page.extract_tables() or []
            flat_table_text = "\n".join(
                " | ".join((cell or "").strip() for cell in r)
                for t in tables
                for r in t
            )
            page_text = page.extract_text() or ""

        for label, expected_val in cfg["expected"].items():
            in_table = expected_val in flat_table_text
            in_text = expected_val in page_text
            rows.append({
                "doc_name": doc_name,
                "page": page_no,
                "line_item": label,
                "printed_value": expected_val,
                "found_in_pdfplumber_table": in_table,
                "found_in_page_text": in_text,
            })

    df = pd.DataFrame(rows)
    df.to_csv(TABLE_ACCURACY_CSV, index=False)
    if not df.empty:
        table_acc = df["found_in_pdfplumber_table"].mean() * 100
        text_acc = df["found_in_page_text"].mean() * 100
        logger.info(
            "M2.2 saved to %s | table_hit=%.1f%% | text_hit=%.1f%%",
            TABLE_ACCURACY_CSV, table_acc, text_acc,
        )
    return df


# ------------------------------------------------------------------------------
# STEP 2: M2.4 — Section Tree Extraction (skips Table of Contents pages)
# ------------------------------------------------------------------------------
def _is_toc_page(page_no: int, text: str) -> bool:
    """Detect Table of Contents pages without skipping running 'Table of Contents' headers."""
    if page_no > 5:
        return False
    low = text.lower()
    if "index to" in low:
        return True
    # Classic TOC signature: 3+ Item headings packed onto one early page
    return len(ITEM_HEADING_RE.findall(text)) >= 3


def _is_inline_cross_ref(title: str) -> bool:
    """Filter out prose cross-references like 'Item 1A. Risk Factors—Global Operations section'."""
    low = title.lower()
    return ("—" in title) or ("–" in title) or (" section" in low) or (" of this " in low)


def build_section_trees() -> None:
    """Detect SEC Item headings from M2.3 page JSONs and write section trees."""
    PARSED_SECTIONS_DIR.mkdir(parents=True, exist_ok=True)
    for json_path in sorted(PARSED_PAGES_DIR.glob("*.json")):
        data = json.loads(json_path.read_text(encoding="utf-8"))
        sections: list[dict] = []
        seen_keys: set[str] = set()

        for page_obj in data["pages"]:
            page_no = page_obj["page"]
            text = page_obj["text"]

            # Skip cover & TOC pages (prevents Boeing Page-2 and MGM Page-2 traps)
            if _is_toc_page(page_no, text):
                continue

            for match in ITEM_HEADING_RE.finditer(text):
                item_code = " ".join(match.group(1).split())
                item_title = " ".join(match.group(2).split())
                if _is_inline_cross_ref(item_title):
                    continue
                key = item_code.upper()
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                sections.append({
                    "item": item_code,
                    "title": item_title,
                    "start_page": page_no,
                })

        # Fill end_page based on next section start
        num_pages = data["num_pages"]
        for i, sec in enumerate(sections):
            if i + 1 < len(sections):
                sec["end_page"] = max(sec["start_page"], sections[i + 1]["start_page"] - 1)
            else:
                sec["end_page"] = num_pages

        out_path = PARSED_SECTIONS_DIR / f"{data['doc_name']}_sections.json"
        out_path.write_text(
            json.dumps({"doc_name": data["doc_name"], "sections": sections}, indent=2),
            encoding="utf-8",
        )
        logger.info("M2.4 section tree: %s -> %d sections", data["doc_name"], len(sections))


# ------------------------------------------------------------------------------
# STEP 3: M2.5 — XBRL Cross-Check (Arelle if installed, inline-XBRL fallback)
# ------------------------------------------------------------------------------
XBRL_CONCEPTS = [
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "Assets",
    "Liabilities",
    "NetIncomeLoss",
    "CashAndCashEquivalentsAtCarryingValue",
]

IXBRL_TAG_RE = re.compile(
    r"<ix:nonFraction[^>]*name=\"us-gaap:([A-Za-z0-9_]+)\"[^>]*>([^<]+)</ix:nonFraction>",
    re.IGNORECASE,
)


def extract_xbrl_facts(file_path: Path) -> list[dict]:
    """Extract sample US-GAAP facts via Arelle when available, else inline XBRL regex."""
    try:
        from arelle.api.Session import Session
        from arelle.RuntimeOptions import RuntimeOptions

        options = RuntimeOptions(entrypointFile=str(file_path), logLevel="ERROR")
        facts_out: list[dict] = []
        with Session() as session:
            session.run(options)
            for model in session.get_models():
                for concept in XBRL_CONCEPTS:
                    matched = model.factsByLocalName.get(concept) or []
                    if matched:
                        facts_out.append({
                            "source": "arelle",
                            "concept": f"us-gaap:{concept}",
                            "xbrl_value": str(matched[-1].value),
                        })
        if facts_out:
            return facts_out
    except ImportError:
        logger.info("arelle-release not installed; using inline-XBRL HTML fallback.")
    except Exception as exc:
        logger.warning("Arelle extraction failed (%s); falling back to inline-XBRL regex.", exc)

    # Lightweight fallback: parse <ix:nonFraction> tags from EDGAR primary-document.html
    html = file_path.read_text(encoding="utf-8", errors="ignore")
    found: dict[str, str] = {}
    for concept, raw_val in IXBRL_TAG_RE.findall(html):
        if concept in XBRL_CONCEPTS and concept not in found:
            found[concept] = raw_val.strip()
        if len(found) >= 5:
            break
    return [
        {"source": "inline_xbrl_fallback", "concept": f"us-gaap:{k}", "xbrl_value": v}
        for k, v in found.items()
    ]


def run_xbrl_crosscheck() -> pd.DataFrame:
    """Load the first filing in filing_manifest.csv and extract 5 US-GAAP XBRL facts."""
    rows: list[dict] = []
    if MANIFEST_PATH.exists() and MANIFEST_PATH.stat().st_size > 0:
        manifest = pd.read_csv(MANIFEST_PATH)
        if not manifest.empty:
            first = manifest.iloc[0]
            file_path = BASE_DIR / str(first["file_path"])
            if file_path.exists():
                for fact in extract_xbrl_facts(file_path)[:5]:
                    rows.append({
                        "ticker": first["ticker"],
                        "accession_number": first["accession_number"],
                        "concept": fact["concept"],
                        "xbrl_value": fact["xbrl_value"],
                        "extractor": fact["source"],
                    })
    else:
        logger.warning("Manifest %s not found; run m2_ingest_edgar.py first.", MANIFEST_PATH)

    df = pd.DataFrame(rows)
    df.to_csv(XBRL_CROSSCHECK_CSV, index=False)
    logger.info("M2.5 saved %d XBRL facts to %s", len(df), XBRL_CROSSCHECK_CSV)
    return df


if __name__ == "__main__":
    run_table_extraction_check()
    build_section_trees()
    run_xbrl_crosscheck()
