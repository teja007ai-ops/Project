"""Module M3: Section-Aware Chunking, BGE Embeddings & Index Comparison.

Covers:
  - M3.1: Section-aware chunks with company/year/section/page metadata
  - M3.2: BGE embeddings (BAAI/bge-small-en-v1.5, 384-dim)
  - M3.3: Optional pgvector filtered query (when DATABASE_URL is set)
  - M3.4: FAISS filtered retrieval + Recall@k comparison vs. M1 flat baseline

Run from project root (after m2_ingest_edgar and m2_parse_and_verify):
    python -m scripts.m3_index_and_compare
"""

import json
import logging
import os
import time
from pathlib import Path

import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from scripts.m0_tool_call import EMBEDDING_MODEL_NAME, get_embeddings

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
PARSED_PAGES_DIR = BASE_DIR / "data" / "parsed_pages"
PARSED_SECTIONS_DIR = BASE_DIR / "data" / "parsed_sections"
CHUNKS_PATH = BASE_DIR / "data" / "m3_section_chunks.jsonl"
INDEX_META_PATH = BASE_DIR / "data" / "m3_index_meta.json"
FAISS_SECTION_DIR = BASE_DIR / "data" / "faiss_db" / "m3_section_aware"
COMPARISON_CSV = BASE_DIR / "data" / "m3_index_comparison.csv"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# Same 5 pilot questions from M1 with their expected document + target page/keywords
PILOT_BENCHMARK = [
    {
        "financebench_id": "financebench_id_01290",
        "company": "BOEING",
        "year": 2022,
        "query": "Who are the primary customers of Boeing as of FY2022?",
        "expected_terms": ["us government", "u.s. government", "commercial airlines", "40%"],
    },
    {
        "financebench_id": "financebench_id_01091",
        "company": "BOEING",
        "year": 2022,
        "query": "Has Boeing reported any materially important ongoing legal battles from FY2022?",
        "expected_terms": ["lion air", "ethiopian airlines", "note 21", "legal proceedings"],
    },
    {
        "financebench_id": "financebench_id_00283",
        "company": "PFIZER",
        "year": 2023,
        "query": "How much does Pfizer expect to pay to spin off Upjohn in the future in USD million?",
        "expected_terms": ["upjohn", "700 million", "90%"],
    },
    {
        "financebench_id": "financebench_id_00724",
        "company": "PFIZER",
        "year": 2023,
        "query": "For Pfizer, which geographic region had the biggest drop in Q2 2023 year over year revenues?",
        "expected_terms": ["developed rest of the world", "paxlovid", "international"],
    },
    {
        "financebench_id": "financebench_id_00407",
        "company": "MGMRESORTS",
        "year": 2023,
        "query": "Which type of debt received the largest investment among the short term investments for MGM in H1 FY2023?",
        "expected_terms": ["corporate bonds", "416,420", "507,726"],
    },
]


def _parse_doc_meta(doc_name: str) -> tuple[str, int]:
    """Infer company ticker/name and fiscal year from filenames like BOEING_2022_10K."""
    parts = doc_name.split("_")
    company = parts[0].upper()
    year = 0
    for p in parts:
        digits = p[:4]
        if digits.isdigit() and 2000 <= int(digits) <= 2030:
            year = int(digits)
            break
    return company, year


def _lookup_section(page_no: int, sections: list[dict]) -> str:
    """Map a 1-indexed page number to its enclosing SEC Item section."""
    for sec in sections:
        if sec["start_page"] <= page_no <= sec["end_page"]:
            return f"{sec['item']} {sec['title']}".strip()
    return "General / Unassigned"


# ------------------------------------------------------------------------------
# STEP 1: M3.1 — Build Section-Aware Chunks with Rich Metadata
# ------------------------------------------------------------------------------
def build_section_chunks() -> list[Document]:
    """Chunk pages within section boundaries and attach company/year/section/page metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    documents: list[Document] = []
    chunk_counter = 0

    for page_file in sorted(PARSED_PAGES_DIR.glob("*.json")):
        data = json.loads(page_file.read_text(encoding="utf-8"))
        doc_name = data["doc_name"]
        company, year = _parse_doc_meta(doc_name)

        sec_file = PARSED_SECTIONS_DIR / f"{doc_name}_sections.json"
        sections = (
            json.loads(sec_file.read_text(encoding="utf-8")).get("sections", [])
            if sec_file.exists()
            else []
        )

        # Group text by page, skip pure TOC pages so they don't pollute retrieval
        for page_obj in data["pages"]:
            page_no = page_obj["page"]
            text = page_obj["text"].strip()
            if not text:
                continue
            if page_no <= 5 and (
                "index to" in text.lower()
                or text.lower().count("item ") >= 5
            ):
                continue

            section_label = _lookup_section(page_no, sections)
            for chunk_text in splitter.split_text(text):
                chunk_counter += 1
                header = f"[{company} {year} | {section_label} | Page: {page_no}]\n"
                documents.append(
                    Document(
                        page_content=header + chunk_text,
                        metadata={
                            "chunk_id": f"{doc_name}_c{chunk_counter}",
                            "doc_name": doc_name,
                            "company": company,
                            "year": year,
                            "section": section_label,
                            "page": page_no,
                        },
                    )
                )

    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        for doc in documents:
            f.write(json.dumps({"content": doc.page_content, "metadata": doc.metadata}) + "\n")

    logger.info("M3.1 created %d section-aware chunks -> %s", len(documents), CHUNKS_PATH)
    return documents


# ------------------------------------------------------------------------------
# STEP 2: M3.2 — Build & Persist BGE FAISS Index + Metadata Record
# ------------------------------------------------------------------------------
def build_or_load_faiss_index(documents: list[Document]) -> FAISS:
    """Embed chunks with BGE-small and save/load the FAISS index."""
    embeddings = get_embeddings()
    if (FAISS_SECTION_DIR / "index.faiss").exists():
        logger.info("Loading existing M3 FAISS index from %s", FAISS_SECTION_DIR)
        db = FAISS.load_local(str(FAISS_SECTION_DIR), embeddings, allow_dangerous_deserialization=True)
    else:
        FAISS_SECTION_DIR.mkdir(parents=True, exist_ok=True)
        db = FAISS.from_documents(documents, embeddings)
        db.save_local(str(FAISS_SECTION_DIR))
        logger.info("Built and saved M3 FAISS index (%d vectors).", len(documents))

    INDEX_META_PATH.write_text(
        json.dumps(
            {
                "embedding_model": EMBEDDING_MODEL_NAME,
                "embedding_dim": 384,
                "chunk_size": CHUNK_SIZE,
                "chunk_overlap": CHUNK_OVERLAP,
                "total_chunks": len(documents),
                "index_path": str(FAISS_SECTION_DIR.relative_to(BASE_DIR)),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return db


# ------------------------------------------------------------------------------
# STEP 3: M3.4 — Filtered Retrieval & Recall@k Benchmark
# ------------------------------------------------------------------------------
def retrieve_filtered(
    db: FAISS,
    query: str,
    company: str | None = None,
    year: int | None = None,
    k: int = 4,
) -> tuple[list[Document], float]:
    """Run cosine/L2 similarity search filtered by company & year metadata."""
    start = time.perf_counter()
    # Fetch wider candidate pool, then apply exact metadata filter
    candidates = db.similarity_search(query, k=max(k * 10, 40))
    filtered = [
        doc
        for doc in candidates
        if (company is None or doc.metadata.get("company") == company)
        and (year is None or doc.metadata.get("year") == year)
    ][:k]
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    return filtered, latency_ms


def evaluate_faiss_recall(db: FAISS, k: int = 4) -> list[dict]:
    """Evaluate Recall@k and latency across the 5 FinanceBench pilot queries."""
    rows: list[dict] = []
    for item in PILOT_BENCHMARK:
        docs, latency_ms = retrieve_filtered(
            db, item["query"], company=item["company"], year=item["year"], k=k
        )
        combined = " ".join(d.page_content.lower() for d in docs)
        hit = any(term in combined for term in item["expected_terms"])
        pages = [d.metadata.get("page") for d in docs]
        sections = [d.metadata.get("section") for d in docs]
        rows.append({
            "index_backend": "FAISS (M3 section-aware)",
            "financebench_id": item["financebench_id"],
            "company": item["company"],
            "year": item["year"],
            "k": k,
            "recall_hit": int(hit),
            "latency_ms": latency_ms,
            "retrieved_pages": str(pages),
            "top_section": sections[0] if sections else "",
        })
    return rows


# ------------------------------------------------------------------------------
# STEP 4: M3.3 — Optional pgvector Filtered Query (runs only if DATABASE_URL set)
# ------------------------------------------------------------------------------
def try_pgvector_comparison() -> list[dict]:
    """Compare pgvector cosine distance (<=>) if PostgreSQL + DATABASE_URL is available."""
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        logger.info("DATABASE_URL not set — skipping live pgvector benchmark (M3.3 ready).")
        return [
            {
                "index_backend": "pgvector (M3.3 pending DATABASE_URL)",
                "financebench_id": "N/A",
                "company": "N/A",
                "year": 0,
                "k": 4,
                "recall_hit": None,
                "latency_ms": None,
                "retrieved_pages": "[]",
                "top_section": "Run with PostgreSQL + src/api/schema.sql",
            }
        ]
    # Live pgvector hook when Docker/Postgres is enabled
    import psycopg2
    embeddings = get_embeddings()
    rows: list[dict] = []
    with psycopg2.connect(db_url) as conn, conn.cursor() as cur:
        for item in PILOT_BENCHMARK:
            q_vec = embeddings.embed_query(item["query"])
            start = time.perf_counter()
            cur.execute(
                """
                SELECT page_number, section, content
                FROM doc_chunks c
                JOIN filings f ON f.id = c.filing_id
                WHERE f.ticker = %s AND f.fiscal_year = %s
                ORDER BY c.embedding <=> %s::vector
                LIMIT 4
                """,
                (item["company"], item["year"], q_vec),
            )
            hits = cur.fetchall()
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            combined = " ".join(r[2].lower() for r in hits)
            hit = any(term in combined for term in item["expected_terms"])
            rows.append({
                "index_backend": "pgvector (cosine <=>)",
                "financebench_id": item["financebench_id"],
                "company": item["company"],
                "year": item["year"],
                "k": 4,
                "recall_hit": int(hit),
                "latency_ms": latency_ms,
                "retrieved_pages": str([r[0] for r in hits]),
                "top_section": hits[0][1] if hits else "",
            })
    return rows


if __name__ == "__main__":
    docs = build_section_chunks()
    if not docs:
        raise RuntimeError("No parsed pages found. Run `python -m scripts.m2_ingest_edgar` first.")
    faiss_db = build_or_load_faiss_index(docs)
    faiss_rows = evaluate_faiss_recall(faiss_db, k=4)
    pg_rows = try_pgvector_comparison()

    df = pd.DataFrame(faiss_rows + pg_rows)
    df.to_csv(COMPARISON_CSV, index=False)

    faiss_df = pd.DataFrame(faiss_rows)
    logger.info(
        "M3.4 FAISS Recall@4 = %.2f | Avg latency = %.2f ms | Saved to %s",
        faiss_df["recall_hit"].mean(),
        faiss_df["latency_ms"].mean(),
        COMPARISON_CSV,
    )
