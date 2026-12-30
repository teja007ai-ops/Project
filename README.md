# Multi-Agent Financial Research System (CSM-B12)

A modular SEC filing analysis and evaluation system built around a two-pass ReAct retrieval loop, grounded citations, quantitative RAG benchmarking on [FinanceBench](https://github.com/patronus-ai/financebench), section-aware BGE indexing, and a typed FastAPI backend.

## Project Structure

```text
.
├── .env                          # GROQ_API_KEY (never commit)
├── .gitignore
├── README.md
├── requirements.txt
├── data/
│   ├── filing_manifest.csv       # M2.1: 5 Tech 10-K SEC EDGAR filings
│   ├── m0_traces.json            # M0: 5-question traced tool-call output
│   ├── results.jsonl             # M1: raw Baseline B vs. M0 RAG outputs
│   ├── m1_baseline_results.csv   # M1: scored evaluation table (gpt-oss-120b judge)
│   ├── m2_table_accuracy.csv     # M2.2: pdfplumber balance-sheet extraction check
│   ├── m2_xbrl_crosscheck.csv    # M2.5: AAPL US-GAAP XBRL facts
│   ├── parsed_sections/          # M2.4: SEC Item section trees (JSON)
│   ├── m3_index_meta.json        # M3.2: embedding model & chunking config
│   └── m3_index_comparison.csv   # M3.4: FAISS Recall@4 & latency benchmark
├── docs/
│   ├── m0_react_diagram.md       # M0.1: ReAct loop diagram & notes
│   ├── m0_question_types.md      # M0.3: FinanceBench question category mapping
│   └── m1_eval_protocol.tex      # M1: Overleaf evaluation protocol & baselines
├── scripts/
│   ├── m0_tool_call.py           # M0.2: Two-pass single tool-call RAG script
│   ├── m1_financebench_run.py    # M1: FinanceBench + RAGAS evaluation runner
│   ├── m2_ingest_edgar.py        # M2.1/M2.3: SEC EDGAR downloader + PyMuPDF page store
│   ├── m2_parse_and_verify.py    # M2.2/M2.4/M2.5: tables, section trees, XBRL check
│   └── m3_index_and_compare.py   # M3.1–M3.4: section-aware BGE index & Recall@4
├── src/api/
│   ├── main.py                   # M9.1: FastAPI entrypoint (/health + routers)
│   ├── schema.sql                # M9.3: PostgreSQL + pgvector schema with citations
│   ├── schemas/api_models.py     # Shared Pydantic request/response contracts
│   └── routers/                  # /documents, /query, /reports
└── tests/
    └── test_api.py               # M9.1: pytest API tests
```

## Setup

1. Create and activate a Python 3.11 virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Add your Groq API key in `.env`:
   ```env
   GROQ_API_KEY=your_key_here
   ```
3. Run pipelines from the project root using `-m`:
   ```powershell
   python -m scripts.m0_tool_call
   python -m scripts.m1_financebench_run
   python -m scripts.m2_ingest_edgar
   python -m scripts.m2_parse_and_verify
   python -m scripts.m3_index_and_compare
   ```
4. Run API server & tests:
   ```powershell
   python -m pytest tests/test_api.py
   uvicorn src.api.main:app --reload
   ```
   Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`

## Module Progress (Through Week 3)

| Module | Status | Verified Key Numbers |
| :--- | :--- | :--- |
| **M0 · Foundations** | Done | Two-pass ReAct loop, 5-page readability guard, singleton BGE/FAISS caches |
| **M1 · Eval Protocol** | Done | Judge: `openai/gpt-oss-120b`; Faithfulness `0.80`, Context Precision `0.20`, RAG Accuracy `0.20` (Baseline B true accuracy `0.20` when empty MGM response counts as `0.0`) |
| **M2 · SEC Ingestion** | Done | 5 Tech 10-Ks in manifest (`AAPL`, `MSFT`, `NVDA`, `GOOGL`, `META`); `pdfplumber` table hit `100.0%`; 4 section trees; 5 `AAPL` XBRL facts |
| **M3 · Chunking & Indexing** | Core Done (M3.3 pending Postgres) | Section-aware BGE-small chunks; FAISS `Recall@4 = 1.00`, avg latency `~24 ms` |
| **M9 · Full-Stack Platform** | Backend & Schema Done (M9.2/9.4 pending) | FastAPI `/health`, `/documents`, `/query`, `/reports` (`4/4 pytest` passing); `src/api/schema.sql` with `pgvector` + citation FKs |
