# M0.3: FinanceBench Question Categories & Agent Mapping

Based on Islam et al. (*FinanceBench: A New Benchmark for Financial Question Answering*, arXiv:2311.11944) and my inspection of the 150 open-source questions in `data/financebench/financebench/data/financebench_open_source.jsonl`, below are the exact question categories our Extraction and Research agents must handle.

## 1. Dataset Breakdown (`financebench_open_source.jsonl`, N = 150)

| `question_type` | Count | Description | Target Agent |
| :--- | :---: | :--- | :--- |
| **`metrics-generated`** | 50 | Direct financial line-item lookups and standard ratio/metric queries derived from income statements, balance sheets, and cash flow tables (e.g., net sales, gross margin, total liabilities). | **Extraction Agent** |
| **`domain-relevant`** | 50 | SEC filing disclosures requiring domain understanding of 10-K/10-Q structure, risk factors, customer concentration, and legal proceedings (e.g., Boeing FY2022 primary customers and ongoing litigation). | **Research Agent** |
| **`novel-generated`** | 50 | Complex, filing-specific questions requiring multi-hop table/footnote reading, segment comparisons, or YoY percentage calculations (e.g., Pfizer Upjohn spin-off costs, Q2 2023 regional revenue drop, MGM short-term debt allocation). | **Extraction + Research Agents** |

## 2. Reasoning Categories (`question_reasoning` field)

| Reasoning Type | Count | Example Task | Observed M0/M1 Failure Mode |
| :--- | :---: | :--- | :--- |
| **None / Direct Metric (`metrics-generated`)** | 50 | Retrieve exact FY2015 net sales, operating cash flow, or iPhone unit sales. | Fixed 1000-char chunking can split table headers from row values, missing the target line item. |
| **Numerical reasoning** | 43 | Compute YoY percentage changes or compare debt allocations across categories. | Baseline B (no RAG) hallucinates plausible-looking numbers (e.g., `$1,500M` instead of `$77.78M` for Pfizer Upjohn). |
| **Information extraction** | 31 | Locate specific qualitative disclosures (legal proceedings, customer concentration %, segment notes). | `k=4` dense search retrieved Boeing segment revenue tables (`[Page: 62]`) instead of the 40% U.S. government customer disclosure. |
| **Combined Logical / Numerical / Extraction** | 26 | Multi-step reasoning combining footnote figures with narrative disclosures. | When exact figures are absent from top-4 chunks, the isolated Pass 2 prompt correctly abstains rather than guessing. |

## 3. Pilot Questions Tested So Far

- **M0 Single-Filing Smoke Test (`APPLE_2015_10K.pdf`):** 5 questions covering Consolidated Statements of Operations, Balance Sheet (liquidity/leverage inputs), Cash Flow Statement, YoY Gross Margin %, and iPhone segment sales.
- **M1 Multi-Filing Pilot (`data/m1_baseline_results.csv`):** 5 FinanceBench questions across `BOEING_2022_10K` (`financebench_id_01290`, `financebench_id_01091`), `PFIZER_2023Q2_10Q` (`financebench_id_00283`, `financebench_id_00724`), and `MGMRESORTS_2023Q2_10Q` (`financebench_id_00407`).
