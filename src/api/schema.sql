-- Module M9.3: PostgreSQL Schema with Citations (plus pgvector support for M3.3)
-- Apply with: psql "$DATABASE_URL" -f src/api/schema.sql

CREATE EXTENSION IF NOT EXISTS vector;

-- 1. Filings manifest (links to M2.1 SEC EDGAR downloads)
CREATE TABLE IF NOT EXISTS filings (
    id                SERIAL PRIMARY KEY,
    company           TEXT NOT NULL,
    ticker            TEXT NOT NULL,
    form_type         TEXT NOT NULL,
    fiscal_year       INT NOT NULL,
    accession_number  TEXT UNIQUE,
    file_path         TEXT NOT NULL,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. Section-aware chunks with embeddings (M3.1 / M3.3)
CREATE TABLE IF NOT EXISTS doc_chunks (
    id           BIGSERIAL PRIMARY KEY,
    filing_id    INT NOT NULL REFERENCES filings(id) ON DELETE CASCADE,
    section      TEXT,
    page_number  INT NOT NULL,
    content      TEXT NOT NULL,
    embedding    vector(384)
);

-- 3. Extracted financial metrics with source-page citation (Extraction Agent)
CREATE TABLE IF NOT EXISTS metrics (
    id              BIGSERIAL PRIMARY KEY,
    filing_id       INT NOT NULL REFERENCES filings(id) ON DELETE CASCADE,
    metric_name     TEXT NOT NULL,
    value_numeric   NUMERIC,
    unit            TEXT,
    period_label    TEXT,
    source_page     INT NOT NULL,
    source_snippet  TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 4. Red flags with severity and source-page citation (Red Flag Agent)
CREATE TABLE IF NOT EXISTS red_flags (
    id              BIGSERIAL PRIMARY KEY,
    filing_id       INT NOT NULL REFERENCES filings(id) ON DELETE CASCADE,
    flag_type       TEXT NOT NULL,
    severity        TEXT NOT NULL CHECK (severity IN ('LOW', 'MEDIUM', 'HIGH')),
    description     TEXT NOT NULL,
    source_page     INT NOT NULL,
    source_snippet  TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 5. Generated research reports with JSON citation list (Report Agent)
CREATE TABLE IF NOT EXISTS reports (
    id              BIGSERIAL PRIMARY KEY,
    filing_id       INT NOT NULL REFERENCES filings(id) ON DELETE CASCADE,
    title           TEXT NOT NULL,
    body_markdown   TEXT NOT NULL,
    citations_json  JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Indexes for fast company/year filtering and citation lookups
CREATE INDEX IF NOT EXISTS idx_filings_ticker_year ON filings (ticker, fiscal_year);
CREATE INDEX IF NOT EXISTS idx_chunks_filing_page ON doc_chunks (filing_id, page_number);
CREATE INDEX IF NOT EXISTS idx_metrics_filing_page ON metrics (filing_id, source_page);
CREATE INDEX IF NOT EXISTS idx_flags_filing_page ON red_flags (filing_id, source_page);
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON doc_chunks USING hnsw (embedding vector_cosine_ops);
