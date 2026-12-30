"""Module M9.1: FastAPI entrypoint.

Run locally:
    uvicorn src.api.main:app --reload
Interactive OpenAPI docs:
    http://127.0.0.1:8000/docs
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routers import documents, query, reports

app = FastAPI(
    title="CSM-B12 Financial Research API",
    version="0.1.0",
    description="Multi-agent SEC filing ingestion, cited QA, and report API (Module M9.1).",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(documents.router)
app.include_router(query.router)
app.include_router(reports.router)


@app.get("/health", tags=["health"])
def health() -> dict[str, str]:
    """Liveness check endpoint."""
    return {"status": "ok"}
