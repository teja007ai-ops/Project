import os
from dotenv import load_dotenv
from pathlib import Path
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.vectorstores import FAISS

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

from langchain_core.tools import tool
from pydantic import BaseModel,Field

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
import time, json


CHUNK_SIZE  = 1000
CHUNK_OVERLAP = 200
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
# Python knows where the main folder is
BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLE_PDF_PATH = BASE_DIR / "data" / "sample_filings" / "APPLE_2015_10K.pdf"
pdf_exists = Path(SAMPLE_PDF_PATH).exists()

load_dotenv(BASE_DIR/".env",override = True)
api_key = os.getenv("GROQ_API_KEY")


def check_setup():
        if  api_key and pdf_exists:
            logger.info("Success Everythig is ready and loaded")
        else:
            if not api_key:
                raise EnvironmentError("Groq api key is missing")
            if not pdf_exists:
                raise FileNotFoundError(f"folder path or files in it doesnot exist, path:{SAMPLE_PDF_PATH}")

_EMBEDDINGS: HuggingFaceEmbeddings | None = None

def get_embeddings() -> HuggingFaceEmbeddings:
    """Returns a cached singleton HuggingFaceEmbeddings instance."""
    global _EMBEDDINGS
    if _EMBEDDINGS is None:
        _EMBEDDINGS = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    return _EMBEDDINGS

def _check_pdf_readability(pages: list) -> None:
    """Samples up to 5 evenly-spaced pages so a single scanned divider won't false-alarm."""
    if not pages:
        raise ValueError("PDF contains no readable pages")
    sample_indices = sorted({int(len(pages) * frac) for frac in (0.2, 0.35, 0.5, 0.65, 0.8)})
    ratios = []
    for idx in sample_indices:
        text = pages[min(idx, len(pages) - 1)].page_content
        if not text.strip():
            continue
        valid = sum(1 for ch in text if ch.isalnum() or ch.isspace())
        ratios.append(valid / len(text))
    if not ratios or (sum(ratios) / len(ratios)) < 0.70:
        raise ValueError("PDF text layer appears corrupted or scanned; OCR preprocessing required")

def chunk_and_store(pdf_path:Path,db_path:Path)->FAISS:
    embeddings = get_embeddings()
    if not (db_path/"index.faiss").exists():
        loader = PyMuPDFLoader(
            file_path = str(pdf_path)
        )
        pages = loader.load()
        _check_pdf_readability(pages)

        splitter = RecursiveCharacterTextSplitter(
            chunk_size = CHUNK_SIZE,
            chunk_overlap = CHUNK_OVERLAP
        )
        docs = splitter.split_documents(pages)

        logger.info(f"total_chunkscreated: {len(docs)}")

        db = FAISS.from_documents(docs,embeddings)
        db.save_local(str(db_path))
        
    else:
        db = FAISS.load_local(str(db_path),embeddings,allow_dangerous_deserialization = True)
    
    return db

_VECTOR_DB: dict[str,FAISS] = {}

def get_vector_db(pdf_path:Path) -> FAISS:
    """Returns the cached FAISS vector store, loading it only once on first call."""
    cache_key = pdf_path.stem
    if cache_key not in _VECTOR_DB:
        db_path = BASE_DIR / "data" / "faiss_db" / cache_key
        _VECTOR_DB[cache_key] = chunk_and_store(pdf_path, db_path)
    return _VECTOR_DB[cache_key]

class FilingSearchInput(BaseModel):
    query: str = Field(description="Financial query string used to retrieve relevant sections and tables from the 10-K filing.")

def fetch_chunks(query: str, pdf_path: Path, k: int = 4) -> list[str]:
    """Core helper that returns the exact list of chunk strings for a given PDF."""
    vector_db = get_vector_db(pdf_path)
    docs = vector_db.similarity_search(query, k=k)
    results = []
    for ans in docs:
        page_no = ans.metadata.get("page", 0) + 1
        text = ans.page_content
        results.append(f"[Page: {page_no}]\n{text}")
    return results

def build_search_tool(pdf_path: Path):
    """Creates a per-request tool bound to a specific PDF (no global mutable state)."""
    @tool(args_schema=FilingSearchInput)
    def search_vec_db(query: str) -> str:
        """Searches the 10-K filing for financial data, revenue, risks, and balance sheet items."""
        return "\n\n".join(fetch_chunks(query, pdf_path=pdf_path))
    return search_vec_db

def answer_question_with_trace(question: str, pdf_path: Path = SAMPLE_PDF_PATH) -> dict:
    # Warm up / load FAISS before starting latency timer so cold-start indexing
    # does not skew per-query retrieval + inference latency.
    get_vector_db(pdf_path)

    search_tool = build_search_tool(pdf_path)
    base_llm = ChatGroq(
        model = "openai/gpt-oss-20b",
        temperature = 0.0
    )
    llm_with_tools = base_llm.bind_tools([search_tool], tool_choice="required")

    start_time = time.perf_counter()
    messages = [
        SystemMessage(content="You are an expert financial research assistant analyzing a 10-K/10-Q filing. You MUST call search_vec_db to retrieve figures and cite exact [Page: X] tags in your final answer."),
        HumanMessage(content=question)
    ]
    ai_res = llm_with_tools.invoke(messages)

    if not ai_res.tool_calls:
        raise RuntimeError("Model failed to emit a required tool call")

    tool_call = ai_res.tool_calls[0]
    retrieved_contexts = fetch_chunks(tool_call["args"]["query"], pdf_path=pdf_path)
    tool_output = "\n\n".join(retrieved_contexts)

    # Fix 1: Build a fresh, tool-free message list for Pass 2 synthesis.
    # Why: Reusing `messages` keeps the Pass 1 SystemMessage ("You MUST call search_vec_db")
    # and the prior `tool_calls` AIMessage in history. When retrieved chunks lack an exact
    # answer, Groq's `openai/gpt-oss-20b` tries to emit a second tool call to search again,
    # triggering a 400 BadRequestError ("Tool choice is none, but model called a tool")
    # because `base_llm` has no tools bound. Isolating Pass 2 with a clean SystemMessage
    # and raw context guarantees text-only synthesis with zero tool-call attempts.
    second_passmsg_list = [
        SystemMessage(content="Answer using only the provided context, cite exact ASCII brackets [Page: X], and if the data is missing, state that it wasn't found in the retrieved excerpts."),
        HumanMessage(content=f"Context:\n{tool_output}\n\nQuestion: {question}")
    ]
    final_msg = base_llm.invoke(second_passmsg_list)

    if not final_msg.content:
        logger.warning("The llm returned an empty response")

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    return {
        "question":question,
        "tool_name":"search_vec_db",
        "tool_args":tool_call["args"],
        "retrieved_context":tool_output,
        "retrieved_contexts":retrieved_contexts,
        "final_answer":final_msg.content,
        "latency_ms":latency_ms
        }



if __name__ =="__main__":
    check_setup()    
    QUESTIONS = [
        "What were Apple's total net sales, gross margin, and net income for fiscal year 2015 according to the Consolidated Statements of Operations?",
        "What were Apple's total current assets, total assets, total current liabilities, and total liabilities as of September 26, 2015?",
        "How much cash was generated by Apple's operating activities and how much was used in investing and financing activities in fiscal year 2015?",
        "What was Apple's gross margin percentage in fiscal year 2015 compared to 2014, and what drove the year-over-year change?",
        "What were the total net sales and unit sales for iPhone in fiscal year 2015, and what percentage of total net sales did iPhone represent?"

    ]

    traces = []


    for q in QUESTIONS:
        trace = answer_question_with_trace(q)
        logger.info(q)
        traces.append(trace)

    save_traces = BASE_DIR / "data" / "m0_traces.json"

    with open(save_traces,"w",encoding  = "utf-8") as f:
        json.dump(traces,f,indent = 2)
