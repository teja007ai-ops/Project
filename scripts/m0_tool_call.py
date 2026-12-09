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
from langchain_core.messages import SystemMessage,HumanMessage,ToolMessage
import time,json


CHUNK_SIZE  = 1000
CHUNK_OVERLAP = 200
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
#Python knows where the main folder is
BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLE_PDF_PATH = BASE_DIR / "data" / "sample_filings" / "APPLE_2015_10K.pdf"
DB_PATH = BASE_DIR / "data" / "faiss_db"/SAMPLE_PDF_PATH.stem
pdf_exists = Path(SAMPLE_PDF_PATH).exists()
_ACTIVE_PDF_PATH  = SAMPLE_PDF_PATH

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

def chunk_and_store(pdf_path:Path,db_path:Path)->FAISS:
    embeddings = HuggingFaceEmbeddings(
            model_name = EMBEDDING_MODEL_NAME
        )
    if not (db_path/"index.faiss").exists():
        loader = PyMuPDFLoader(
            file_path = str(pdf_path)
        )
        pages = loader.load()
        sample_text = pages[len(pages) // 2].page_content
        num_valid_characters = sum(1 for char in sample_text if char.isalnum() or char.isspace())
        ratio= num_valid_characters/max(len(sample_text), 1)
        if ratio<0.70:
            raise ValueError("This file was corrupted")

        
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
    global _VECTOR_DB
    #return vector_db from cache if already exists
    cache_key = pdf_path.stem

    # Return from memory cache if already loaded
    if not cache_key in _VECTOR_DB:
        db_path = BASE_DIR/"data"/"faiss_db"/cache_key
        _VECTOR_DB[cache_key] = chunk_and_store(pdf_path,db_path)
        return _VECTOR_DB[cache_key]

    return _VECTOR_DB[cache_key]

class FilingSearchInput(BaseModel):
    query:str =  Field(description = "Financial query string used to retrieve relevant sections and tables from the 10-K filing.")

def fetch_chunks(query: str, k: int = 4) -> list[str]:
    """Core helper that returns the exact list of chunk strings."""
    vector_db = get_vector_db(_ACTIVE_PDF_PATH)
    docs = vector_db.similarity_search(query, k=k)
    results = []
    for ans in docs:
        page_no = ans.metadata.get("page",0)+1
        text = ans.page_content
        results.append(f"[Page: {page_no}]\n{text}")
    return results

@tool(args_schema = FilingSearchInput)
def search_vec_db(query:str) ->str :

    """Searches the 10-K filing for financial data, revenue, risks, and balance sheet items"""
      
    return "\n\n".join(fetch_chunks(query))

def answer_question_with_trace(question: str, pdf_path: Path = SAMPLE_PDF_PATH) -> dict:
    global _ACTIVE_PDF_PATH
    _ACTIVE_PDF_PATH = pdf_path
    base_llm = ChatGroq(
        model = "openai/gpt-oss-20b",
        temperature = 0.0
        )
    llm_with_tools = base_llm.bind_tools([search_vec_db],tool_choice = "required")

    start_time = time.perf_counter()
    messages = [
        SystemMessage(content = "You are an expert financial research assistant analyzing  10-K filing. You MUST call search_vec_db to retrieve figures and cite exact [Page: X] tags in your final answer."),
        HumanMessage(content = question)
        ]
    ai_res =llm_with_tools.invoke(messages)

    if not ai_res.tool_calls:
        raise RuntimeError

    else:
        messages.append(ai_res)

    tool_call = ai_res.tool_calls[0]
    retrieved_contexts = fetch_chunks(tool_call["args"]["query"])
    tool_output = "\n\n".join(retrieved_contexts)


    toolmessages = ToolMessage(content = tool_output,tool_call_id = tool_call["id"])

    messages.append(toolmessages)
    messages.append(HumanMessage(content="Synthesize the final answer to the user's question using ONLY the retrieved context above. Do not call any tools. Cite exact [Page: X] numbers."))

    # Fix 1: Build a fresh, tool-free message list for Pass 2 synthesis.
    # Why: Reusing `messages` keeps the Pass 1 SystemMessage ("You MUST call search_vec_db")
    # and the prior `tool_calls` AIMessage in history. When retrieved chunks lack an exact
    # answer, Groq's `openai/gpt-oss-20b` tries to emit a second tool call to search again,
    # triggering a 400 BadRequestError ("Tool choice is none, but model called a tool")
    # because `base_llm` has no tools bound. Isolating Pass 2 with a clean SystemMessage
    # and raw context guarantees text-only synthesis with zero tool-call attempts.
    second_passmsg_list  = [
        SystemMessage(content = "answer using only the provided context, cite [Page: X], and if the data is missing, state that it wasn't found in the retrieved excerpts."),
        HumanMessage(content = f"Context:\n{tool_output} \n\nQuestion: {question}")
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
