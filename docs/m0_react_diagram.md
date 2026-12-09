# M0.1: ReAct Loop Architecture for the Financial Research Agent

This document maps the ReAct (*Thought -> Action -> Observation -> Synthesis*) pattern from Yao et al. (arXiv:2210.03629) onto my actual implementation in `scripts/m0_tool_call.py`.

## End-to-End Two-Pass Execution Flow

```mermaid
flowchart TD
    U["User Question (HumanMessage)"] --> P1["Pass 1: Thought & Action<br/>ChatGroq (openai/gpt-oss-20b, temp=0.0)<br/>bind_tools([search_vec_db], tool_choice='required')"]
    P1 -->|"Generates tool_call: {name, args: {query}, id}"| V{"tool_calls present?"}
    V -->|No| ERR["Raise RuntimeError<br/>(Prevents ungrounded memory answers)"]
    V -->|Yes| T["Action: Execute fetch_chunks(query, k=4)"]
    T --> DB["FAISS Index Lookup (data/faiss_db/&lt;pdf_stem&gt;)<br/>Embeddings: BAAI/bge-small-en-v1.5 (CPU)<br/>Loader: PyMuPDFLoader + 1000/200 RecursiveCharacterTextSplitter"]
    DB -->|"Top-4 chunks with 1-indexed [Page: X] tags"| OBS["Observation: Joined context string + list[str]"]
    OBS --> P2["Pass 2: Isolated Synthesis<br/>base_llm.invoke(second_passmsg_list)<br/>Fresh SystemMessage (no tools bound, cite [Page: X])"]
    P2 --> OUT["Final Cited Answer + Trace JSON<br/>(question, tool_args, retrieved_contexts, latency_ms)"]
```

## Implementation Notes from Testing

1. **Why `tool_choice="required"` on Pass 1:**
   During initial testing on `APPLE_2015_10K.pdf`, `openai/gpt-oss-20b` occasionally skipped tool calling and tried to answer from pretraining memory, triggering my `RuntimeError` guard. Setting `tool_choice="required"` forces the model to emit a `FilingSearchInput(query=...)` call on every question.
2. **Why Pass 2 uses a fresh `second_passmsg_list` instead of reusing `messages`:**
   When I initially reused the Pass 1 `messages` history (which still contained `"You MUST call search_vec_db"` and the prior `tool_calls` message) and called `base_llm.invoke(messages)`, Groq threw `400 BadRequestError: Tool choice is none, but model called a tool` whenever retrieved chunks lacked an exact figure (e.g., Pfizer Q2 2023 geographic revenue). Isolating Pass 2 into a clean, tool-free `SystemMessage` + `HumanMessage(Context + Question)` fixed the crash and keeps synthesis strictly grounded.
3. **FAISS Singleton & Encoding Guard:**
   - `chunk_and_store()` checks character readability on the middle page (`(isalnum + isspace) / len >= 0.70`) before embedding.
   - `get_vector_db(pdf_path)` caches loaded FAISS indexes in `_VECTOR_DB[pdf_path.stem]` so repeated queries on the same filing run in ~1.5s instead of re-embedding on CPU.
4. **Observed Limitation in M0 (`data/m0_traces.json`):**
   With `chunk_size=1000`, `chunk_overlap=200`, and `k=4`, dense retrieval sometimes missed dense financial tables (for example, the Apple 2015 Balance Sheet query returned an empty answer in the M0 trace), which motivated adding the empty-response warning and running the M1 chunking/RAGAS benchmark.
