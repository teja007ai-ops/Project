import json
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
import time
from scripts.m0_tool_call import answer_question_with_trace
from openai import OpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness,ContextPrecision
import os
import pandas as pd


import instructor

# Point to the project root folder
PARENT_DIR = Path(__file__).resolve().parent.parent

# Append the target file name (e.g., data.json, config.yaml, etc.)
FILE_PATH = PARENT_DIR / "data/financebench/financebench/data/financebench_open_source.jsonl"

##########################################################################################################
#Loop Through the financebench_open_source.jsonl and look what exact pdfs are present 
##########################################################################################################

with open(FILE_PATH,"r",encoding = "utf-8") as file:
    records = [json.loads(line) for line in file if line.strip()]
    '''
    for line in file:
        line = line.strip()
        if not line :
            continue
        record = json.loads(line)
        records.append(record)
        '''
##########################################################################################################
#Loop Through the records in financebench/pds and keep only what are present in the above step(records)
##########################################################################################################
PDF_DIR  = PARENT_DIR/ "data/financebench/financebench/pdfs"
filter_records = [record for record in records if (PDF_DIR/f"{record['doc_name']}.pdf").exists()]

##########################################################################################################
#Select a pilot batch of 5-10 documents so our api dont run out of tokens 
##########################################################################################################
import random

random.seed(42)
random.shuffle(filter_records)

#group 2 random records per document
by_doc = {}

for record in filter_records:
    doc = record["doc_name"]
    if len(by_doc.setdefault(doc,[]))<2:
        by_doc[doc].append(record)

#slice records to get pilot batch
pilot_batch = [rec for recs in list(by_doc.values())[:3] for rec in recs]

pilot_items = []

for record in pilot_batch:
    doc_name = record["doc_name"]
    pdf_path = PDF_DIR / f"{doc_name}.pdf"

    pilot_items.append({
        "doc_name": doc_name,
        "pdf_path": pdf_path,
        "question_type": record["question_type"],
        "question": record["question"],
        "ground_truth": record["answer"],
        "financebench_id":record["financebench_id"]
    })

load_dotenv(PARENT_DIR/".env",override = True)


base_llm = ChatGroq(
    model = "openai/gpt-oss-20b",
    temperature = 0.0
    )

if __name__=="__main__":

#########################################################################################################
#Baseline B
#########################################################################################################
    results_file = PARENT_DIR/"data"/"results.jsonl"
    if not results_file.exists():
        results = []
        for item in pilot_items:
            start_time = time.perf_counter()
            baseline_resp = base_llm.invoke([HumanMessage(content = item["question"])])
            baseline_latency_ms = (time.perf_counter() - start_time) * 1000 
            baseline_answer = baseline_resp.content
#########################################################################################################
#M0  Rag pipeline
#########################################################################################################
            rag_trace = answer_question_with_trace(item["question"],pdf_path = item["pdf_path"])
            rag_answer = rag_trace["final_answer"]
            retrieved_contexts = rag_trace["retrieved_contexts"]
            rag_latency_ms = rag_trace["latency_ms"]
            result = {
                    "financebench_id": item["financebench_id"],
                    "question_type": item["question_type"],
                    "question": item["question"],
                    "ground_truth": item["ground_truth"],

                    "baseline_answer": baseline_answer,
                    "baseline_latency_ms": baseline_latency_ms,

                    "rag_answer": rag_answer,
                    "rag_latency_ms": rag_latency_ms,
                    "retrieved_contexts_count": len(retrieved_contexts),
                    "retrieved_contexts": retrieved_contexts,
                }
            results.append(result)
        with open(results_file,'w',encoding = "utf-8") as file:
            for line in results:
                file.write(json.dumps(line,default  = str,ensure_ascii = False)+"\n")

##########################################################################################################
#RAGAS
##########################################################################################################
    client = OpenAI(api_key = os.getenv("GROQ_API_KEY"),base_url="https://api.groq.com/openai/v1")
    

    judge_llm = llm_factory(
        model = "openai/gpt-oss-20b",
        provider = "openai",
        client = client,
        max_tokens=4096,#
        reasoning_effort = "low" ,#if tokens is the problem
        mode =  instructor.Mode.JSON#->returns clean json
    )

    faithfulness_metric = Faithfulness(llm = judge_llm)
    contextprecision_metric = ContextPrecision(llm = judge_llm)

    df = pd.read_json(results_file,lines =  True)
    def evaluate_row(row):
        faithfulness_val = None
        precision_val = None
        try:
            faithfulness_val =faithfulness_metric.score(
                    user_input = row['question'],
                    response = row['rag_answer'],
                    retrieved_contexts = row['retrieved_contexts']
                ).value
        except Exception as e:
            print(f"[Row {row.name}] Faithfulness failed: {e}")
        time.sleep(10)
        try:
            precision_val =contextprecision_metric.score(
                    user_input = row['question'],
                    retrieved_contexts = row['retrieved_contexts'],
                    reference = row['ground_truth']
                ).value
        except Exception as e:
            print(f"[Row {row.name}] ContextPrecision failed: {e}")
    
        time.sleep(10)  

        return pd.Series([faithfulness_val, precision_val])
    
    df[['faithfulness',"context_precision"]] = df.apply(evaluate_row,axis = 1)
    df['retrieved_contexts_count'] = df['retrieved_contexts'].apply(len)
    df = df.drop(columns = ['retrieved_contexts'])

    df.to_csv(PARENT_DIR/"data"/"m1_baseline_results.csv",index = False,encoding  ="utf-8-sig")
    
    print(df[['faithfulness','context_precision']].mean().round(3))