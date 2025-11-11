import os
import json
import pandas as pd
import psycopg2
from psycopg2 import sql
from prefect import flow, task
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from dotenv import load_dotenv
import openai
import chromadb
from loguru import logger

# === Custom utilities ===
from src.utils.parsing_with_pymupdf_and_llm import *
from src.utils.parsing_with_unstructed_llm import *
from src.utils.pure_table import *
from src.utils.loguru_logging import logger

# -------------------------------------------------------
# Load environment
# -------------------------------------------------------
load_dotenv()

ENV = {
    "openai": {
        "api_key": os.getenv("OPENAI_API_KEY", ""),
        "default_model": os.getenv("OPENAI_MODEL", "gpt-4o"),
        "embedding_model": os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
    },
    "postgres": {
        "host": os.getenv("PGHOST", "localhost"),
        "port": int(os.getenv("PGPORT", "5432")),
        "user": os.getenv("PGUSER", "postgres"),
        "password": os.getenv("PGPASSWORD", "postgres"),
        "dbname": os.getenv("PGDATABASE", "construction_db"),
    },
    "chroma": {
        "mode": os.getenv("CHROMA_MODE", "local_persist"),
        "persist_directory": os.getenv("CHROMA_PERSIST_DIR", "./chroma_store"),
        "chroma_host": os.getenv("CHROMA_HOST"),
        "chroma_port": os.getenv("CHROMA_PORT", 8000),
    },
    "paths": {
        "input_dir": os.getenv("INPUT_PDF_DIR", "./data/input_pdfs"),
        "output_dir": os.getenv("OUTPUT_DIR", "./data/output"),
    },
}

# -------------------------------------------------------
# PREFECT TASKS
# -------------------------------------------------------

@task(retries=2, retry_delay_seconds=10)
def check_if_pdf_exists(pdf_path: str, ENV: dict) -> bool:
    """Check if PDF exists and readable."""
    input_dir = ENV["paths"]["input_dir"]
    pdf_full = pdf_path if os.path.isabs(pdf_path) else os.path.join(input_dir, pdf_path)

    if not os.path.exists(pdf_full):
        logger.error(f"❌ PDF not found: {pdf_full}")
        return False
    if not os.access(pdf_full, os.R_OK):
        logger.error(f"🚫 PDF not readable: {pdf_full}")
        return False

    size_kb = os.path.getsize(pdf_full) / 1024
    logger.success(f"✅ Found PDF: {pdf_full} ({size_kb:.2f} KB)")
    return True


@task(retries=2)
def process_pdf_table(pdf_path: str, table_name: str, ENV: dict):
    logger.info(f"🧾 Extracting tables from {pdf_path} → {table_name}")
    extract_tables_save_to_sql(pdf_path, table_name, ENV)
    logger.success(f"✅ Tables extracted and saved → {table_name}")


@task(retries=2)
def process_pdf_image(pdf_path: str, image_save_dir: str, collection_name: str, ENV: dict):
    logger.info(f"🖼️ Processing image-based PDF: {pdf_path}")
    process_pdf_to_chromadb(
        pdf_path=pdf_path,
        collection_name=collection_name,
        image_dir=image_save_dir,
        chroma_mode=ENV["chroma"]["mode"],
        chroma_host=ENV["chroma"]["chroma_host"],
        chroma_port=int(ENV["chroma"]["chroma_port"]),
    )
    logger.success(f"✅ Image-based PDF stored in ChromaDB → {collection_name}")


@task(retries=2)
def process_pdf_text(pdf_path: str, ENV: dict, collection_name: str):
    logger.info(f"📚 Processing text-based PDF: {pdf_path}")
    run_complete_ingestion_pipeline(
        pdf_path,
        collection_name=collection_name,
        chroma_mode=ENV["chroma"]["mode"],
        chroma_host=ENV["chroma"]["chroma_host"],
        chroma_port=int(ENV["chroma"]["chroma_port"]),
    )
    logger.success(f"✅ Text PDF processed and stored in ChromaDB → {collection_name}")


@task
def get_k_retrieval_docs_vectordb(ENV, collection_name: str, query: str, processed_func: str, k: int = 3):
    """Retrieve top K docs from Chroma for given query."""
    chroma_client = get_chroma_client(
        mode=ENV["chroma"]["mode"],
        persist_directory=ENV["chroma"]["persist_directory"],
        chroma_host=ENV["chroma"]["chroma_host"],
        chroma_port=int(ENV["chroma"]["chroma_port"]),
    )

    if processed_func == "process_pdf_image":
        res = get_k_retrieval_docs(
            chroma_client=chroma_client,
            collection_name=collection_name,
            openai_client=openai.OpenAI(api_key=ENV["openai"]["api_key"]),
            query=query,
            k=k,
        )
    elif processed_func == "process_pdf_text":
        emb_model = ENV["openai"]["embedding_model"]
        vectorstore = Chroma(
            client=chroma_client,
            collection_name=collection_name,
            embedding_function=OpenAIEmbeddings(model=emb_model),
        )
        retriever = vectorstore.as_retriever(search_kwargs={"k": k})
        res = retriever.invoke(query)
    else:
        logger.warning("⚠️ Invalid processed_func name.")
        res = None

    return res


@task
def get_llm_response(ENV, k_records, query: str, processed_func: str):
    """Ask GPT or use retrieval to generate response."""
    if processed_func == "process_pdf_image":
        res = query_gpt4o_from_metadata_list(
            client=openai.OpenAI(api_key=ENV["openai"]["api_key"]),
            query=query,
            metadata_list=k_records["metadatas"][0],
            model=ENV["openai"]["default_model"],
            temperature=0.1,
        )
    elif processed_func == "process_pdf_text":
        res = generate_final_answer(k_records, query)
    else:
        logger.warning("⚠️ Invalid processed_func.")
        res = None

    return res


@task
def save_to_postgres(lm_response_json, table_name: str, ENV: dict):
    """Save JSON/structured LLM response to Postgres."""
    list_dict = convert_to_json(lm_response_json) 
    print(list_dict)
    df = pd.DataFrame(list_dict) 
    

    username = ENV["postgres"]["user"] 
    password = ENV["postgres"]["password"] 
    host = ENV["postgres"]["host"] 
    port = ENV["postgres"]["port"] 
    database_name = ENV["postgres"]["dbname"] 

    save_to_sql(username,password,host,port,database_name,table_name,df)

    logger.success(f" Data saved to Postgres → {table_name}")


# -------------------------------------------------------
# FLOW ORCHESTRATION
# -------------------------------------------------------

cost_query = """
        You are an expert in construction cost estimation and technical document data extraction. 
        You will be given text extracted from a technical PDF report that includes both descriptions and numerical data about construction costs.

        Your task:
        1. Identify all rows that describe cost items, materials, or work components.
        2. Extract structured data in the following JSON format, one object per item.

        JSON SCHEMA:
        [
        {
            "item_name": "string - Description of the cost item (e.g., "Bearing Pile", "Site Access Road")",
            "quantity": "number Extracted quantity (e.g., 736.2t, 120,000.0m3)",
            "unit_price_yen": "number - Unit price in Yen (e.g., 79,000 yen per t)",
            "total_cost_yen": "number - Calculated or extracted total cost in Yen",
            "cost_type": "string - either 'foreign cost' or 'local cost' if mentioned or inferred"
        }
        ]

        Guidelines:
        - Parse both tables and inline text for possible cost entries.
        - If the quantity or price is missing, set the value to null.
        - If the cost type is not explicitly stated, infer it from context if possible.
        - Always output a valid JSON array (no extra commentary).
        - Do not summarize or explain — return only structured JSON data.


        Example Output:
        [
        {
            "item_name": "Bearing Pile",
            "quantity": "736.2",
            "unit_price_yen": 79000,
            "total_cost_yen": 58160000,
            "cost_type": "local cost"
        }
        ]

        Now extract structured cost data from the following text:
        
"""
ura_query = """
            You are given a portion of the *URA Circular on GFA Area Definition* document.  
    Your goal is to extract *regulatory rules* into a structured JSON format.

    ### INSTRUCTIONS:
    From the document text, extract each rule question (e.g.,“Q1”, "Q2", "Q3",“Q6.”, “Q7.”, “Q100”,etc.) and its explanation.
    

    For each rule, identify and extract the following fields:

    1. **rule_id** → The question number identifier from Q1 to Q25 (e.g., "Q6", "Q7", "Q17").
    2. **rule_summary** → A concise but complete summary of the rule or clarification in plain English.if there is a date or numbers or special words in the explanation.
    3. **measurement_basis** → The key measurement logic or principle mentioned (e.g., “middle of the wall”, “edge of covered area”).  
    If there are multiple possible cases, summarize them in one clear sentence.

    If an image or figure caption provides a hint about the rule’s application, include that context in the `measurement_basis` or `rule_summary`.

    ---

    ### OUTPUT FORMAT:
    Return only valid JSON as an array of objects, for example:

    [
    {
        "rule_id": "Q6",
        "rule_summary": "Summary text here...",
        "measurement_basis": "Measurement logic here..."
    }
    ]

    If no rule is found, return an empty list: []
    """

@flow(name="construction_pdf_pipeline")
def process_all_pdfs():
    # pdf_1 = "data/Sample files for extraction/Project schedule document.pdf"
    # process_pdf_table(pdf_1, table_name="project_task", ENV = ENV)

    # pdf_2 = "data/Sample files for extraction/Construction planning and costing.pdf"
    # process_pdf_text(pdf_2, ENV = ENV, collection_name="con_cost_planning")
    # k_records = get_k_retrieval_docs_vectordb(
    #     ENV, "con_cost_planning", query=cost_query, processed_func="process_pdf_text", k=30
    # )
    # response = get_llm_response(ENV, k_records, cost_query, "process_pdf_text")
    # save_to_postgres(response, "construction_costs", ENV = ENV)

    # pdf_3 = "data/Sample files for extraction/URA-Circular on GFA area definition.pdf"
    # process_pdf_text(pdf_3, ENV, collection_name="ura_circular")
    # k_records = get_k_retrieval_docs_vectordb(
    #     ENV, "ura_circular", query=ura_query, processed_func="process_pdf_text", k=20
    # )
    # response = get_llm_response(ENV, k_records, ura_query, "process_pdf_text")

    # save_to_postgres(response, "ura_rules", ENV)

    pdf_4 = "data/Sample files for extraction/construction approvals -long process chart.pdf"
    process_pdf_image(pdf_4, image_save_dir="./images", collection_name="flow_chart", ENV = ENV)

    logger.success(" All PDFs processed successfully.")


# ENTRY POINT
if __name__ == "__main__":
    process_all_pdfs()
