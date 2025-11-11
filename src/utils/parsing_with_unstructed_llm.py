import json
import logging
import sys, os
from typing import List, Dict, Any, Optional

# Third-party document processing and ML libraries
from unstructured.partition.pdf import partition_pdf
from unstructured.chunking.title import chunk_by_title

# FIX: Changed import path for Elements to the more stable unstructured.documents.elements
# The previous path 'unstructured_client.models' is frequently deprecated.
from unstructured.documents.elements import Element, CompositeElement

# LangChain components for RAG
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
import chromadb
from chromadb.config import Settings
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
from src.utils.loguru_logging import logger
# from loguru_logging import logger

# # --- 1. Logging Configuration ---
# # Configure standard Python logging
# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
#     datefmt="%Y-%m-%d %H:%M:%S",
#     stream=sys.stdout,
# )
# logger = logging.getLogger(__name__)

# Load environment variables (e.g., OPENAI_API_KEY)
load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    logger.error(
        "The OPENAI_API_KEY environment variable is NOT set. The AI summarization and embedding steps will fail."
    )


MAX_TEXT_CONTEXT_LENGTH = (
    100000  # Approximate character limit for raw text/HTML to avoid overflow
)
MAX_IMAGES = 50
PERSIST_BASE_DIR = "data_cache"

# --- 2. Core Pipeline Functions ---


def partition_document(file_path: str) -> List[Element]:
    """
    Extracts elements from a PDF document using the 'unstructured' library.

    Uses hi_res strategy for better accuracy and extracts table structure
    and image base64 data for multimodal RAG.

    Args:
        file_path: The local path to the PDF file.

    Returns:
        A list of unstructured document elements (Element objects).
    """
    logger.info(f"Starting partition for document: {file_path}")

    if not file_path:
        logger.error("PDF file path cannot be empty.")
        raise FileNotFoundError("PDF file path not provided.")

    try:
        elements = partition_pdf(
            filename=file_path,
            strategy="hi_res",  # High-resolution extraction
            infer_table_structure=True,  # Keeps tables as structured HTML
            extract_image_block_types=["Image"],
            extract_image_block_to_payload=True,  # Stores images as base64
            chunking_strategy="by_title",  # enable header detection pipeline
            languages=["eng"],
            ocr_images=True,
            skip_infer_table_types=False,
        )
        logger.info(
            f"Successfully extracted {len(elements)} elements from the document."
        )
        return elements
    except Exception as e:
        logger.critical(f"FATAL: Failed to partition document {file_path}. Error: {e}")
        raise RuntimeError(f"Document partitioning failed: {e}")


def create_chunks_by_title(elements: List[Element]) -> List[CompositeElement]:
    """
    Creates semantically relevant chunks by grouping elements under document titles.

    Args:
        elements: The list of raw elements returned by partition_document.

    Returns:
        A list of CompositeElements (chunks) optimized for context.
    """
    logger.info("Starting smart chunking using title-based strategy...")

    try:
        chunks = chunk_by_title(
            elements,
            max_characters=2000,  # Hard cap (approx 700-800 tokens)
            new_after_n_chars=1800,  # Split sections slightly before max
            combine_text_under_n_chars=200,  # Merge tiny sections (like Q&A fragments)
        )
        logger.info(f"Successfully created {len(chunks)} contextual chunks.")
        return chunks
    except Exception as e:
        logger.error(f"Chunking failed: {e}")
        # Return empty list or re-raise based on desired failure mode
        return []


def separate_content_types(chunk: CompositeElement) -> Dict[str, Any]:
    """
    Analyzes a chunk and separates its content into text, tables (HTML), and images (Base64).

    Args:
        chunk: A CompositeElement chunk from chunk_by_title.

    Returns:
        A dictionary containing separated content: {'text', 'tables', 'images', 'types'}.
    """
    content_data = {"text": chunk.text, "tables": [], "images": [], "types": ["text"]}

    # orig_elements holds the constituent elements that were merged into this chunk
    if hasattr(chunk, "metadata") and hasattr(chunk.metadata, "orig_elements"):
        for element in chunk.metadata.orig_elements:
            element_type = type(element).__name__

            if element_type == "Table":
                content_data["types"].append("table")
                # Prioritize structured HTML representation
                table_html = getattr(element.metadata, "text_as_html", element.text)
                content_data["tables"].append(table_html)

            elif element_type == "Image":
                if hasattr(element, "metadata") and hasattr(
                    element.metadata, "image_base64"
                ):
                    content_data["types"].append("image")
                    content_data["images"].append(element.metadata.image_base64)

    # Ensure types are unique
    content_data["types"] = list(set(content_data["types"]))

    logger.debug(
        f"Content analysis complete. Types: {content_data['types']}, Tables: {len(content_data['tables'])}, Images: {len(content_data['images'])}"
    )
    return content_data


def create_ai_enhanced_summary(text: str, tables: List[str], images: List[str]) -> str:
    """
    Generates an AI-enhanced, searchable summary for multimodal content using GPT-4o.

    This function builds a vision-enabled prompt, sends the text, tables, and images
    to the LLM, and retrieves a dense description optimized for retrieval.

    Args:
        text: The main text content of the chunk.
        tables: List of table HTML strings.
        images: List of image base64 strings.

    Returns:
        A detailed, searchable string description, or a simple fallback summary on failure.
    """
    logger.debug("Building AI-enhanced summary prompt...")

    # Fallback/Error state summary
    fallback_summary = f"{text[:300]}..."
    if tables:
        fallback_summary += f" [Contains {len(tables)} table(s)]"
    if images:
        fallback_summary += f" [Contains {len(images)} image(s)]"

    try:
        # GPT-4o supports multimodal input (text, tables, images)
        llm = ChatOpenAI(model="gpt-4o", temperature=0)

        # --- 1. Build the Text Prompt ---
        prompt_text = f"""
            You are an expert in **construction project management, civil engineering, and cost estimation**. 
            Your task is to create a **searchable semantic description** that will be stored in a vector database 
            for information retrieval by AI agents. The goal is to maximize **findability**, not brevity.

            You will receive content extracted from PDF pages that may contain a mix of text, tables, and images.

            ---

            ### CONTENT TO ANALYZE:
            TEXT CONTENT:
            {text}

        """

        # Add parsed tables (HTML snippets)
        if tables:
            prompt_text += "\nTABLES (Parsed as HTML snippets):\n"
            for i, table in enumerate(tables):
                prompt_text += f"Table {i+1} (first 1000 chars):\n{table[:1000]}...\n\n"

        # Add images or OCR-derived visuals if available
        if images:
            prompt_text += "\nIMAGE DESCRIPTIONS / VISUAL DATA:\n"
            for i, img_desc in enumerate(images):
                prompt_text += f"Image {i+1}: {img_desc[:1000]}...\n\n"

        prompt_text += """
            ---

            ### YOUR TASK:
            Create a **detailed, searchable summary** that captures:
            1. The **construction context** — e.g., activity type (earthwork, piling, drainage, roadwork, bridge, etc.).
            2. **Quantitative details** — measurements, quantities, units (e.g., 120,000 m³ soil, 79,000 yen/ton).
            3. **Cost and calculation logic** — formulae or relationships (e.g., cost = unit × quantity).
            4. **Project stage or purpose** — which part of the project this belongs to (e.g., 3rd stage double-tracking).
            5. **Dependencies or outcomes** — what this work enables or affects (e.g., foundation, access road, substructure).
            6. **Potential questions this data can answer** (e.g., "What is the cost of soil stabilization?" or "How long is the embankment work?").
            7. **Alternative search terms** (synonyms, domain keywords, related concepts).

            If the section contains mostly tables or images, summarize them in **natural language**, describing patterns, categories, or data types.

            If the text appears corrupted, illegible, or nonsensical, output:
            > "This section contains corrupted or unreadable data; skip for semantic indexing."

            ---

            ### OUTPUT FORMAT:
            **Searchable Semantic Description:**
            <your detailed description here>

            **Search Keywords (comma-separated):**
            <relevant keywords and alternate search terms>
            """

        # --- 2. Build the Message Payload ---
        message_content = [{"type": "text", "text": prompt_text}]

        # Add images to the message payload
        for image_base64 in images:
            # Note: Assuming JPEG mime type for base64 image data
            message_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
                }
            )

        # 3. Send to AI
        message = HumanMessage(content=message_content)
        response = llm.invoke([message])

        return response.content

    except Exception as e:
        logger.error(
            f"AI Summary failed for chunk. Falling back to simple text. Error: {e}"
        )
        # Return fallback summary on API failure, timeout, or other exception
        return fallback_summary


def summarise_chunks(chunks: List[CompositeElement]) -> List[Document]:
    """
    Iterates through all chunks, performs content analysis, and generates AI-enhanced
    summaries for multimodal chunks.

    Args:
        chunks: A list of processed document chunks.

    Returns:
        A list of LangChain Document objects ready for embedding.
    """
    logger.info("Starting AI summarization and document creation...")

    langchain_documents: List[Document] = []
    total_chunks = len(chunks)

    for i, chunk in enumerate(chunks):
        current_chunk = i + 1
        logger.info(f"--- Processing chunk {current_chunk}/{total_chunks} ---")

        content_data = separate_content_types(chunk)

        if content_data["tables"] or content_data["images"]:
            logger.info(
                f"Chunk contains multimodal content (Tables: {len(content_data['tables'])}, Images: {len(content_data['images'])}). Creating AI summary."
            )
            enhanced_content = create_ai_enhanced_summary(
                content_data["text"], content_data["tables"], content_data["images"]
            )
            logger.info(
                f"AI summary created successfully. Preview: {enhanced_content[:100]}..."
            )
        else:
            logger.info("Chunk contains only text. Using raw text.")
            enhanced_content = content_data['text']
            # enhanced_content = create_ai_enhanced_summary(
            #     content_data["text"], content_data["tables"], content_data["images"]
            # )

        # Create LangChain Document with rich metadata
        doc = Document(
            page_content=enhanced_content,  # The searchable content used by the vector store
            metadata={
                "original_content": json.dumps(
                    {  # Store raw content for downstream retrieval/display
                        "raw_text": content_data["text"],
                        "tables_html": content_data["tables"],
                        "images_base64": content_data["images"],
                    }
                ),
                # Add other useful metadata from the chunk itself if needed
                "source": (
                    chunk.metadata.filename
                    if hasattr(chunk.metadata, "filename")
                    else "unknown"
                ),
                "page_number": (
                    chunk.metadata.page_number
                    if hasattr(chunk.metadata, "page_number")
                    else "unknown"
                ),
            },
        )

        langchain_documents.append(doc)

    logger.info(
        f"Finished processing and summarizing {len(langchain_documents)} documents."
    )
    return langchain_documents

def get_chroma_client(
    mode: str = "local_persist",
    persist_directory: str = "./chroma_store",
    chroma_host: Optional[str] = None,
    chroma_port: Optional[int] = None,
    auth_token: Optional[str] = None,
    cloud_api_url: Optional[str] = None,
    tenant_id: Optional[str] = None,
    database: Optional[str] = None,
) -> chromadb.Client:
    """
    Initialize a Chroma client across multiple connection modes.

    Supported modes:
      - 'local_persist'   : Local persistent DuckDB+Parquet (default)
      - 'in_memory'       : Non-persistent (RAM-only)
      - 'client_http'     : Remote Chroma server (no auth)
      - 'client_http_auth': Remote Chroma with token authentication
      - 'cloud'           : Chroma Cloud managed service
      - 'custom_path'     : Local DuckDB store at custom directory

    Returns:
        chromadb.Client instance.
    """

    mode = mode.lower().strip()

    # --- LOCAL: DuckDB Persistent Store ---
    if mode == "local_persist":
        print(f"✅ Connecting to local Chroma (DuckDB) at: {persist_directory}")
        client = chromadb.Client(Settings(persist_directory=persist_directory))

    # --- IN-MEMORY ---
    elif mode == "in_memory":
        print("🧠 Connecting to in-memory Chroma (non-persistent)")
        client = chromadb.Client(Settings(persist_directory=None))

    # --- REMOTE HTTP (No Auth) ---
    elif mode == "client_http":
        assert chroma_host and chroma_port, "❌ Provide chroma_host and chroma_port for client_http mode"
        print(f"🌐 Connecting to remote Chroma server at http://{chroma_host}:{chroma_port}")
        client = chromadb.HttpClient(host=chroma_host, port=chroma_port)

    # --- REMOTE HTTP + AUTH ---
    elif mode == "client_http_auth":
        assert chroma_host and chroma_port and auth_token, \
            "❌ Provide chroma_host, chroma_port, and auth_token for client_http_auth mode"
        print(f"🔒 Connecting to remote Chroma (auth) at http://{chroma_host}:{chroma_port}")
        client = chromadb.HttpClient(
            host=chroma_host,
            port=chroma_port,
            headers={"Authorization": f"Bearer {auth_token}"}
        )

    # --- CLOUD SERVICE (Managed Chroma) ---
    elif mode == "cloud":
        assert cloud_api_url and auth_token, \
            "❌ Provide cloud_api_url and auth_token for Chroma Cloud mode"
        print(f"☁️ Connecting to Chroma Cloud at {cloud_api_url}")
        client = chromadb.HttpClient(
            host=cloud_api_url,
            headers={
                "Authorization": f"Bearer {auth_token}",
                "X-Chroma-Tenant": tenant_id or "default",
                "X-Chroma-Database": database or "default"
            }
        )

    # --- CUSTOM LOCAL PATH ---
    elif mode == "custom_path":
        assert persist_directory, "❌ Specify persist_directory for custom_path mode"
        print(f"📂 Connecting to custom local Chroma store at {persist_directory}")
        client = chromadb.Client(Settings(persist_directory=persist_directory))

    else:
        raise ValueError(f"❌ Unknown Chroma mode: '{mode}'")

    return client

def create_vector_store(
    documents: List[Document],
    mode: str = 'local_persist',
    collection_name: str = "common",
    client: Optional[chromadb.Client] = None,
    persist_directory: str = "dbv2/chroma_db",
    chroma_host: str = 'localhost',
    chroma_port: int = 8000
) -> Chroma:
    """
    Creates a Chroma vector store using an existing Chroma client (if provided).

    Args:
        documents: List of LangChain Documents with AI-enhanced content.
        collection_name: Logical name for the Chroma collection.
        client: Optional existing chromadb.Client.
        persist_directory: Used only when creating a local client automatically.

    Returns:
        Chroma vector store object ready for retrieval.
    """
    logger.info(f"📦 Creating vector store for collection: {collection_name}")

    try:
        # Use provided Chroma client or create a default one
        if client is None:
            logger.info("No Chroma client provided. Initializing local persistent client...")
            client = get_chroma_client(mode="local_persist", persist_directory=persist_directory)

        # Prepare embedding model
        embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

        # Initialize LangChain-Chroma interface
        vectorstore = Chroma(
            client=client,
            collection_name=collection_name,
            embedding_function=embedding_model,
        )

        # Add documents to collection
        vectorstore.add_documents(documents)
        logger.info(" Vector store populated successfully and ready for queries.")
        return vectorstore

    except Exception as e:
        logger.critical(f" Failed to create or persist vector store: {e}")
        raise RuntimeError(f"Vector store creation failed: {e}")

def run_complete_ingestion_pipeline(
    pdf_path: str, 
    collection_name: str = "common",
    chroma_mode: str = 'local_persist',
    chroma_host: str = 'localhost',
    chroma_port: int = 8000
) -> Chroma:
    """
    Executes the complete RAG ingestion pipeline: Partition -> Chunk -> Summarize -> Embed.

    Args:
        pdf_path: The file path to the source PDF document.

    Returns:
        The final Chroma vector store instance.
    """
    logger.info("=" * 50)
    logger.info(f"STARTING RAG INGESTION PIPELINE for PDF: {pdf_path}")
    logger.info("=" * 50)

    try:
        # Step 1: Partition
        elements = partition_document(pdf_path)

        # Step 2: Chunk
        chunks = create_chunks_by_title(elements)
        if not chunks:
            logger.warning("No chunks created. Halting pipeline.")
            raise ValueError("Chunking resulted in zero documents.")

        # Step 3: AI Summarisation and Document Conversion
        summarised_chunks = summarise_chunks(chunks)
        if chroma_mode == 'client_http':
            chromo_client = get_chroma_client(
                mode= chroma_mode,
                chroma_host= chroma_host,
                chroma_port= 8000
            )

            # Step 4: Vector Store Creation
            db = create_vector_store(
                documents = summarised_chunks,
                mode = chroma_mode,
                persist_directory="dbv3/chroma_db",
                collection_name=collection_name,
                chroma_host = chroma_host,
                chroma_port = chroma_port,
                client = chromo_client 
            )
        else:
        
            # Step 4: Vector Store Creation
            db = create_vector_store(
                documents = summarised_chunks,
                mode = chroma_mode,
                persist_directory="dbv3/chroma_db",
                collection_name=collection_name,
                chroma_host = chroma_host,
                chroma_port = chroma_port
            )


        logger.info("Pipeline completed successfully! Database ready for retrieval.")
        return db

    except Exception as e:
        logger.critical(f"PIPELINE CRITICAL FAILURE: {e}")
        # In a real production system, you would add monitoring alerts here
        raise

def generate_final_answer(chunks: List[Document], query: str) -> str:
    """
    Generates the final answer using multimodal content from a list of retrieved documents (chunks).

    This version includes context clipping and image limits for production robustness,
    preventing prompt overflow and ensuring reliable execution.

    Args:
        chunks: A list of LangChain Document objects (retrieved context).
        query: The user's question.

    Returns:
        The LLM's final generated answer or an error message.
    """
    logger.info(f"Starting final answer generation for query: '{query[:50]}...'")

    current_text_length = 0
    images_count = 0
    message_content = []
    text_prompt_parts = []

    # Initial instruction text
    instruction_text = f"""You are an expert Q&A system. Based ONLY on the following context and associated images, provide a clear, comprehensive answer to the user's question. 
    
    If the provided documents don't contain sufficient information, state, "I don't have enough information to answer that question based on the provided documents."
    
    USER QUESTION: {query}
    
    --- CONTEXT CHUNKS ---
    
    """

    # --- 1. Iterate and Clip Context ---
    for i, chunk in enumerate(chunks):
        # Stop adding text context if the limit is reached
        if current_text_length >= MAX_TEXT_CONTEXT_LENGTH:
            logger.warning(
                f"Stopped adding text context after chunk {i} due to context limit ({MAX_TEXT_CONTEXT_LENGTH} chars)."
            )
            break

        # Include citation information in the prompt for LLM grounding
        chunk_prompt = f"\n--- Document {i+1} (Source: Page {chunk.metadata.get('page_number', 'Unknown')}) ---\n"

        try:
            if "original_content" in chunk.metadata:
                original_data = json.loads(chunk.metadata["original_content"])

                # Add raw text
                raw_text = original_data.get("raw_text", "")
                if raw_text:
                    chunk_prompt += f"TEXT:\n{raw_text}\n\n"

                # Add tables as HTML
                tables_html = original_data.get("tables_html", [])
                if tables_html:
                    chunk_prompt += "TABLES:\n"
                    for j, table in enumerate(tables_html):
                        chunk_prompt += f"Table {j+1}:\n{table}\n\n"

                # Add images to the multimodal payload if limits allow
                images_base64 = original_data.get("images_base64", [])
                for image_base64 in images_base64:
                    if images_count < MAX_IMAGES:
                        # Add image to the main message payload
                        message_content.append(
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{image_base64}"
                                },
                            }
                        )
                        images_count += 1
                    else:
                        logger.warning(
                            f"Stopped adding images after {MAX_IMAGES} limit reached."
                        )
                        break

            # Check new length after adding this chunk's text/tables
            new_text_length = current_text_length + len(chunk_prompt)
            if new_text_length < MAX_TEXT_CONTEXT_LENGTH:
                text_prompt_parts.append(chunk_prompt)
                current_text_length = new_text_length
            else:
                logger.warning(f"Skipped chunk {i+1} to avoid exceeding context limit.")
                break  # Stop processing chunks

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse original_content for chunk {i+1}: {e}")
        except Exception as e:
            logger.error(f"Error processing chunk {i+1}: {e}")

    # --- 2. Final Message Construction and LLM Call ---

    final_text_prompt = final_text_prompt = (
        "".join([instruction_text] + text_prompt_parts) + "\nANSWER:"
    )

    # Prepend the text prompt (which is the main part)
    message_content.insert(0, {"type": "text", "text": final_text_prompt})

    logger.info(
        f"Final prompt text length: ~{len(final_text_prompt)} chars. Total images sent: {images_count}."
    )

    try:
        # Use gpt-4o for multimodal processing
        llm = ChatOpenAI(model="gpt-4o", temperature=0.1)

        message = HumanMessage(content=message_content)
        response = llm.invoke([message])

        return response.content

    except Exception as e:
        logger.critical(
            f"LLM API Call Failed during final answer generation. Check token limits or API key. Error: {e}"
        )
        return (
            "Sorry, I encountered a critical error while generating the final answer."
        )

def export_chunks_to_json(chunks, filename="chunks_export.json"):
    """
    Export LangChain Document chunks to a clean JSON file.

    Each chunk includes:
      - chunk_id (1-based)
      - enhanced_content (text content)
      - metadata (preserving file, page, section, etc.)
    """
    export_data = []

    for i, doc in enumerate(chunks):
        # Handle page_content safely (for LangChain >=0.1)
        text = getattr(doc, "page_content", None) or getattr(doc, "content", "")

        # Handle metadata safely
        metadata = doc.metadata or {}

        # Parse original_content only if it's valid JSON
        original_content = metadata.get("original_content")
        if isinstance(original_content, str):
            try:
                original_content = json.loads(original_content)
            except json.JSONDecodeError:
                original_content = {"raw_text": original_content}
        elif not isinstance(original_content, dict):
            original_content = {"raw_text": str(original_content)}

        # Combine metadata cleanly
        clean_metadata = {
            "source_file": metadata.get("source", ""),
            "page": metadata.get("page", None),
            "section": metadata.get("section_title", ""),
            "original_content": original_content,
        }

        chunk_data = {
            "chunk_id": i + 1,
            "enhanced_content": text.strip(),
            "metadata": clean_metadata,
        }
        export_data.append(chunk_data)

    # Write to disk
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(export_data, f, indent=2, ensure_ascii=False)

    print(f" Exported {len(export_data)} chunks → {filename}")
    return export_data
# ==========
# pdf_path="/Users/prem.kumar/Documents/proplen_ai_assignments/data/Sample files for extraction/Construction planning and costing.pdf"
# collection_name = "construction_costs_v2" # "cost_planning"
# persist_directory = "dbv3/chroma_db"
# run_complete_ingestion_pipeline(pdf_path = pdf_path,collection_name=collection_name,chroma_mode="client_http", chroma_host='localhost',chroma_port=8000,)

# client = get_chroma_client(mode="client_http", chroma_host='localhost',chroma_port=8000,
#                            persist_directory=persist_directory)
# # Initialize LangChain-Chroma interface
# vectorstore = Chroma(
#     client=client,
#     collection_name=collection_name,
#     embedding_function= OpenAIEmbeddings(model="text-embedding-3-small"),
# )


# prompt = """
# You are an expert in construction cost estimation and technical document data extraction. 
# You will be given text extracted from a technical PDF report that includes both descriptions and numerical data about construction costs.

# Your task:
# 1. Identify all rows that describe cost items, materials, or work components.
# 2. Extract structured data in the following JSON format, one object per item.

# JSON SCHEMA:
# [
#   {
#     "item_name": "string - Description of the cost item (e.g., "Bearing Pile", "Site Access Road")",
#     "quantity": "number Extracted quantity (e.g., 736.2t, 120,000.0m3)",
#     "unit_price_yen": "number - Unit price in Yen (e.g., 79,000 yen per t)",
#     "total_cost_yen": "number - Calculated or extracted total cost in Yen",
#     "cost_type": "string - either 'foreign cost' or 'local cost' if mentioned or inferred"
#   }
# ]

# Guidelines:
# - Parse both tables and inline text for possible cost entries.
# - If the quantity or price is missing, set the value to null.
# - If the cost type is not explicitly stated, infer it from context if possible.
# - Always output a valid JSON array (no extra commentary).
# - Do not summarize or explain — return only structured JSON data.


# Example Output:
# [
#   {
#     "item_name": "Bearing Pile",
#     "quantity": "736.2",
#     "unit_price_yen": 79000,
#     "total_cost_yen": 58160000,
#     "cost_type": "local cost"
#   }
# ]

# Now extract structured cost data from the following text:
# """


# retriever = vectorstore.as_retriever(search_kwargs={"k": 30})
# chunks = retriever.invoke(prompt)
# print(chunks)

# final_answer = generate_final_answer(chunks, prompt)
# print(final_answer)
