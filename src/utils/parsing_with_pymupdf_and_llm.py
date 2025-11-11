import pymupdf4llm
from langchain_text_splitters import MarkdownTextSplitter
import re
import base64,hashlib
from typing import Tuple, Dict, Any, List, Optional
import os,json
from openai import OpenAI
import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from chromadb.config import Settings
from chromadb.utils import embedding_functions
from tqdm import tqdm 
from pprint import pprint
# import pymupdf_layout
from dotenv import load_dotenv
import dlt
from src.utils.loguru_logging import logger
load_dotenv()


# ========== STEP 1: Extract images and clean text ==========
def _hash_chunk(text: str) -> str:
    """Create a short hash key for caching identical chunks."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]

def extract_images_and_clean_text(
    chunk_text: str,
    image_dir: str,
    pdf_path: str
) -> Tuple[str, List[str]]:
    """
    Robustly extracts images from Markdown text produced by pymupdf4llm.to_markdown.
    Handles all possible path styles and image locations.

    Args:
        chunk_text: Markdown content of a chunk.
        image_dir: Folder where images were extracted (e.g. "./images").
        pdf_path: Full path of the source PDF (used to derive fallback directory).

    Returns:
        cleaned_text (str): Text with all image tags removed.
        image_base64s (List[str]): Base64-encoded strings of the found images.
    """
    # Match all Markdown image tags ![](anything.png)
    image_pattern = re.compile(r'!\[\]\(([^)]+\.(?:png|jpg|jpeg|gif))\)', re.IGNORECASE)
    image_refs = image_pattern.findall(chunk_text)

    image_base64s = []
    cleaned_text = image_pattern.sub("", chunk_text).strip()

    # Normalize and sanitize PDF name
    pdf_base = os.path.splitext(os.path.basename(pdf_path))[0].replace(" ", "-")

    for img_ref in image_refs:
        original_ref = img_ref.strip()
        normalized_ref = original_ref.replace(" ", "-")
        found_path = None

        # --- 1️⃣ Directly check as-is ---
        if os.path.exists(normalized_ref):
            found_path = normalized_ref

        # --- 2️⃣ Check inside provided image_dir ---
        elif os.path.exists(os.path.join(image_dir, os.path.basename(normalized_ref))):
            found_path = os.path.join(image_dir, os.path.basename(normalized_ref))

        # --- 3️⃣ Check next to PDF file (same directory as PDF) ---
        elif os.path.exists(os.path.join(os.path.dirname(pdf_path), os.path.basename(normalized_ref))):
            found_path = os.path.join(os.path.dirname(pdf_path), os.path.basename(normalized_ref))

        # --- 4️⃣ Try using sanitized filename ---
        else:
            alt_name = f"{pdf_base}-{os.path.basename(normalized_ref)}"
            alt_path = os.path.join(image_dir, alt_name)
            if os.path.exists(alt_path):
                found_path = alt_path

        if not found_path:
            logger.info(f"Image not found for reference: {original_ref}")
            continue

        # --- Read the image safely ---
        try:
            with open(found_path, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode("utf-8")
                image_base64s.append(img_b64)
        except Exception as e:
            logger.error(f"Could not read image {found_path}: {e}")

    return cleaned_text, image_base64s

# ========== STEP 2: Summarize chunk (text + image base64) ==========

def summarize_chunk_with_llm(client, chunk_text: str, image_base64s: List[str]) -> str:
    """
    Summarizes a chunk intelligently:
    - If it has images → LLM summarizes text + visuals.
    - If text-only → returns cleaned text for direct embedding.
    """

    # Case 1️⃣: No images → return raw text directly (skip summarization)
    # if not image_base64s or len(image_base64s) == 0:
    #     cleaned_text = chunk_text.strip()
        # return cleaned_text

    # Case 2️⃣: Text + images → LLM-based multimodal summarization
    message_content = [
        {
            "type": "text",
            "text": (
                "You are an expert summarizer for document retrieval.\n"
                "Summarize the following content concisely, integrating key information "
                "from both the text and images. Retain numbers, relationships, and measurement logic.\n\n"
                f"Text:\n{chunk_text.strip()}"
            ),
        }
    ]

    for img_b64 in image_base64s:
        message_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{img_b64}"}
        })

    try:
        resp = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": message_content}],
            temperature=0.3,
        )
        summary = resp.choices[0].message.content.strip()
        return summary
    except Exception as e:
        logger.error(f" LLM summarization failed, fallback: {e}")
        return chunk_text

# ========== STEP 3: Embeddings ==========
def get_embedding_from_llm(client,text: str) -> List[float]:
    """Return OpenAI embedding vector for the summary."""
    emb = client.embeddings.create(model="text-embedding-3-small", input=[text])
    return emb.data[0].embedding

# ========== STEP 4: Store in Chroma ==========
# def store_in_chroma(
#     chroma_client: chromadb.Client,
#     collection_name: str,
#     summary: str,
#     metadata: Dict[str, Any],
#     embedding_vector: List[float] = None,
# ):
#     """
#     Upsert summary + embedding into ChromaDB.
#     If no embedding_vector is provided, Chroma will auto-generate embeddings
#     using the attached embedding_function.
#     """

    # Create (or get) a collection with auto-embedding capability
    # openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    #     api_key=os.getenv("OPENAI_API_KEY"),
    #     model_name="text-embedding-3-small"
    # )

    # collection = chroma_client.get_or_create_collection(
    #     name=collection_name,
    #     embedding_function=openai_ef
    # )

    # Use original_text as stable hash key if available
    # unique_id = _hash_chunk(metadata.get("original_text", summary))

    # doc = Document(
    #     page_content=summary,  # The searchable content used by the vector store
    #     metadata=metadata,
    # )

    # # Use provided Chroma client or create a default one
    # if client is None:
    #     logger.info("No Chroma client provided. Initializing local persistent client...")
    #     client = get_chroma_client(mode="local_persist", persist_directory=persist_directory)

    #     # Prepare embedding model
    #     embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

    #     # Initialize LangChain-Chroma interface
    #     vectorstore = Chroma(
    #         client=client,
    #         collection_name=collection_name,
    #         embedding_function=embedding_model,
    #     )
    #     # Add documents to collection
    #     vectorstore.add_documents([doc],ids = [unique_id])
    #     logger.info(" Vector store populated successfully and ready for queries.")
    # else:
    #     logger.error("chroma db client is not valied or setuped")
    # # Upsert (add or replace)
    # if embedding_vector is not None:
    #     collection.add(
    #         ids=[unique_id],
    #         documents=[summary],
    #         embeddings=[embedding_vector],
    #         metadatas=[metadata]
    #     )
    # else:
    #     # Let Chroma auto-embed using the attached embedding function
    #     collection.add(
    #         ids=[unique_id],
    #         documents=[summary],
    #         metadatas=[metadata]
    #     )


# def store_in_chroma(
#     chroma_client: chromadb.Client,
#     collection_name: str,
#     summary: str,
#     metadata: Dict[str, Any],
#     embedding_vector: List[float] = None,
# ):
#     """
#     Upsert summary + embedding into ChromaDB.
#     If no embedding_vector is provided, Chroma will auto-generate embeddings
#     using the attached embedding_function.
#     """
#     # Use original_text as stable hash key if available
#     unique_id = _hash_chunk(metadata.get("original_text", summary))

#     doc = Document(
#         page_content=summary,  # The searchable content used by the vector store
#         metadata=metadata,
#     )

#     # Use provided Chroma client or create a default one
#     if chroma_client is None:
#         logger.info("No Chroma client provided. Initializing local persistent client...")
#         chroma_client = get_chroma_client(mode="local_persist", persist_directory=persist_directory)
#     else:
#         logger.info("✅ Using provided Chroma client.")

#     # Prepare embedding model
#     embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

#     # Initialize LangChain-Chroma interface
#     vectorstore = Chroma(
#         client=chroma_client,
#         collection_name=collection_name,
#         embedding_function=embedding_model,
#     )
#     # Add documents to collection
#     vectorstore.add_documents([doc])#,ids = [unique_id]
#     logger.info(" Vector store populated successfully and ready for queries.")
    
def store_in_chroma(
    chroma_client: Optional[chromadb.Client],
    collection_name: str,
    summary: str,
    metadata: Dict[str, Any],
    embedding_vector: Optional[List[float]] = None,
    persist_directory: str = "./chroma_store"
):
    """Store or upsert content into ChromaDB."""
    unique_id = str(abs(hash(metadata.get("original_text", summary))))
    metadata["doc_id"] = unique_id

    #  Corrected logic
    if chroma_client is None:
        logger.warning(" No Chroma client provided — initializing local Chroma client.")
        chroma_client = get_chroma_client(mode="local_persist", persist_directory=persist_directory)
    else:
        logger.info(" Using existing Chroma client.")

    # Prepare embeddings
    embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma(
        client=chroma_client,
        collection_name=collection_name,
        embedding_function=embedding_model,
    )

    doc = Document(page_content=summary, metadata=metadata)
    vectorstore.add_documents([doc])
    logger.info(f"Added document to collection '{collection_name}'")

    return unique_id



# ========== STEP 5: Process a single chunk ==========
def process_chunk(
    client: OpenAI,
    chroma_client: chromadb.Client,
    chunk_text: str,
    image_dir: str,
    pdf_path: str,
    metadata: Dict[str, Any],
    collection_name: str = "project_docs"
) -> Dict[str, Any]:
    """
    Full multimodal summarization + embedding + storage pipeline for one chunk.
    
    Args:
        client: OpenAI client for LLM and embeddings
        chroma_client: ChromaDB client for storage
        chunk_text: The text content of the chunk
        image_dir: Directory where chunk images are located
        pdf_path: Path to source PDF file
        metadata: Metadata dictionary for the chunk
        collection_name: Name of ChromaDB collection
    
    Returns:
        Dictionary with summary and metadata
    """
    # Extract images and clean text
    cleaned_text, image_b64s = extract_images_and_clean_text(chunk_text, image_dir, pdf_path)
    
    # Summarize with LLM (text + images)
    summary = summarize_chunk_with_llm(client, cleaned_text, image_b64s)
    
    # Store original text in metadata
    metadata["original_text"] = cleaned_text
    metadata["images_base64"] = ','.join(image_b64s)
    
    # Generate embedding
    # embedding = get_embedding_from_llm(client, summary)
    
    # Store in ChromaDB
    store_in_chroma(chroma_client, collection_name, summary, metadata)#, embedding)
    
    return {"summary": summary, "metadata": metadata}

# ========== STEP 6: Batch processing ==========
def process_all_chunks(
    client: OpenAI,
    chroma_client: chromadb.Client,
    chunks: List[Dict[str, Any]],
    image_dir: str,
    pdf_path: str,
    collection_name: str = "project_docs"
):
    """
    Process all chunks with progress bar.
    
    Args:
        client: OpenAI client for LLM operations
        chroma_client: ChromaDB client for storage
        chunks: List of chunks [{"page_content": str, ...}]
        image_dir: Directory for extracted images
        pdf_path: Path to source PDF
        collection_name: ChromaDB collection name
    
    Returns:
        List of processing results
    """
    results = []
    for idx, chunk in enumerate(tqdm(chunks, desc="Processing chunks")):
        try:
            chunk_text = chunk.page_content
            metadata = {"source": pdf_path, "chunk_index": idx + 1}
            result = process_chunk(
                client,
                chroma_client,
                chunk_text,
                image_dir,
                pdf_path,
                metadata,
                collection_name
            )
            results.append(result)
        except Exception as e:
            logger.error(f"Failed to process chunk {idx}: {e}")
    return results

def get_chroma_client(
    mode: str = "local_duckdb",
    persist_directory: str = "./chroma_store",
    chroma_host: Optional[str] = None,
    chroma_port: Optional[int] = None,
    auth_token: Optional[str] = None,
    cloud_api_url: Optional[str] = None,
    tenant_id: Optional[str] = None,
    database: Optional[str] = None,
) -> chromadb.Client:
    """
    Initialize a Chroma client across multiple modes:
    
    Modes:
      - local_duckdb: Local persistent DuckDB+Parquet store
      - in_memory: In-memory (non-persistent)
      - client_http: Remote Chroma server (no auth)
      - client_http_auth: Remote Chroma with auth
      - cloud: Chroma Cloud managed service (requires API token + org details)
      - custom_path: Local DuckDB store at custom directory
    """

    mode = mode.lower().strip()

    # ---------------- LOCAL: DuckDB + Parquet ----------------
    if mode == "local_persist":
        logger.info(f" Connecting to local Chroma (DuckDB) at {persist_directory}")
        client = chromadb.Client(Settings(
            persist_directory=persist_directory
        ))

    # ---------------- IN-MEMORY ----------------
    elif mode == "in_memory":
        logger.info(" Connecting to in-memory Chroma (non-persistent)")
        client = chromadb.Client(Settings(
            persist_directory=None
        ))

    # ---------------- REMOTE HTTP (no auth) ----------------
    elif mode == "client_http":
        assert chroma_host and chroma_port, "Provide chroma_host and chroma_port for client_http"
        logger.info(f" Connecting to remote Chroma server at http://{chroma_host}:{chroma_port}")
        client = chromadb.HttpClient(
            host=chroma_host,
            port=chroma_port
        )

    # ---------------- REMOTE HTTP + AUTH ----------------
    elif mode == "client_http_auth":
        assert chroma_host and chroma_port and auth_token, \
            "Provide chroma_host, chroma_port, and auth_token for client_http_auth"
        logger.info(f" Connecting to remote Chroma with auth at http://{chroma_host}:{chroma_port}")
        client = chromadb.HttpClient(
            host=chroma_host,
            port=chroma_port,
            headers={"Authorization": f"Bearer {auth_token}"}
        )

    # ---------------- CLOUD (Official Managed Service) ----------------
    elif mode == "cloud":
        assert cloud_api_url and auth_token, \
            "Provide cloud_api_url and auth_token for Chroma Cloud connection"
        logger.info(f" Connecting to Chroma Cloud at {cloud_api_url}")
        client = chromadb.HttpClient(
            host=cloud_api_url,
            headers={
                "Authorization": f"Bearer {auth_token}",
                "X-Chroma-Tenant": tenant_id or "default",
                "X-Chroma-Database": database or "default"
            }
        )

    # ---------------- CUSTOM LOCAL PATH ----------------
    elif mode == "custom_path":
        assert persist_directory, "Specify persist_directory for custom_path mode"
        logger.info(f" Connecting to custom Chroma store at {persist_directory}")
        client = chromadb.Client(Settings(
            persist_directory=persist_directory
        ))

    else:
        raise ValueError(f" Unknown Chroma mode: {mode}")

    return client

# ========== MAIN PIPELINE FUNCTION ==========
def process_pdf_to_chromadb(
    pdf_path: str,
    image_dir: str = "./images",
    collection_name: str = "project_docs",
    chroma_mode: str = "local_persist",
    chroma_host: str = "localhost",
    chroma_port: int = 8000,
    auth_token: str = None,
    cloud_api_url: str = None,
    tenant_id: str = None,
    database: str = None,
):
    """
    1. Converts PDF → Markdown with images extracted
    2. Splits into Markdown chunks
    3. For each chunk:
        - Extracts image references
        - Summarizes with LLM (text + images)
        - Embeds and stores into ChromaDB
    """

    logger.info(f" Processing PDF: {pdf_path}")

    # ========== CONFIG ==========
    OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
    assert OPENAI_API_KEY, " Set OPENAI_API_KEY in your environment"

    client = OpenAI(api_key=OPENAI_API_KEY)

    os.makedirs(image_dir, exist_ok=True)

    # ---------- 1️ Extract markdown with images ----------
    md_text = pymupdf4llm.to_markdown(
        pdf_path,   
        image_path=image_dir,
        write_images=True,           # saves extracted images
        embed_images=False,          # no inline base64 (keeps Markdown clean)
        ignore_images=False,         # allow image extraction
        ignore_graphics=False,       # keep lines/boxes for tables
        detect_bg_color=True,        # better layout contrast      # where images go
        image_format="png",
        image_size_limit=0.05,       # ignore tiny icons
        dpi=200,                     # higher DPI improves table line detection
        table_strategy="lines_strict",       # most robust across document types
        force_text=True,             # ensures mixed regions are captured
        show_progress=True,
        # filename="prem",
    )

    # ---------- 2️ Split into chunks ----------
    splitter = MarkdownTextSplitter(chunk_size=2500, chunk_overlap=250)
    chunks = splitter.create_documents([md_text])
    print(f" Created {len(chunks)} chunks from PDF.")

    # ---------- 3️ Initialize Chroma client once ----------
    chroma_client = get_chroma_client(
        mode=chroma_mode,
        chroma_host=chroma_host,
        chroma_port=chroma_port,
        auth_token=auth_token,
        cloud_api_url=cloud_api_url,
        tenant_id=tenant_id,
        database=database,
    )

    # ---------- 4️ Process chunks ----------
    results = []
    for idx, chunk in enumerate(tqdm(chunks, desc="Summarizing & embedding chunks")):
        chunk_text = chunk.page_content
        metadata = {"source": os.path.basename(pdf_path), "chunk_index": idx + 1}

        # Clean + extract images
        # logger.info((chunk_text,image_dir, pdf_path))
        cleaned_text,image_b64s = extract_images_and_clean_text(chunk_text, image_dir, pdf_path)

        metadata['images_base64'] = ','.join(image_b64s)

        # Summarize (text + images)
        summary = summarize_chunk_with_llm(client,cleaned_text, image_b64s)
        metadata["original_text"] = cleaned_text


        embedding_vector = get_embedding_from_llm(client, summary)
        store_in_chroma(chroma_client, collection_name, summary, metadata, embedding_vector)


        results.append({"chunk_id": idx + 1, "summary": summary, "metadata": metadata})

    logger.info(f" Completed processing {len(results)} chunks from {pdf_path}")
    return results

def query_gpt4o_from_metadata_list(
    client: OpenAI,
    query: str,
    metadata_list: List[Dict[str, Any]],
    model: str = "gpt-4o",
    temperature: float = 0.3
) -> str:
    """
    Combine multiple metadata chunks (text + images) into a single multimodal GPT-4o request.
    Each dict should have:
        - 'original_text': str
        - 'images_base64': JSON string or list of base64 images
    """

    message_content = []

    for i, meta in enumerate(metadata_list, start=1):
        # --- Add text context ---
        text = meta.get("original_text", "").strip()
        if text:
            message_content.append({
                "type": "text",
                "text": f" **Chunk {i}:**\n{text}"  # trim long chunks
            })

        # --- Add image context ---
        images_b64 = []
        images_meta = meta.get("images_base64", "")

        if isinstance(images_meta, str) and images_meta:
            try:
                parsed = json.loads(images_meta)
                if isinstance(parsed, dict) and "images" in parsed:
                    images_b64.extend(parsed["images"])
                elif isinstance(parsed, list):
                    images_b64.extend(parsed)
                else:
                    # fallback if comma-separated
                    images_b64.extend([x.strip() for x in images_meta.split(",") if x.strip()])
            except Exception:
                images_b64.extend([x.strip() for x in images_meta.split(",") if x.strip()])
        elif isinstance(images_meta, list):
            images_b64.extend(images_meta)

        for img_b64 in images_b64:
            if not img_b64:
                continue
            message_content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{img_b64}"}
            })

    # --- Add user query at the end ---
    message_content.append({
        "type": "text",
        "text": (
            f" **User Query:** {query}\n\n"
            "Use the above text and images to answer comprehensively."
        ),
    })

    logger.info(len(message_content))

    # --- Send to GPT-4o ---
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": message_content}],
            temperature=temperature,
        )
        answer = response.choices[0].message.content.strip()
    except Exception as e:
        logger.info(f" GPT-4o query failed: {e}")
        answer = "LLM query failed."

    return answer

def convert_to_json(text: str) -> Optional[Dict[str, Any]]:
    """
    Extract JSON block from text and parse it.

    Args:
        text: The text containing a JSON block.

    Returns:
        A dictionary representation of the JSON block, or None if parsing fails.
    """
    code_block = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if code_block:
        json_text = code_block.group(1).strip()
        try:
            return json.loads(json_text)
        except json.JSONDecodeError:
            return None
    return None

def get_k_retrieval_docs(
    chroma_client,
    collection_name: str,
    openai_client: OpenAI,
    query: str,
    k: int = 10
) -> Dict[str, Any]:
    """
    Retrieve top-k documents from a Chroma collection given a natural-language query.

    Args:
        chroma_client: Active Chroma client
        collection_name: Name of collection
        openai_client: OpenAI client for embedding generation
        query: User search query
        k: Number of documents to retrieve

    Returns:
        dict: Chroma query results with ids, metadatas, distances, etc.
    """

    # --- 1️⃣ Get or create collection ---
    collection = chroma_client.get_or_create_collection(name=collection_name)

    # --- 2️⃣ Create query embedding ---
    query_vector = get_embedding_from_llm(openai_client, query)
    if not query_vector:
        logger.info(" No embedding generated; returning empty results.")
        return {}

    # --- 3️⃣ Query Chroma ---
    try:
        results = collection.query(
            query_embeddings=[query_vector],
            n_results=k
        )
        logger.info(f" Retrieved {len(results.get('ids', [[]])[0])} documents from '{collection_name}'.")
        return results
    except Exception as e:
        logger.error(f" Retrieval failed: {e}")
        return {}
    
# cost_results = process_pdf_to_chromadb(
#     pdf_path = "data/Sample files for extraction/Construction planning and costing.pdf",
#     collection_name = "cost_planning",
#     image_dir = "./images",
#     chroma_mode = "client_http",
#     chroma_host = "localhost",
#     chroma_port = 8000
# )