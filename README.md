# Proplen AI Assignments - Construction Document Processing Pipeline

A sophisticated Python-based pipeline for extracting, processing, and structuring data from construction-related PDF documents using advanced LLM (Large Language Model) technologies and vector databases.

## 🎯 Project Overview

This project automates the extraction of critical information from complex construction documents, including:

- **Construction Cost Planning**: Extract cost items, quantities, unit prices, and total costs from construction planning documents
- **URA Regulatory Rules**: Parse and structure Urban Redevelopment Authority (URA) circular regulations and guidelines
- **Project Scheduling**: Extract project task information and timeline data
- **Process Flow Analysis**: Process and analyze construction approval flow charts and process diagrams

## 🏗️ Project Architecture

```plaintext
proplen_ai_assignments/
├── data/                                    # Data directory
│   ├── Sample files for extraction/        # Input PDF documents
│   │   ├── construction approvals -long process chart.pdf
│   │   ├── Construction planning and costing.pdf
│   │   ├── Founding Data_Engineer_Technical Challenge.docx
│   │   ├── Project schedule document.pdf
│   │   └── URA-Circular on GFA area definition.pdf
│   └── output/                             # Generated outputs
│       ├── files/                          # SQL files
│       │   ├── insert_cost_construction_table20251111.sql
│       │   ├── insert_project_task_table20251111.sql
│       │   └── insert_Ura_rules20251111.sql
│       └── images/                         # Extracted images from PDFs
├── src/
│   └── utils/                              # Utility modules
│       ├── loguru_logging.py              # Logging configuration
│       ├── parsing_with_pymupdf_and_llm.py # PyMuPDF-based parsing
│       ├── parsing_with_unstructed_llm.py  # Unstructured library parsing
│       └── pure_table.py                   # Table extraction utilities
├── main.py                                 # Primary Prefect flow orchestration
├── my_pipeline_pipeline.py                 # Alternative DLT pipeline
├── Dockerfile                              # Docker containerization
├── docker-compose.yaml                     # Docker Compose configuration
├── pyproject.toml                          # Project dependencies
├── imp_commands.sh                         # Important command reference
└── README.md                               # This file
```

## 🚀 Key Features

### 1. **Multi-Modal PDF Processing**

- **Text Extraction**: Using PyMuPDF and Unstructured library
- **Image Extraction**: Automatically extract and base64-encode images from PDFs
- **Table Parsing**: Extract structured tables from construction documents
- **OCR Support**: Tesseract integration for scanned documents

### 2. **LLM-Powered Data Extraction**

- **Cost Extraction**: GPT-4o powered cost item identification and structuring
- **Regulatory Parsing**: Automated extraction of URA rules and regulatory guidelines
- **Intelligent Summarization**: Combine text and visual information for comprehensive understanding

### 3. **Vector Database Integration**

- **ChromaDB**: Persistent vector storage for semantic search
- **Embeddings**: Support for multiple embedding models (OpenAI's text-embedding-3-small)
- **Retrieval Augmented Generation (RAG)**: Context-aware LLM responses

### 4. **Data Persistence**

- **PostgreSQL**: Store structured extracted data
- **SQL Generation**: Automatic SQL file generation for data import
- **Data Validation**: Pandas-based data transformation and validation

### 5. **Orchestration & Logging**

- **Prefect Workflows**: Task-based flow orchestration with retry mechanisms
- **Loguru**: Comprehensive logging with file rotation and console output
- **Error Handling**: Robust error handling with detailed logging

## 📋 Dependencies

Key technologies and libraries:

### PDF Processing

- `pymupdf` (4.1.1): PyMuPDF for fast PDF processing
- `pymupdf4llm`: LLM-optimized PDF markdown extraction
- `pdfplumber`: Table-aware PDF parsing
- `unstructured`: Document parsing framework
- `pdf2image`: Convert PDF pages to images

### LLM & Embeddings

- `openai`: GPT-4o API integration
- `langchain`: LLM orchestration and chains
- `langchain-chroma`: ChromaDB integration
- `sentence-transformers`: Embedding models
- `tiktoken`: Token counting for OpenAI models

### Vector Database & Search

- `chromadb`: Vector database for semantic search
- `langchain-openai`: OpenAI embeddings integration
- `langchain-huggingface`: HuggingFace embeddings support

### Data & Storage

- `pandas`: Data manipulation and transformation
- `sqlalchemy`: ORM and SQL toolkit
- `psycopg2`: PostgreSQL adapter
- `dlt`: Data loading framework

### Workflow Orchestration

- `prefect`: Workflow orchestration and task management

### Utilities

- `loguru`: Advanced logging
- `python-dotenv`: Environment variable management
- `requests`: HTTP client
- `pillow`: Image processing
- `opencv-python`: Computer vision operations

### Testing

- `pytest`: Testing framework
- `pytest-django`: Django testing utilities

## ⚙️ Installation & Setup

### Prerequisites

- Python 3.11+
- PostgreSQL 12+
- Tesseract OCR (for scanned PDFs)
- OpenAI API key

### Step 1: Install System Dependencies

```bash
# macOS
brew install tesseract ghostscript poppler

# Ubuntu/Debian
sudo apt-get install tesseract-ocr ghostscript poppler-utils

# CentOS/RHEL
sudo yum install tesseract ghostscript poppler-utils
```

### Step 2: Clone and Setup Python Environment

```bash
# Clone repository
git clone <repository-url>
cd proplen_ai_assignments

# Create virtual environment (optional, but recommended)
python3.11 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies using uv (recommended)
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync

# Or use pip
pip install -r requirements.txt
```

### Step 3: Environment Configuration

Create a `.env` file in the project root:

```bash
# OpenAI Configuration
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=gpt-4o
OPENAI_EMBEDDING_MODEL=text-embedding-3-small

# PostgreSQL Configuration
PGHOST=localhost
PGPORT=5432
PGUSER=postgres
PGPASSWORD=your_password
PGDATABASE=construction_db

# ChromaDB Configuration
CHROMA_MODE=local_persist
CHROMA_PERSIST_DIR=./chroma_store
CHROMA_HOST=localhost
CHROMA_PORT=8000

# Path Configuration
INPUT_PDF_DIR=./data/Sample files for extraction
OUTPUT_DIR=./data/output

# Logging
LOG_DIR=./logs
LOG_LEVEL=INFO
```

### Step 4: Database Setup

```bash
# Create PostgreSQL database
createdb construction_db

# Or via psql
psql -U postgres
CREATE DATABASE construction_db;
```

## 🔄 End-to-End Workflow Architecture

### Text-Based PDF Processing Pipeline

```text
┌─────────────────────────────────────────────────────────────────────┐
│ TEXT-BASED PDF PROCESSING (Unstructured + PyMuPDF4LLM)              │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  Step 1: PDF PARTITION (Unstructured Library)                      │
│  ├─ Input: PDF file path                                           │
│  ├─ Strategy: hi_res (high-resolution extraction)                  │
│  ├─ Features: Table structure inference, image extraction (base64) │
│  ├─ OCR: Enabled for scanned documents                             │
│  └─ Output: List[Element] with metadata                            │
│                                                                     │
│  Step 2: SEMANTIC CHUNKING (by Title)                              │
│  ├─ Group elements under document headings                         │
│  ├─ Max 2000 chars per chunk (≈700-800 tokens)                     │
│  ├─ Merge tiny sections (<200 chars)                               │
│  └─ Output: List[CompositeElement] with semantic boundaries        │
│                                                                     │
│  Step 3: CONTENT SEPARATION                                        │
│  ├─ Extract: Text body, Tables (HTML), Images (Base64)             │
│  ├─ Preserve: Metadata from original elements                      │
│  ├─ Categorize: Content type flags (text, table, image)            │
│  └─ Output: {text, tables[], images[], types[]}                    │
│                                                                     │
│  Step 4: SUMMARIZATION (GPT-4o Multimodal)                         │
│  ├─ Send: Text + image URIs to OpenAI                              │
│  ├─ Model: gpt-4o with temperature=0.3                             │
│  ├─ Focus: Preserve numbers, relationships, logic                  │
│  └─ Output: Optimized summary for embedding                        │
│                                                                     │
│  Step 5: EMBEDDING GENERATION                                      │
│  ├─ Model: text-embedding-3-small (1536 dimensions)                │
│  ├─ Input: Summarized text                                         │
│  ├─ Normalization: Vector length normalization                     │
│  └─ Output: Float[1536] embedding vector                           │
│                                                                     │
│  Step 6: VECTOR STORAGE (ChromaDB)                                 │
│  ├─ Collection: Project-specific (e.g., "ura_circular")            │
│  ├─ Store: Document ID, summary, embedding, metadata               │
│  ├─ Indexing: Automatic HNSW index creation                        │
│  └─ Output: Searchable vector database                             │
│                                                                     │
│  Step 7: RETRIEVAL (Semantic Search)                               │
│  ├─ Query: Natural language question                               │
│  ├─ Embedding: Same model as above for consistency                 │
│  ├─ Search: Cosine similarity in vector space                      │
│  └─ Output: Top-K most relevant documents                          │
│                                                                     │
│  Step 8: LLM RESPONSE GENERATION                                   │
│  ├─ Context: Retrieved documents + original query                  │
│  ├─ Model: gpt-4o with system role                                 │
│  ├─ Temperature: 0.3 for consistency                               │
│  └─ Output: Structured answer (JSON/text)                          │
│                                                                     │
│  Step 9: DATABASE PERSISTENCE                                      │
│  ├─ Convert: LLM JSON response to DataFrame                        │
│  ├─ Validate: Schema matching, type conversion                     │
│  ├─ Insert: PostgreSQL table creation/upsert                       │
│  └─ Output: Persistent structured data                             │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### Image-Based PDF Processing Pipeline

```text
┌─────────────────────────────────────────────────────────────────────┐
│ IMAGE-BASED PDF PROCESSING (Flow Charts, Diagrams)                  │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  Step 1: IMAGE EXTRACTION                                          │
│  ├─ PDF → Images (png, jpg, gif)                                   │
│  ├─ Preserve: Page number, coordinates, resolution                 │
│  └─ Output: Image file list with metadata                          │
│                                                                     │
│  Step 2: BASE64 ENCODING                                           │
│  ├─ Read: Binary image data                                        │
│  ├─ Encode: ASCII-safe base64 format                               │
│  ├─ Metadata: Attach page info, source PDF                         │
│  └─ Output: {image_b64: str, metadata: dict}                       │
│                                                                     │
│  Step 3: VISUAL ANALYSIS (GPT-4o Vision)                           │
│  ├─ Send: Base64 image + analysis prompt                           │
│  ├─ Model: gpt-4o with vision capability                           │
│  ├─ Analyze: Flow structures, decision points, stages              │
│  └─ Output: Detailed visual description                            │
│                                                                     │
│  Step 4: HYBRID SUMMARIZATION                                      │
│  ├─ Combine: Visual analysis + any accompanying text               │
│  ├─ Create: Unified summary for search context                     │
│  └─ Output: Search-optimized description                           │
│                                                                     │
│  Step 5: EMBEDDING FOR VISUAL SIMILARITY                           │
│  ├─ Model: text-embedding-3-small (same as text)                   │
│  ├─ Input: Visual summary/description                              │
│  ├─ Purpose: Enable semantic image search                          │
│  └─ Output: Float[1536] for visual similarity                      │
│                                                                     │
│  Step 6: CHROMADB STORAGE WITH IMAGES                              │
│  ├─ Store: Base64 image in metadata                                │
│  ├─ Index: Text summary with image embedding                       │
│  ├─ Link: Summary ↔ Original image ↔ Metadata                      │
│  └─ Output: Searchable image + context database                    │
│                                                                     │
│  Step 7: VISUAL SIMILARITY SEARCH                                  │
│  ├─ Query: "Show me multi-stage approval processes"                │
│  ├─ Retrieve: Top-K visually/semantically similar images           │
│  ├─ Metadata: Page numbers, confidence scores                      │
│  └─ Output: Ranked image results                                   │
│                                                                     │
│  Step 8: VISUAL CONTEXT GENERATION                                 │
│  ├─ Send: Retrieved image + query to GPT-4o                        │
│  ├─ Analyze: Relevance, answer generation                          │
│  ├─ Extract: Specific flow paths, decision criteria                │
│  └─ Output: Image-informed answer                                  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### Table Extraction Pipeline

```text
┌─────────────────────────────────────────────────────────────────────┐
│ TABLE EXTRACTION & STRUCTURED DATA PIPELINE                          │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  Step 1: TABLE DETECTION (Camelot)                                 │
│  ├─ Flavor: Hybrid (lattice + stream)                              │
│  ├─ Features: Merged cell detection, background processing         │
│  ├─ Backend: Ghostscript for rendering                             │
│  └─ Output: List[Camelot Table]                                    │
│                                                                     │
│  Step 2: DATAFRAME CONVERSION                                      │
│  ├─ Extract: .df property from each table                          │
│  ├─ Detect: Header row (typically row 1)                           │
│  ├─ Clean: Remove empty rows, reset index                          │
│  └─ Output: List[pd.DataFrame]                                     │
│                                                                     │
│  Step 3: COLUMN STANDARDIZATION                                    │
│  ├─ Handle: Merged cell splitting (ID\nTask Name → 2 cols)         │
│  ├─ Select: Relevant columns only                                  │
│  ├─ Rename: Standardize column names                               │
│  └─ Output: Aligned DataFrames                                     │
│                                                                     │
│  Step 4: ROW-LEVEL PARSING                                         │
│  ├─ Validate: Required fields present                              │
│  ├─ Parse: Type conversion (int, date, float)                      │
│  ├─ Date: Handle multiple formats (Wed 1/11/06 → YYYY-MM-DD)       │
│  ├─ Filter: Drop invalid/incomplete rows                           │
│  └─ Output: {task_id, task_name, duration_days, start_date, ...}  │
│                                                                     │
│  Step 5: CONCATENATION                                             │
│  ├─ Combine: All cleaned DataFrames vertically                     │
│  ├─ Reset: Index after concatenation                               │
│  ├─ Verify: No duplicates, data integrity                          │
│  └─ Output: Single consolidated DataFrame                          │
│                                                                     │
│  Step 6: DATABASE SCHEMA MAPPING                                   │
│  ├─ Define: PostgreSQL table structure                             │
│  ├─ Type: INTEGER, VARCHAR, DATE, DECIMAL                          │
│  ├─ Constraints: PRIMARY KEY, NOT NULL, defaults                   │
│  └─ Output: DDL statements                                         │
│                                                                     │
│  Step 7: DATA PERSISTENCE                                          │
│  ├─ Connect: SQLAlchemy connection to PostgreSQL                   │
│  ├─ Create: Table if not exists                                    │
│  ├─ Insert: Use df.to_sql() with replace/append mode               │
│  ├─ Commit: Transaction completion                                 │
│  └─ Output: Data in PostgreSQL                                     │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

## 🔀 System Flow Overview & Architecture

### Master Control Flow (Prefect Orchestration)

```text
                    ┌─────────────────────────────┐
                    │   PIPELINE INITIALIZATION   │
                    │  (Load ENV variables)       │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │  process_all_pdfs()        │
                    │  (Prefect Flow)            │
                    └──────────────┬──────────────┘
                                   │
                  ┌────────────────┼────────────────┐
                  │                │                │
         ┌────────▼────────┐  ┌────▼─────────┐  ┌──▼──────────────┐
         │  PDF 1: Tables  │  │ PDF 2: Text  │  │ PDF 3: Images   │
         │ (Schedule)      │  │  (Costs)     │  │ (Flow Charts)   │
         └────────┬────────┘  └────┬─────────┘  └──┬──────────────┘
                  │                │               │
        ┌─────────▼─────────┐  ┌───▼───────────┐ ┌─▼──────────────┐
        │ check_if_pdf      │  │ check_if_pdf  │ │ check_if_pdf   │
        │ _exists()         │  │ _exists()     │ │ _exists()      │
        │ ✓ File OK?        │  │ ✓ File OK?    │ │ ✓ File OK?     │
        └────────┬──────────┘  └───┬───────────┘ └─┬──────────────┘
                 │                 │               │
                 YES               YES             YES
                 │                 │               │
        ┌────────▼─────────┐  ┌───▼───────────┐ ┌─▼──────────────┐
        │process_pdf_table │  │process_pdf_   │ │process_pdf_    │
        │()                │  │text()         │ │image()         │
        │ • Extract tables │  │ • Partition   │ │ • Extract imgs │
        │ • Camelot parsing│  │ • Chunk text  │ │ • Base64 encode│
        │ • DataFrame conv │  │ • Summarize   │ │ • Vision analysis
        │ • SQL generation │  │ • Embed       │ │ • ChromaDB store
        └────────┬──────────┘  └───┬───────────┘ └─┬──────────────┘
                 │                 │               │
        ┌────────▼─────────┐  ┌───▼───────────┐ ┌─▼──────────────┐
        │save_to_postgres  │  │get_k_retrieval│ │save_to_postgres│
        │()                │  │_docs_vectordb │ │()              │
        │ • SQL INSERT     │  │()             │ │ • SQL INSERT   │
        │ • project_tasks  │  │ • Vector search
        │ • table created  │  │ • Cosine sim  │
        └────────┬──────────┘  └───┬───────────┘ └─┬──────────────┘
                 │                 │               │
                 │        ┌────────▼───────────┐   │
                 │        │ get_llm_response() │   │
                 │        │ • GPT-4o analysis  │   │
                 │        │ • JSON parsing     │   │
                 │        │ • Validate schema  │   │
                 │        └────────┬───────────┘   │
                 │                 │               │
                 │        ┌────────▼───────────┐   │
                 │        │save_to_postgres()  │   │
                 │        │ • DataFrame insert │   │
                 │        │ • construction_    │   │
                 │        │   costs table      │   │
                 │        └────────┬───────────┘   │
                 │                 │               │
                 └────────┬────────┬───────────────┘
                          │        │
                          └───┬────┘
                              │
                    ┌─────────▼─────────┐
                    │   COMPLETION      │
                    │ All PDFs processed│
                    └───────────────────┘
```

### Detailed Text Explanation: System Control Flow

#### Phase 1: Initialization

The pipeline begins by loading environment variables from the `.env` file. These configurations include OpenAI API credentials, PostgreSQL connection strings, ChromaDB settings, and file paths. The Prefect flow instance (`process_all_pdfs()`) is defined as the orchestration entry point that manages all downstream tasks.

#### Phase 2: PDF Validation

Before processing any PDF, the system calls `check_if_pdf_exists()` task which:

- Verifies the file exists on the filesystem
- Checks if the file is readable (appropriate permissions)
- Logs file size in kilobytes for monitoring
- Returns boolean status to determine if processing should continue
- Implements retry logic (up to 2 retries with 10-second delays) to handle transient file access issues

#### Phase 3: Parallel Processing Branch

The system maintains three independent processing paths (table, text, image) that can run in parallel or sequentially based on Prefect's task scheduler:

##### Branch A - Table Processing (Project Schedule)

1. `process_pdf_table()` extracts structured data using Camelot library
2. Converts PDF tables to Pandas DataFrames
3. Cleans column headers and handles merged cells
4. Parses individual rows with type validation
5. `save_to_postgres()` persists data to `project_tasks` table

##### Branch B - Text Processing (Cost Data & URA Rules)

1. `process_pdf_text()` partitions PDF using Unstructured library
2. Creates semantic chunks based on document titles
3. Separates text, tables, and images from each chunk
4. `get_k_retrieval_docs_vectordb()` performs semantic similarity search on query
5. `get_llm_response()` sends retrieved context to GPT-4o for structured extraction
6. `save_to_postgres()` inserts JSON-parsed results into PostgreSQL

##### Branch C - Image Processing (Flow Charts)

1. `process_pdf_image()` extracts images and encodes as base64
2. Sends images to ChromaDB with metadata
3. System is ready for visual similarity queries
4. Results are stored with cross-references to source documents

#### Phase 4: Data Persistence & Completion

All three branches eventually converge at the database persistence layer where:

- DataFrames are validated for schema compliance
- SQL INSERT/UPSERT statements are executed
- Transactions are committed with error handling
- Pipeline completion is logged with success metrics

---

### Data Processing Flow: Text Pipeline Deep Dive

```text
INPUT PDF FILE
│
├─────────────────────────────────────────┐
│  PARTITION_DOCUMENT()                   │
│  (Unstructured Library)                 │
├─────────────────────────────────────────┤
│ 1. Read PDF file                        │
│ 2. Strategy: hi_res extraction          │
│ 3. Infer table structure → HTML         │
│ 4. Extract images → base64              │
│ 5. Apply OCR for scanned pages          │
│ 6. Detect language: English             │
│ 7. Generate metadata for each element   │
└──────────────┬──────────────────────────┘
               │
        List[Element] with:
        • Type: Text, Table, Image
        • Text content
        • Metadata
        • Original coordinates
               │
┌──────────────▼──────────────────────────┐
│  CREATE_CHUNKS_BY_TITLE()               │
├─────────────────────────────────────────┤
│ 1. Group elements under headings        │
│ 2. Max 2000 chars per chunk             │
│ 3. Split before cutoff (1800 chars)     │
│ 4. Merge tiny sections (<200 chars)     │
│ 5. Preserve semantic boundaries         │
│ 6. Generate chunk IDs                   │
└──────────────┬──────────────────────────┘
               │
        List[CompositeElement]:
        • Hierarchical chunks
        • Preserve structure
        • ~700-800 tokens each
               │
┌──────────────▼──────────────────────────┐
│  SEPARATE_CONTENT_TYPES()               │
├─────────────────────────────────────────┤
│ For each CompositeElement:              │
│ 1. Extract .text property               │
│ 2. Find nested Table elements           │
│   → Retrieve HTML representation        │
│ 3. Find nested Image elements           │
│   → Retrieve base64 payload              │
│ 4. Create content type flags            │
│ 5. Build metadata dictionary            │
└──────────────┬──────────────────────────┘
               │
        Dict[str, Any]:
        {
          "text": "...",
          "tables": ["<table>...</table>"],
          "images": ["base64..."],
          "types": ["text", "table", "image"]
        }
               │
┌──────────────▼──────────────────────────┐
│  SUMMARIZE_CHUNK_WITH_LLM()             │
├─────────────────────────────────────────┤
│ 1. Format message with text content     │
│ 2. Append image URIs (data:image/...)   │
│ 3. Send to OpenAI: gpt-4o               │
│ 4. Temperature: 0.3 (deterministic)     │
│ 5. Request concise summary              │
│ 6. Extract from response.choices[0]     │
│ 7. Handle API errors gracefully         │
└──────────────┬──────────────────────────┘
               │
        Summarized text:
        • Preserves numbers
        • Maintains relationships
        • Combines text + visual info
        • ~200-400 tokens
               │
┌──────────────▼──────────────────────────┐
│  GET_EMBEDDING_FROM_LLM()               │
├─────────────────────────────────────────┤
│ 1. Call OpenAI embeddings API           │
│ 2. Model: text-embedding-3-small        │
│ 3. Input: Summarized text               │
│ 4. Normalize: L2 norm                   │
│ 5. Extract vector from response         │
│ 6. Shape: Float[1536]                   │
└──────────────┬──────────────────────────┘
               │
        Vector representation:
        • 1536-dimensional embedding
        • Ready for similarity search
        • Normalized to unit sphere
               │
┌──────────────▼──────────────────────────┐
│  STORE_IN_CHROMA()                      │
├─────────────────────────────────────────┤
│ 1. Get or create collection              │
│ 2. Name: project-specific                │
│ 3. Generate unique hash ID               │
│ 4. Upsert (add or replace) operation    │
│ 5. Store: ID, document, embedding       │
│ 6. Store: metadata (source, page, etc.) │
│ 7. Create HNSW index                    │
└──────────────┬──────────────────────────┘
               │
        ChromaDB collection:
        • Searchable vectors
        • Original summaries
        • Full metadata
        • Ready for RAG
               │
┌──────────────▼──────────────────────────┐
│  SEMANTIC SEARCH (Query Time)           │
├─────────────────────────────────────────┤
│ INPUT: Natural language question        │
│                                         │
│ 1. Embed query: same model              │
│ 2. Cosine similarity search             │
│ 3. k-nearest neighbor (k=20-30)         │
│ 4. Return Top-K results                 │
│ 5. Include similarity scores            │
│ 6. Retrieve original metadata           │
└──────────────┬──────────────────────────┘
               │
        Retrieved documents:
        • Most relevant chunks
        • Similarity scores
        • Metadata (page, source)
               │
┌──────────────▼──────────────────────────┐
│  GET_LLM_RESPONSE()                     │
├─────────────────────────────────────────┤
│ 1. Format prompt with retrieved docs    │
│ 2. Add original user question           │
│ 3. Send to GPT-4o                       │
│ 4. System role: "Expert analyzer"       │
│ 5. Temperature: 0.1 (very consistent)   │
│ 6. Request JSON-formatted answer        │
│ 7. Parse and validate response          │
└──────────────┬──────────────────────────┘
               │
        Structured output:
        • JSON with extracted fields
        • Validated against schema
        • Ready for database insert
               │
┌──────────────▼──────────────────────────┐
│  SAVE_TO_POSTGRES()                     │
├─────────────────────────────────────────┤
│ 1. Convert JSON → Python dict           │
│ 2. Create DataFrame from list of dicts  │
│ 3. Validate column types                │
│ 4. Create SQLAlchemy engine             │
│ 5. Execute df.to_sql():                 │
│    • if_exists="append"                 │
│ 6. Commit transaction                   │
│ 7. Log success with row count           │
└──────────────┬──────────────────────────┘
               │
    Persistent PostgreSQL database:
    • Data available for analysis
    • Indexed for query performance
    • Audit trail with timestamps
               │
            ✓ COMPLETE
```

### Data Processing Flow: Table Pipeline Deep Dive

```text
INPUT: PDF FILE PATH
│
├─────────────────────────────────────────┐
│  GET_TABLES_FROM_PDF()                  │
│  (Camelot Library)                      │
├─────────────────────────────────────────┤
│ 1. Initialize Camelot reader            │
│ 2. Flavor: hybrid                       │
│ 3. Pages: all                           │
│ 4. Process background: True             │
│ 5. Backend: ghostscript                 │
│ 6. Detect tables using dual methods:    │
│    a) Lattice: grid lines               │
│    b) Stream: spacing-based             │
│ 7. Handle merged cells detection        │
│ 8. Return list of table objects         │
└──────────────┬──────────────────────────┘
               │
        List[Camelot.Table]:
        • Multiple tables extracted
        • Raw table objects
        • .df property contains DataFrame
               │
┌──────────────▼──────────────────────────┐
│  EXTRACT_SCHEDULE_DATA()                │
├─────────────────────────────────────────┤
│ For each table in list:                 │
│                                         │
│ 1. Extract .df (DataFrame)              │
│ 2. Skip if empty                        │
│ 3. Detect header row (row 1)            │
│ 4. Set new column names                 │
│ 5. Drop original header row             │
│ 6. Handle merged cells:                 │
│    "ID\nTask Name" → split into 2 cols  │
│ 7. Select relevant columns              │
│ 8. Apply parse_row() to each row        │
│ 9. Concatenate all DataFrames           │
│ 10. Reset index, drop NaN rows          │
└──────────────┬──────────────────────────┘
               │
        Cleaned DataFrame:
        Columns: task_id, task_name,
        duration_days, start_date, finish_date
               │
┌──────────────▼──────────────────────────┐
│  PARSE_ROW()                            │
│  (Row-Level Validation)                 │
├─────────────────────────────────────────┤
│ For each row:                           │
│                                         │
│ 1. Extract task_id:                     │
│    • Convert to string, strip whitespace│
│    • Validate is numeric                │
│    • Convert to integer                 │
│                                         │
│ 2. Extract duration:                    │
│    • Parse duration_str (e.g., "30 days")
│    • Extract numeric part               │
│    • Convert to int (days)              │
│                                         │
│ 3. Parse dates (PARSE_DATE):            │
│    a) Handle format: "Wed 1/11/06"      │
│    b) Split on space if present         │
│    c) Try datetime.strptime()           │
│    d) Format: "%m/%d/%y"                │
│    e) Return datetime.date object       │
│    f) Return None on failure            │
│                                         │
│ 4. Extract task_name:                   │
│    • Convert to string, strip whitespace│
│    • Validate not empty                 │
│                                         │
│ 5. Validate all required fields present:│
│    • Drop row if ANY field is None      │
│                                         │
│ 6. Return structured dict or None       │
└──────────────┬──────────────────────────┘
               │
        Dict[str, Any]:
        {
          "task_id": 101,
          "task_name": "Site Prep",
          "duration_days": 30,
          "start_date": date(2006, 1, 11),
          "finish_date": date(2006, 2, 10)
        }
               │
┌──────────────▼──────────────────────────┐
│  DATAFRAME ASSEMBLY                     │
├─────────────────────────────────────────┤
│ 1. Filter out None values (invalid rows)│
│ 2. Convert list of dicts → DataFrame    │
│ 3. Validate all columns present         │
│ 4. Check data types:                    │
│    • task_id: int64                     │
│    • task_name: object (string)         │
│    • duration_days: int64               │
│    • start_date: datetime64[ns]         │
│    • finish_date: datetime64[ns]        │
│ 5. Verify no duplicate task_ids         │
│ 6. Sort by task_id (optional)           │
└──────────────┬──────────────────────────┘
               │
        Final DataFrame:
        • Cleaned and validated
        • Ready for database insertion
        • Rows: varies by PDF
               │
┌──────────────▼──────────────────────────┐
│  SAVE_TO_SQL()                          │
├─────────────────────────────────────────┤
│ 1. Create SQLAlchemy engine             │
│    postgresql+psycopg2://user:pass@...  │
│                                         │
│ 2. Execute df.to_sql():                 │
│    • Table name: "project_tasks"        │
│    • if_exists="replace"                │
│    • index=False (don't save index)     │
│    • dtype specification:               │
│      - task_id: INTEGER PRIMARY KEY     │
│      - task_name: VARCHAR(255)          │
│      - duration_days: INTEGER           │
│      - start_date: DATE                 │
│      - finish_date: DATE                │
│                                         │
│ 3. SQLAlchemy auto-creates table if:    │
│    • Schema matches DataFrame           │
│    • Proper type mapping                │
│                                         │
│ 4. Insert rows one by one (batch mode) │
│                                         │
│ 5. Commit transaction                   │
│                                         │
│ 6. Log success: "X rows inserted"       │
└──────────────┬──────────────────────────┘
               │
    PostgreSQL project_tasks table:
    • Structured, queryable data
    • Indexed by task_id (PK)
    • Temporal range queries possible
    • Ready for Gantt charts, reports
               │
            ✓ COMPLETE
```

## 🔄 Usage

```bash
# Run the Prefect orchestrated pipeline
python main.py

# Or with Prefect UI
prefect server start
python main.py
```

### Using Docker

```bash
# Build Docker image
docker build -t proplen-ai .

# Run with Docker Compose
docker-compose up

# Or run standalone
docker run --env-file .env -v $(pwd):/app proplen-ai python main.py
```

### Processing Specific Documents

The `main.py` contains commented examples for processing different document types:

```python
# Process project schedule (table extraction)
pdf_1 = "data/Sample files for extraction/Project schedule document.pdf"
process_pdf_table(pdf_1, table_name="project_task", ENV=ENV)

# Process construction costs (text extraction with LLM)
pdf_2 = "data/Sample files for extraction/Construction planning and costing.pdf"
process_pdf_text(pdf_2, ENV=ENV, collection_name="con_cost_planning")

# Process URA regulations (regulatory extraction)
pdf_3 = "data/Sample files for extraction/URA-Circular on GFA area definition.pdf"
process_pdf_text(pdf_3, ENV=ENV, collection_name="ura_circular")

# Process flow charts (image-based extraction)
pdf_4 = "data/Sample files for extraction/construction approvals -long process chart.pdf"
process_pdf_image(pdf_4, image_save_dir="./images", collection_name="flow_chart", ENV=ENV)
```

## 📊 Core Modules

### `main.py` - Primary Orchestration

Defines the Prefect flow that coordinates the entire pipeline with enterprise-grade task management:

- **PDF validation** and existence checks with file size verification
- **Task execution** with configurable retry mechanisms (up to 2 retries with 10-second delays)
- **Data retrieval** from vector database using semantic search
- **LLM response generation** with GPT-4o powered intelligent analysis
- **Database persistence** with automatic schema creation

**Key Tasks:**

- `check_if_pdf_exists()`: Validates PDF availability and readability. Performs file existence checks, access permission validation, and logs file size in KB. Returns boolean indicating whether PDF is ready for processing.

- `process_pdf_table()`: Extracts structured tabular data from PDFs using Camelot library. Converts extracted tables to DataFrames, applies data cleaning and parsing logic, generates SQL INSERT statements, and persists results to PostgreSQL. Ideal for schedule documents and cost tables.

- `process_pdf_image()`: Processes image-heavy PDFs containing flow charts, diagrams, and scanned documents. Extracts images as base64-encoded strings, sends them to ChromaDB with metadata, and enables visual similarity search. Perfect for construction approval flow charts.

- `process_pdf_text()`: Extracts text-based PDF content using PyMuPDF4LLM with markdown formatting. Chunks content by title for semantic coherence, combines text with extracted images, generates LLM summaries, creates embeddings using text-embedding-3-small, and stores in ChromaDB for RAG-based retrieval.

- `get_k_retrieval_docs_vectordb()`: Performs semantic similarity search in ChromaDB using natural language queries. Retrieves top-K relevant documents using either OpenAI embeddings (for image-based) or LangChain's Chroma integration (for text-based). Supports dynamic k-parameter for flexible result sizing.

- `get_llm_response()`: Generates intelligent responses by combining retrieved context with GPT-4o. For image-based docs: uses visual analysis with metadata. For text-based docs: employs LLM chains for answer generation. Leverages retrieved documents as context window to ensure accuracy and relevance.

- `save_to_postgres()`: Persists LLM-generated structured data to PostgreSQL. Converts JSON responses to DataFrames, validates schema, executes INSERT/UPSERT operations, and maintains data integrity with connection pooling and error handling.

### `src/utils/parsing_with_pymupdf_and_llm.py`

Handles advanced PDF parsing with PyMuPDF4LLM for optimal text-to-markdown conversion:

- Extract markdown-formatted text from PDFs with structure preservation (headings, lists, tables)
- Extract and encode images as base64 with robust path resolution (handles 4 different path scenarios)
- Clean and normalize extracted content by removing image markers while preserving text integrity
- Summarize chunks combining text and images using GPT-4o's multimodal capabilities
- Store processed content in ChromaDB with automatic embedding generation

**Key Functions:**

- `extract_images_and_clean_text()`: Robustly extracts embedded images from markdown-formatted PDF text. Uses regex pattern matching to find image references, attempts 4-level path resolution strategy (direct path, image_dir, PDF directory, sanitized filename), encodes found images as base64, and returns cleaned text with image list. Handles path normalization and special characters.

- `summarize_chunk_with_llm()`: Performs intelligent multimodal summarization using GPT-4o. Creates message content with text and image URIs, sends to OpenAI API with temperature=0.3 for consistency, extracts and returns summary preserving numbers and relationships. Falls back to original text on API failures. Optimizes for document retrieval by maintaining key measurements and logic.

- `get_embedding_from_llm()`: Generates semantic embeddings using OpenAI's text-embedding-3-small model. Takes summarized text as input, calls OpenAI embeddings API, extracts the vector from response, and returns List[float] of 1536 dimensions for ChromaDB storage.

- `store_in_chroma()`: Upserts processed chunks into ChromaDB collection with metadata. Creates or retrieves collection with OpenAI embedding function, generates unique hash ID from original text, handles both pre-computed and auto-generated embeddings, stores documents with full metadata context for later retrieval.

- `process_chunk()`: Full pipeline for single chunk processing combining extraction, summarization, embedding, and storage. Orchestrates the complete multimodal workflow: image extraction → LLM summarization → embedding generation → ChromaDB storage. Returns summary and metadata for logging and monitoring.

- `process_all_chunks()`: Batch processing wrapper with progress bar visualization. Iterates through multiple chunks with TQDM progress tracking, applies process_chunk to each, handles errors gracefully, and logs completion metrics. Ideal for large document processing pipelines.

### `src/utils/parsing_with_unstructed_llm.py`

Alternative parsing engine using Unstructured library for comprehensive document understanding:

- Document element extraction using hi-res strategy for maximum accuracy
- Recursive chunking strategies that preserve semantic meaning and document structure
- Metadata preservation throughout the pipeline for comprehensive context retention
- Support for various document formats with automatic OCR for scanned documents
- Multimodal content separation (text, tables, images) for specialized processing

**Key Functions:**

- `partition_document()`: Extracts elements from PDF using Unstructured's hi_res strategy. Enables table structure inference to preserve tabular relationships, extracts images as base64 payloads, applies OCR for scanned content, uses header detection for hierarchical organization. Returns List[Element] with full document structure and metadata for downstream processing.

- `create_chunks_by_title()`: Creates semantically relevant chunks by grouping elements under document titles using title-based chunking strategy. Applies hard character limit (2000 chars ≈ 700-800 tokens), starts splits before maximum to avoid cutoffs, merges tiny sections (< 200 chars) to prevent fragmentation. Returns CompositeElements optimized for LLM context windows and RAG retrieval.

- `separate_content_types()`: Analyzes chunks and separates content into text, tables (HTML), and images (Base64). Inspects original elements within each chunk, identifies element types (Text, Table, Image), extracts table HTML representation for structured content, retrieves base64-encoded images. Returns dictionary with separated content and type list for downstream processors. Enables specialized handling of different content modalities.

- `run_complete_ingestion_pipeline()`: End-to-end text document processing pipeline orchestrating partition → chunking → separation → embedding → ChromaDB storage. Manages PDF path validation, handles errors gracefully with logging, applies document processors sequentially, stores metadata with chunking strategy information. Core entry point for text-based PDF processing.

- `generate_final_answer()`: Generates LLM responses from retrieved documents using context window optimization. Takes retrieved LangChain Documents, formats as prompt context, invokes ChatOpenAI with system role, extracts response from message content. Implements RAG best practices for accuracy and relevance while managing token limits.

### `src/utils/pure_table.py`

Specialized table extraction and database persistence utilities optimized for structured data:

- Extract tables from PDFs using Camelot with hybrid flavor for accuracy
- Convert extracted tables to Pandas DataFrames with intelligent schema detection
- Parse date strings and validate data types for database compatibility
- Generate SQL INSERT statements for bulk data import
- Store data in PostgreSQL with connection pooling and transaction management

**Key Functions:**

- `get_tables_from_pdf()`: Extracts tables from PDF using Camelot library. Uses hybrid flavor (combines stream and lattice detection), processes background elements, applies Ghostscript backend for rendering, supports all PDF pages. Returns list of Camelot table objects with .df property for DataFrame access. Handles complex tables with merged cells and irregular layouts.

- `extract_schedule_data()`: Parses schedule/project timeline data from extracted DataFrames. Detects column headers from second row, handles merged cells (e.g., "ID\nTask Name"), cleans and resets index, applies row-level parsing with data validation. Returns cleaned DataFrame with standardized columns (task_id, task_name, duration_days, start_date, finish_date) ready for database insertion.

- `parse_row()`: Converts individual schedule row to validated dictionary structure. Safely extracts ID (integer), Duration (numeric days), dates (parses formats like 'Wed 1/11/06'), task name (string). Validates all essential fields are present before returning. Returns None for invalid rows, enabling dropna() filtering. Handles edge cases with empty strings and type mismatches.

- `parse_date()`: Robust date parsing for construction documents with variable formats. Handles formats like 'Wed 1/11/06', '1/11/06', and variants. Uses regex and datetime.strptime for parsing, returns datetime.date objects. Returns None on parsing failure for graceful error handling. Strips whitespace and handles missing values safely.

- `extract_tables_save_to_sql()`: Complete table extraction and SQL persistence pipeline. Reads PDF file, extracts tables with Camelot, applies schedule data parsing, generates SQL INSERT statements, creates tables in PostgreSQL automatically, handles insert/replace/append modes. Includes transaction management and logging for audit trails.

- `get_k_retrieval_docs()`: Retrieves semantically similar documents from ChromaDB using OpenAI embeddings. Queries collection with natural language, returns top-K results with similarity scores and metadata. Supports pagination and filtering by metadata fields. Enables similarity-based discovery of related construction documents.

### `src/utils/loguru_logging.py`

Centralized logging configuration using Loguru for production-grade observability:

- Dual logging (console + file) with separate formatting and levels
- Automatic log rotation at 10MB with 7-day retention policy
- Color-coded console output with function/line context for debugging
- File compression (zip) for storage efficiency and archival management
- Asynchronous queue-based logging to prevent I/O blocking
- Environment variable configuration for runtime flexibility

**Configuration Details:**

- **Console Handler**: Color-coded output with timestamps, log levels, module names, function names, line numbers, and messages. Configured to display ERROR level by default (controlled via LOG_LEVEL env var).

- **File Handler**: Persistent logs with DEBUG level detail, automatic rotation when files exceed 10MB, retention of rotated logs for 7 days, gzip compression for archived files, queue-based async writing to prevent blocking, structured format with timestamps and full context.

- **Directory**: Logs saved to `./logs` directory (configurable via LOG_DIR env var), timestamped as `pipeline_YYYYMMDD_HHMMSS.log` for easy identification and organization.

- **Usage Pattern**: Import logger singleton across all modules for consistent logging context. Automatically captures module name, function name, and line number. Supports multiple log levels: DEBUG (variables, flow), INFO (milestones), WARNING (unusual), ERROR (failures), CRITICAL (fatal).

## 🔍 Data Extraction Examples & Workflows

### Cost Extraction Pipeline

Automatically structures cost data from construction documents using GPT-4o analysis:

**Process Flow:**

1. Extract text from "Construction planning and costing.pdf"
2. Chunk content by titles (sections) for semantic coherence
3. Send chunks to GPT-4o with cost extraction prompt
4. Parse JSON response containing cost items
5. Validate and normalize currency values (Yen conversion)
6. Store in PostgreSQL `construction_costs` table

**Output Example:**

```json
{
  "item_name": "Bearing Pile",
  "quantity": 736.2,
  "unit_price_yen": 79000,
  "total_cost_yen": 58160000,
  "cost_type": "local cost"
}
```

**Database Schema:**

```sql
CREATE TABLE construction_costs (
  id SERIAL PRIMARY KEY,
  item_name VARCHAR(255),
  quantity DECIMAL(12, 2),
  unit_price_yen DECIMAL(15, 2),
  total_cost_yen DECIMAL(18, 2),
  cost_type VARCHAR(50),
  extracted_at TIMESTAMP DEFAULT NOW()
);
```

### URA Regulatory Rules Extraction

Extracts regulatory guidelines from URA circular documents:

**Process Flow:**

1. Partition "URA-Circular on GFA area definition.pdf" using hi_res strategy
2. Group elements by title for hierarchical chunking
3. Send each chunk to GPT-4o with regulatory extraction prompt
4. Parse rule ID (Q1-Q25), summary, and measurement basis
5. Normalize formatting for consistency
6. Store in PostgreSQL `ura_rules` table

**Output Example:**

```json
{
  "rule_id": "Q6",
  "rule_summary": "Guidelines for measuring GFA area including special definitions for covered areas, measurement basis from middle of walls",
  "measurement_basis": "Measure from the middle of the outer wall to the middle of the inner wall for bounded areas; for covered areas without walls, measure from the edge"
}
```

**Database Schema:**

```sql
CREATE TABLE ura_rules (
  id SERIAL PRIMARY KEY,
  rule_id VARCHAR(10),
  rule_summary TEXT,
  measurement_basis TEXT,
  document_section VARCHAR(100),
  extracted_at TIMESTAMP DEFAULT NOW()
);
```

### Project Schedule Extraction

Extracts project timeline and task information from schedule documents:

**Process Flow:**

1. Extract tables from "Project schedule document.pdf" using Camelot
2. Detect column headers (ID, Task Name, Duration, Start, Finish)
3. Parse each row: validate ID, parse duration in days, convert date formats
4. Clean merged cells and standardize data types
5. Store in PostgreSQL `project_tasks` table

**Output Example:**

```json
{
  "task_id": 101,
  "task_name": "Site Preparation",
  "duration_days": 30,
  "start_date": "2006-01-11",
  "finish_date": "2006-02-10"
}
```

**Database Schema:**

```sql
CREATE TABLE project_tasks (
  task_id INTEGER PRIMARY KEY,
  task_name VARCHAR(255),
  duration_days INTEGER,
  start_date DATE,
  finish_date DATE,
  extracted_at TIMESTAMP DEFAULT NOW()
);
```

### Flow Chart Analysis (Image-based)

Processes construction approval flow charts and process diagrams:

**Process Flow:**

1. Extract images from "construction approvals -long process chart.pdf"
2. Encode images as base64 with metadata (page number, coordinates)
3. Send images to GPT-4o for visual analysis and description
4. Generate summaries combining image content with text descriptions
5. Store in ChromaDB with image metadata for visual similarity search
6. Enable reverse image search for similar process flows

**Metadata Structure:**

```json
{
  "page_number": 1,
  "image_index": 0,
  "collection": "flow_chart",
  "description": "Multi-stage approval process showing 5 stages with decision points",
  "extracted_date": "2025-11-11",
  "processing_method": "image_base64"
}
```

**ChromaDB Storage:**

- Image embeddings generated using GPT-4o vision analysis
- Enables semantic search like: "Show me approval processes with multiple stages"
- Supports cross-document flow comparison

## 📂 Output Files

### Generated SQL Files

Located in `data/output/files/`:

- `insert_cost_construction_table[DATE].sql` - Cost items
- `insert_project_task_table[DATE].sql` - Project tasks
- `insert_Ura_rules[DATE].sql` - Regulatory rules

### Generated Images

Located in `data/output/images/`:

- Extracted images from processed PDFs
- Screenshots of process flows and diagrams

## 🔐 Security Considerations

- **API Keys**: Store OpenAI API keys in `.env` file (never commit)
- **Database Credentials**: Use environment variables for sensitive data
- **File Permissions**: Ensure proper permissions on log files
- **Vector Database**: Consider network security for ChromaDB endpoints

## 🐛 Troubleshooting

### Common Issues

#### 1. PDF not found error

```text
Solution: Ensure INPUT_PDF_DIR in .env matches your file location
```

#### 2. OpenAI API errors

```text
Solution: Verify OPENAI_API_KEY is correct and has sufficient credits
```

#### 3. ChromaDB connection issues

```text
Solution: Ensure CHROMA_MODE is set correctly (local_persist or client-server)
```

#### 4. PostgreSQL connection errors

```bash
Solution: Verify database exists and credentials are correct
psql -U postgres -h localhost -c "SELECT version();"
```

#### 5. Tesseract not found

```text
Solution: Install Tesseract OCR:
- macOS: brew install tesseract
- Ubuntu: sudo apt-get install tesseract-ocr
```

## 📝 Logging

Logs are automatically generated in the `logs/` directory with timestamps:

```plaintext
logs/pipeline_20251111_211737.log
```

View logs in real-time:

```bash
tail -f logs/pipeline_*.log
```

## 🤝 Contributing

1. Create a feature branch
2. Make your changes
3. Add tests if applicable
4. Submit a pull request

## 📄 License

This project is provided as-is for educational and commercial purposes.

## 👤 Author

Prem Kumar

## 📞 Support

For issues, questions, or contributions, please create an issue in the repository.
mail : jarupulapremkumar@gmail.com

## 🗓️ Last Updated

November 11, 2025

---

**Note**: This project uses advanced AI models and requires proper API keys and infrastructure setup. Ensure all environment variables are properly configured before running the pipeline.
