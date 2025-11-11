import os
import pytest
from src.utils.parsing_with_pymupdf_and_llm import get_chroma_client
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
import psycopg2

@pytest.fixture(scope="session")
def chroma_client():
    """Ensure Chroma client initializes properly."""
    return get_chroma_client(
        mode=os.getenv("CHROMA_MODE", "client_http"),
        chroma_host=os.getenv("CHROMA_HOST", "localhost"),
        chroma_port=int(os.getenv("CHROMA_PORT", "8000"))
    )

def test_chroma_client_connect(chroma_client):
    """Check that Chroma client is accessible."""
    assert chroma_client is not None
    collections = chroma_client.list_collections()
    assert isinstance(collections, list)

def test_vector_store_insert(chroma_client):
    """Ensure a document can be inserted and retrieved."""
    embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma(
        client=chroma_client,
        collection_name="test_collection",
        embedding_function=embedding_model
    )
    doc = Document(page_content="This is a test document.", metadata={"source": "pytest"})
    vectorstore.add_documents([doc])

    count = chroma_client.get_collection("test_collection").count()
    assert count >= 1

def test_env_variables_exist():
    """Verify critical environment variables exist."""
    required = ["OPENAI_API_KEY", "CHROMA_MODE", "PGHOST", "PGDATABASE"]
    missing = [var for var in required if not os.getenv(var)]
    assert not missing, f"Missing env vars: {missing}"

def test_postgres_connection():
    """Check that PostgreSQL connection works."""
    conn = psycopg2.connect(
        host=os.getenv("PGHOST", "localhost"),
        database=os.getenv("PGDATABASE", "construction_db"),
        user=os.getenv("PGUSER", "postgres"),
        password=os.getenv("PGPASSWORD", "postgres")
    )
    assert conn is not None
    conn.close()
