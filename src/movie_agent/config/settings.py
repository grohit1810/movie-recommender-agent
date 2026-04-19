"""
Application configuration settings.
"""

import os
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Base paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
APPLICATION_DATA_DIR = DATA_DIR / "application"

# Ensure directories exist
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
APPLICATION_DATA_DIR.mkdir(parents=True, exist_ok=True)

# Data file names and paths
MOVIES_CSV_FILE_NAME = "tmdb_5000_movies.csv"
CREDITS_CSV_FILE_NAME = "tmdb_5000_credits.csv"
TMDB_ZIP_FILE_NAME = "tmdb_5000.zip"
TMDB_ZIP_PATH = RAW_DATA_DIR / TMDB_ZIP_FILE_NAME

MOVIES_CSV = RAW_DATA_DIR / MOVIES_CSV_FILE_NAME
CREDITS_CSV = RAW_DATA_DIR / CREDITS_CSV_FILE_NAME

SQLITE_DB = PROCESSED_DATA_DIR / "movies.db"

# Logging configuration
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")  # INFO, DEBUG, WARNING, ERROR
VERBOSE = os.getenv("VERBOSE", "false").lower() == "true"

# API USER and CHAT DATABASE
API_DB = APPLICATION_DATA_DIR / "users.db"


class VectorDBConfigDict(TypedDict):
    index_path: Path
    meta_path: Path
    embedding_model: str
    default_m: int
    default_ef_construction: int
    default_ef_search: int


class MCPServerConfigDict(TypedDict):
    mcp_server_name: str
    mcp_server_host: str
    mcp_server_port: int
    mcp_http_path: str


class MCPSQLToolConfigDict(TypedDict):
    default_sql_limit: int
    default_offset: int
    default_order_by: str
    default_order_dir: str
    default_response_format: str
    default_cache_size: int


class MCPVectorToolConfigDict(TypedDict):
    default_top_k: int
    default_cache_size: int


class LLMConfigDict(TypedDict):
    host: str
    model: str
    temperature: float
    max_recursion_limit: int
    conversation_checkpoint_db: Path


# Vector DB configuration
VECTOR_DB_CONFIG: VectorDBConfigDict = {
    "index_path": PROCESSED_DATA_DIR / "movie_vectors_hnsw.faiss",
    "meta_path": PROCESSED_DATA_DIR / "movie_vectors_meta.pkl",
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    "default_m": 32,
    "default_ef_construction": 200,
    "default_ef_search": 128,
}

MCP_SERVER_CONFIG: MCPServerConfigDict = {
    "mcp_server_name": "movie-recommender-mcp",
    "mcp_server_host": os.getenv("MCP_SERVER_HOST", "127.0.0.1"),
    "mcp_server_port": int(os.getenv("MCP_SERVER_PORT", "8765")),
    "mcp_http_path": os.getenv("MCP_HTTP_PATH", "/mcp"),
}

MCP_SQL_TOOL_CONFIG: MCPSQLToolConfigDict = {
    "default_sql_limit": 10,
    "default_offset": 0,
    "default_order_by": "rating",
    "default_order_dir": "DESC",
    "default_response_format": "summary",
    "default_cache_size": 128,
}

MCP_VECTOR_TOOL_CONFIG: MCPVectorToolConfigDict = {
    "default_top_k": 5,
    "default_cache_size": 128,
}

# Redis configuration
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

# API server configuration
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))

# LLM configuration
LLM_CONFIG: LLMConfigDict = {
    "host": os.getenv("OLLAMA_HOST", "http://localhost:11434"),
    "model": os.getenv("OLLAMA_MODEL", "llama3.2"),
    "temperature": float(os.getenv("OLLAMA_TEMPERATURE", "0.3")),
    "max_recursion_limit": 25,
    "conversation_checkpoint_db": APPLICATION_DATA_DIR / "llm_memory.db",
}
