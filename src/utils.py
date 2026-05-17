import os
import logging
from typing import List
from dotenv import load_dotenv
from langchain_core.documents import Document

# Configure logging
logger = logging.getLogger(__name__)

class Config:
    """Central configuration management for the RAG system."""
    
    def __init__(self):
        load_dotenv()
        self.openai_api_key = self._get_required_env("OPENAI_API_KEY")
        self.embedding_model_name = os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
        self.llm_model_name = os.getenv("LLM_MODEL_NAME", "gpt-4o")
        self.vector_db_path = os.getenv("VECTOR_DB_PATH", "faiss_hnsw_index")
        self.data_root = os.getenv("DATA_ROOT", "data")

    @staticmethod
    def _get_required_env(var_name: str) -> str:
        """Retrieve a required environment variable or raise an error."""
        value = os.getenv(var_name)
        if not value:
            logger.error(f"Missing required environment variable: {var_name}")
            raise ValueError(f"Environment variable '{var_name}' must be set.")
        return value

def format_citations(documents: List[Document]) -> List[str]:
    """
    Format metadata into a readable citation list.

    Args:
        documents: A list of LangChain Document objects.

    Returns:
        A list of unique source names from the documents.
    """
    sources = set()
    for doc in documents:
        source = doc.metadata.get("source", "Unknown")
        sources.add(source)
    return sorted(list(sources))

def load_env_vars() -> None:
    """Load environment variables from .env file."""
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        logger.warning("OPENAI_API_KEY not found in environment.")

def get_config() -> Config:
    """Utility function to get a config instance."""
    return Config()
