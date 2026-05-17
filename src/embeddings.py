import os
import logging
from typing import List, Optional
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# Configure logging
logger = logging.getLogger(__name__)

class EmbeddingManager:
    """Manages the lifecycle and access to the embedding model."""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str = "cpu"):
        """
        Initialize the embedding model loader.

        Args:
            model_name: The name of the HuggingFace embedding model.
            device: The device to run the model on ('cpu' or 'cuda').
        """
        logger.info("Initializing embedding model: %s", model_name)
        self.model_name = model_name
        self.model_kwargs = {'device': device}
        self.encode_kwargs = {'normalize_embeddings': False}
        try:
            self.embeddings = HuggingFaceEmbeddings(
                model_name=self.model_name,
                model_kwargs=self.model_kwargs,
                encode_kwargs=self.encode_kwargs
            )
        except Exception as e:
            logger.error("Failed to initialize embedding model: %s", str(e))
            raise RuntimeError(f"Could not load embedding model {model_name}") from e

    def get_embeddings(self) -> HuggingFaceEmbeddings:
        """
        Return the embedding model instance.

        Returns:
            The HuggingFaceEmbeddings instance.
        """
        return self.embeddings

class VectorStoreManager:
    """Manages FAISS vector store operations including creation, saving, and loading."""
    
    def __init__(self, embedding_model: HuggingFaceEmbeddings, db_path: str = "faiss_index"):
        """
        Initialize the VectorStoreManager.

        Args:
            embedding_model: The embedding model to use for vector operations.
            db_path: The local directory path to save/load the FAISS index.
        """
        self.embeddings = embedding_model
        self.db_path = db_path

    def create_vector_store(self, documents: List[Document]) -> FAISS:
        """
        Create a new FAISS vector store from a list of documents.

        Args:
            documents: List of LangChain Document objects to index.

        Returns:
            A FAISS vector store instance.

        Raises:
            Exception: If vector store creation fails.
        """
        logger.info("Creating vector store from %d documents.", len(documents))
        try:
            vector_store = FAISS.from_documents(documents, self.embeddings)
            return vector_store
        except Exception as e:
            logger.error("Failed to create vector store: %s", str(e))
            raise

    def save_vector_store(self, vector_store: FAISS) -> None:
        """
        Save the vector store to a local directory.

        Args:
            vector_store: The FAISS vector store instance to save.

        Raises:
            Exception: If saving the vector store fails.
        """
        logger.info("Saving vector store to %s", self.db_path)
        try:
            vector_store.save_local(self.db_path)
        except Exception as e:
            logger.error("Failed to save vector store: %s", str(e))
            raise

    def load_vector_store(self) -> FAISS:
        """
        Load an existing FAISS vector store from the local directory.

        Returns:
            The loaded FAISS vector store instance.

        Raises:
            FileNotFoundError: If no FAISS index is found at the specified path.
            Exception: If loading the vector store fails.
        """
        if not os.path.exists(self.db_path):
            logger.error("Vector store path not found: %s", self.db_path)
            raise FileNotFoundError(f"No FAISS index found at {self.db_path}")
            
        logger.info("Loading vector store from %s", self.db_path)
        try:
            vector_store = FAISS.load_local(
                self.db_path, 
                self.embeddings, 
                allow_dangerous_deserialization=True
            )
            return vector_store
        except Exception as e:
            logger.error("Failed to load vector store: %s", str(e))
            raise
