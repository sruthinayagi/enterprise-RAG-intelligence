import os
import json
import logging
from typing import List, Dict, Any, Final
import pandas as pd
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# Configure logging
logger = logging.getLogger(__name__)

class IngestionPipeline:
    """
    Orchestrates the ingestion of various data formats into LangChain Documents.
    
    Supports PDF, Text, CSV, and JSON log formats with automatic metadata extraction.
    """
    
    ACCESS_LEVEL_MAPPING: Final[Dict[int, str]] = {
        1: "employee",
        2: "manager",
        3: "admin"
    }

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        """
        Initialize the ingestion pipeline.

        Args:
            chunk_size: Maximum size of text chunks.
            chunk_overlap: Overlap between consecutive chunks.
        """
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

    def _parse_text_metadata(self, content: str, file_name: str) -> Dict[str, Any]:
        """
        Extract metadata from text file headers.

        Args:
            content: The content of the text file.
            file_name: The name of the file.

        Returns:
            A dictionary containing extracted metadata.
        """
        metadata = {
            "source": file_name,
            "document_type": "report",
            "department": "General",
            "security_level": 1,
            "access_level": "employee"
        }
        
        # Simple header parsing logic for the first 10 lines
        for line in content.split("\n")[:10]:
            if line.startswith("# Department:"):
                metadata["department"] = line.split(":")[1].strip()
            elif line.startswith("# Security Level:"):
                try:
                    # Extract numeric level, e.g., "# Security Level: 2 (Restricted)" -> 2
                    level_part = line.split(":")[1].split("(")[0].strip()
                    level = int(level_part)
                    metadata["security_level"] = level
                    metadata["access_level"] = self.ACCESS_LEVEL_MAPPING.get(level, "employee")
                except (ValueError, IndexError):
                    logger.warning("Failed to parse security level from line: %s", line)
        return metadata

    def load_text_docs(self, directory: str) -> List[Document]:
        """
        Loads .txt and .pdf files from a directory.

        Args:
            directory: Path to the directory containing files.

        Returns:
            A list of LangChain Document objects.
        """
        documents = []
        if not os.path.exists(directory):
            logger.warning("Directory not found: %s", directory)
            return documents

        for file in os.listdir(directory):
            file_path = os.path.join(directory, file)
            try:
                if file.endswith(".pdf"):
                    loader = PyPDFLoader(file_path)
                    docs = loader.load()
                    for doc in docs:
                        doc.metadata.update({
                            "source": file,
                            "document_type": "pdf",
                            "security_level": doc.metadata.get("security_level", 1)
                        })
                    documents.extend(docs)
                elif file.endswith(".txt"):
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                    metadata = self._parse_text_metadata(content, file)
                    documents.append(Document(page_content=content, metadata=metadata))
                logger.info("Successfully loaded: %s", file)
            except Exception as e:
                logger.error("Error loading %s: %s", file, str(e))
        return documents

    def load_csvs(self, directory: str) -> List[Document]:
        """
        Loads CSV files and converts each row to a Document.

        Args:
            directory: Path to the directory containing CSV files.

        Returns:
            A list of LangChain Document objects.
        """
        documents = []
        if not os.path.exists(directory):
            logger.warning("CSV directory not found: %s", directory)
            return documents

        for file in os.listdir(directory):
            if not file.endswith(".csv"):
                continue
            file_path = os.path.join(directory, file)
            try:
                df = pd.read_csv(file_path)
                for _, row in df.iterrows():
                    # Convert row to string content
                    content = ", ".join([f"{k}: {v}" for k, v in row.items()])
                    
                    # Extract metadata from columns if they exist
                    security_level = int(row.get("security_level", 1))
                    metadata = {
                        "source": file,
                        "document_type": "structured",
                        "department": row.get("department", "General"),
                        "security_level": security_level,
                        "access_level": self.ACCESS_LEVEL_MAPPING.get(security_level, "employee")
                    }
                    
                    documents.append(Document(page_content=content, metadata=metadata))
                logger.info("Successfully loaded CSV: %s", file)
            except Exception as e:
                logger.error("Error loading CSV %s: %s", file, str(e))
        return documents

    def load_logs(self, directory: str) -> List[Document]:
        """
        Loads JSON log files and converts each entry to a Document.

        Args:
            directory: Path to the directory containing JSON log files.

        Returns:
            A list of LangChain Document objects.
        """
        documents = []
        if not os.path.exists(directory):
            logger.warning("Logs directory not found: %s", directory)
            return documents

        for file in os.listdir(directory):
            if not file.endswith(".json"):
                continue
            file_path = os.path.join(directory, file)
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    logs = json.load(f)
                
                for entry in logs:
                    content = json.dumps(entry)
                    security_level = int(entry.get("security_level", 1))
                    metadata = {
                        "source": file,
                        "document_type": "log",
                        "department": entry.get("department", "IT"),
                        "security_level": security_level,
                        "access_level": self.ACCESS_LEVEL_MAPPING.get(security_level, "employee")
                    }
                    
                    documents.append(Document(page_content=content, metadata=metadata))
                logger.info("Successfully loaded Logs: %s", file)
            except Exception as e:
                logger.error("Error loading Log %s: %s", file, str(e))
        return documents

    def process_all(self, data_root: str) -> List[Document]:
        """
        Orchestrate ingestion and splitting of all supported data formats.

        Args:
            data_root: The root directory containing 'pdfs', 'csv', and 'logs' subdirectories.

        Returns:
            A list of split Document chunks.
        """
        logger.info("Starting ingestion pipeline from root: %s", data_root)
        all_docs = []
        
        all_docs.extend(self.load_text_docs(os.path.join(data_root, "pdfs")))
        all_docs.extend(self.load_csvs(os.path.join(data_root, "csv")))
        all_docs.extend(self.load_logs(os.path.join(data_root, "logs")))
        
        if not all_docs:
            logger.warning("No documents found to process.")
            return []
            
        logger.info("Total documents loaded: %d. Splitting into chunks...", len(all_docs))
        chunks = self.text_splitter.split_documents(all_docs)
        logger.info("Created %d chunks.", len(chunks))
        
        return chunks
