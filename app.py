import os
import json
import logging
from typing import Dict, Any, Optional

from src.embeddings import EmbeddingManager
from src.ingest import IngestionPipeline
from src.retriever import HNSWRetriever
from src.generator import RAGGenerator
from src.security import SecurityManager
from src.utils import load_env_vars

# Configure logging to a file to keep the CLI clean
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    filename='rag_system.log',
    filemode='a'
)
logger = logging.getLogger(__name__)

class EnterpriseRAGApp:
    """
    Main application orchestrator for the Enterprise RAG Intelligence System.
    
    Handles system initialization, query processing, and audit logging.
    """

    def __init__(self) -> None:
        """Initializes the RAG application components."""
        load_env_vars()
        self.embedding_manager = EmbeddingManager()
        self.retriever = HNSWRetriever(self.embedding_manager)
        self.generator = RAGGenerator()
        logger.info("EnterpriseRAGApp components initialized.")

    def initialize_system(self, data_root: str = "data") -> None:
        """
        Ingests enterprise data and builds or loads the retrieval indices.

        Args:
            data_root: The root directory containing enterprise data subfolders.
        """
        if not os.path.exists(self.retriever.db_path):
            print("System initialization: Building new HNSW/BM25 indices. This may take a moment...")
            logger.info("HNSW index not found. Starting fresh ingestion.")
            pipeline = IngestionPipeline()
            documents = pipeline.process_all(data_root)
            if documents:
                self.retriever.build_hnsw_index(documents)
                print(f"Successfully indexed {len(documents)} document chunks.")
            else:
                print("Warning: No documents found in data/ directory.")
                logger.warning(f"No documents found at {data_root}")
        else:
            print("System initialization: Loading existing indices from disk...")
            logger.info("Loading existing HNSW index.")
            self.retriever.load_hnsw_index()

    def run_query(self, query: str, user_role: str) -> Dict[str, Any]:
        """
        Executes the full RAG pipeline with security checks and audit logging.

        Args:
            query: The raw user input query.
            user_role: The role of the user (admin/manager/employee).

        Returns:
            A dictionary containing the audit-friendly structured response.
        """
        logger.info(f"Processing query from role [{user_role}]: {query}")
        
        # 0. Security Validation
        is_safe, processed_query = SecurityManager.validate_query(query)
        if not is_safe:
            logger.warning(f"Security block triggered for query: {query}")
            return {
                "query": query,
                "answer": processed_query,
                "sources": [],
                "confidence": 0.0,
                "retrieval_metadata": {"error": "Security Block"},
                "retrieved_chunks": []
            }
        
        query = processed_query  # Use sanitized query

        # 1. Hybrid Retrieval + RBAC
        retrieval_response = self.retriever.hybrid_retrieve(query, user_role)
        authorized_docs = retrieval_response["retrieved_docs"]
        
        # 2. Generation
        generation_response = self.generator.generate(query, authorized_docs)
        
        # 3. Final Audit-Friendly Response Construction
        audit_response = {
            "query": query,
            "answer": generation_response["answer"],
            "sources": generation_response["sources"],
            "confidence": generation_response["confidence"],
            "retrieval_metadata": {
                "latency_ms": f"{retrieval_response['latency_ms']:.2f}",
                "applied_filters": retrieval_response["applied_filters"]
            },
            "retrieved_chunks": [
                {
                    "content": doc.page_content,
                    "metadata": doc.metadata
                } for doc in authorized_docs
            ]
        }
        
        logger.info(f"Query processed successfully in {retrieval_response['latency_ms']:.2f}ms.")
        return audit_response

def main() -> None:
    """CLI entry point for the Enterprise RAG System."""
    print("="*60)
    print("      ENTERPRISE RAG INTELLIGENCE SYSTEM")
    print("="*60)
    
    try:
        app = EnterpriseRAGApp()
        app.initialize_system()
    except Exception as e:
        print(f"Critical Error: System failed to initialize. Error: {e}")
        logger.critical(f"System initialization failed: {e}", exc_info=True)
        return
    
    print("-" * 60)
    user_role = input("Select User Role (admin/manager/employee): ").strip().lower()
    if user_role not in ["admin", "manager", "employee"]:
        print("Invalid role. Defaulting to 'employee' for security.")
        user_role = "employee"
    
    print(f"\nAuthenticated as: [{user_role.upper()}]")
    print("Type 'exit' to quit the session.\n")

    while True:
        try:
            query = input("Query > ").strip()
            if not query:
                continue
            if query.lower() in ['exit', 'quit', 'q']:
                print("\nEnding session. Goodbye!")
                break
                
            print("\nThinking...")
            response = app.run_query(query, user_role)
            
            # --- CLI Output ---
            print("\n" + "-"*40)
            print(f"ANSWER:\n{response['answer']}")
            print("-"*40)
            
            if response['sources']:
                print(f"SOURCES: {', '.join(response['sources'])}")
            else:
                print("SOURCES: None")
                
            print(f"CONFIDENCE: {float(response['confidence']):.2f}")
            print(f"LATENCY: {response['retrieval_metadata']['latency_ms']} ms")
            print("-"*40 + "\n")
            
            # Save full audit trail
            with open("audit_log.json", "a") as f:
                f.write(json.dumps(response) + "\n<<<LOG_ENTRY_SEPARATOR>>>\n")
                
        except KeyboardInterrupt:
            print("\nSession interrupted by user. Exiting.")
            break
        except Exception as e:
            print(f"\nError: Failed to process query. Check rag_system.log for details.")
            logger.exception(f"Runtime error during query processing: {e}")

if __name__ == "__main__":
    main()
