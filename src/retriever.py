import time
import logging
from typing import List, Dict, Any, Final, Optional
import faiss
import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from src.embeddings import EmbeddingManager
from src.rbac import RBACManager
from src.router import QueryRouter

# Configure logging
logger = logging.getLogger(__name__)

class HNSWRetriever:
    """
    Hybrid retriever combining semantic search (HNSW) and keyword search (BM25).
    
    Uses Reciprocal Rank Fusion (RRF) to merge results and applies RBAC filtering.
    """

    def __init__(self, embedding_manager: EmbeddingManager, db_path: str = "faiss_hnsw_index"):
        """
        Initialize the HNSW Retriever.

        Args:
            embedding_manager: Manager providing the embedding model.
            db_path: Path to save/load the FAISS index.
        """
        self.embedding_manager = embedding_manager
        self.db_path = db_path
        self.vector_store: Optional[FAISS] = None
        self.bm25_retriever: Optional[BM25Retriever] = None

    def build_hnsw_index(self, documents: List[Document], M: int = 32, ef_construction: int = 200, ef_search: int = 64) -> None:
        """
        Builds a FAISS HNSW index and a BM25 index for hybrid search.

        Args:
            documents: List of Document chunks to index.
            M: HNSW parameter for number of connections.
            ef_construction: HNSW parameter for construction time vs quality.
            ef_search: HNSW parameter for search time vs quality.
        """
        if not documents:
            logger.warning("No documents provided to build HNSW index.")
            return

        start_time = time.perf_counter()
        logger.info("Building Hybrid indices for %d documents...", len(documents))

        embeddings_model = self.embedding_manager.get_embeddings()
        
        # 1. Build HNSW Index
        texts = [doc.page_content for doc in documents]
        embeddings_list = embeddings_model.embed_documents(texts)
        embeddings_np = np.array(embeddings_list).astype('float32')
        faiss.normalize_L2(embeddings_np)
        
        dimension = embeddings_np.shape[1]
        index = faiss.IndexHNSWFlat(dimension, M, faiss.METRIC_L2)
        index.hnsw.efConstruction = ef_construction
        index.hnsw.efSearch = ef_search
        index.add(embeddings_np)
        
        docstore = InMemoryDocstore({str(i): doc for i, doc in enumerate(documents)})
        index_to_docstore_id = {i: str(i) for i in range(len(documents))}
        
        self.vector_store = FAISS(
            embedding_function=embeddings_model,
            index=index,
            docstore=docstore,
            index_to_docstore_id=index_to_docstore_id
        )
        self.vector_store.save_local(self.db_path)
        
        # 2. Build BM25 Retriever
        self.bm25_retriever = BM25Retriever.from_documents(documents)
        
        latency_ms = (time.perf_counter() - start_time) * 1000
        logger.info("Hybrid indices built in %.2fms", latency_ms)

    def load_hnsw_index(self) -> None:
        """
        Load the FAISS index and reconstruct BM25 from the docstore.

        Raises:
            Exception: If loading the indices fails.
        """
        logger.info("Loading indices from %s", self.db_path)
        try:
            self.vector_store = FAISS.load_local(
                self.db_path, 
                self.embedding_manager.get_embeddings(),
                allow_dangerous_deserialization=True
            )
            # Reconstruct BM25 from docstore
            documents = list(self.vector_store.docstore._dict.values())
            self.bm25_retriever = BM25Retriever.from_documents(documents)
        except Exception as e:
            logger.error("Failed to load indices: %s", str(e))
            raise

    def reciprocal_rank_fusion(self, semantic_docs: List[Document], keyword_docs: List[Document], k: int = 60) -> List[Document]:
        """
        Merges two lists of documents using Reciprocal Rank Fusion (RRF).

        Args:
            semantic_docs: Documents retrieved via semantic search.
            keyword_docs: Documents retrieved via keyword search.
            k: Constant used in RRF formula (default 60).

        Returns:
            A list of fused and reranked documents.
        """
        fused_scores: Dict[str, Dict[str, Any]] = {}
        
        def update_scores(doc_list: List[Document]):
            for rank, doc in enumerate(doc_list):
                # Use page_content and source as unique ID for fusion
                doc_id = f"{doc.page_content[:100]}_{doc.metadata.get('source', '')}"
                if doc_id not in fused_scores:
                    fused_scores[doc_id] = {"doc": doc, "score": 0.0}
                fused_scores[doc_id]["score"] += 1.0 / (rank + k)

        update_scores(semantic_docs)
        update_scores(keyword_docs)
        
        # Sort by score descending
        reranked_items = sorted(fused_scores.values(), key=lambda x: x["score"], reverse=True)
        return [item["doc"] for item in reranked_items]

    def hybrid_retrieve(self, query: str, user_role: str, k: int = 5) -> Dict[str, Any]:
        """
        Performs Hybrid Retrieval: Semantic (HNSW) + Keyword (BM25).

        Args:
            query: The user query string.
            user_role: The role of the user for RBAC filtering.
            k: Number of documents to retrieve.

        Returns:
            A dictionary containing retrieved documents and metadata.
        """
        start_time = time.perf_counter()
        
        if not self.vector_store or not self.bm25_retriever:
            self.load_hnsw_index()
        
        # Ensure we have something to retrieve from
        if not self.vector_store or not self.bm25_retriever:
            return {
                "query": query,
                "retrieved_docs": [],
                "latency_ms": 0.0,
                "applied_filters": [f"role:{user_role}", "error:indices_not_loaded"]
            }
            
        route = QueryRouter.route(query)
        
        # 1. Semantic Retrieval (Top 50 to allow fusion and RBAC overhead)
        semantic_results = self.vector_store.similarity_search(query, k=50)
        
        # 2. Keyword Retrieval (Top 50)
        keyword_results = self.bm25_retriever.invoke(query)[:50]
        
        # 3. Reciprocal Rank Fusion
        fused_docs = self.reciprocal_rank_fusion(semantic_results, keyword_results)
        
        logger.info(f"Fusing {len(fused_docs)} docs. Top 10 sources: {[d.metadata.get('source') for d in fused_docs[:10]]}")
        
        # 4. RBAC Filtering
        authorized_docs = []
        for doc in fused_docs:
            if RBACManager.filter_documents_by_role([doc], user_role):
                authorized_docs.append(doc)
            if len(authorized_docs) >= k:
                break
                
        latency_ms = (time.perf_counter() - start_time) * 1000
        
        return {
            "query": query,
            "retrieved_docs": authorized_docs,
            "latency_ms": latency_ms,
            "applied_filters": [f"role:{user_role}", f"route:{route}", "method:hybrid-RRF"]
        }
