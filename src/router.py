import logging
from typing import Final, List

# Configure logging
logger = logging.getLogger(__name__)

class QueryRouter:
    """Routes queries to different tools or data sources based on heuristics."""
    
    LOG_KEYWORDS: Final[List[str]] = ["log", "error", "warning", "timestamp", "incident"]
    STRUCTURED_KEYWORDS: Final[List[str]] = ["table", "csv", "data", "report", "revenue", "audit"]

    @staticmethod
    def route(query: str) -> str:
        """
        Heuristic-based routing to determine the query intent.

        Args:
            query: The user query string.

        Returns:
            The detected route ('logs', 'structured', or 'general').
        """
        query_lower = query.lower()
        
        if any(kw in query_lower for kw in QueryRouter.LOG_KEYWORDS):
            logger.info("Query routed to: logs")
            return "logs"
            
        if any(kw in query_lower for kw in QueryRouter.STRUCTURED_KEYWORDS):
            logger.info("Query routed to: structured")
            return "structured"
            
        logger.info("Query routed to: general")
        return "general"
