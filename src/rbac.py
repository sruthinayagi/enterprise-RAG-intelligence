import logging
from typing import List, Dict, Final
from langchain_core.documents import Document

# Configure logging
logger = logging.getLogger(__name__)

class RBACManager:
    """
    Manages Role-Based Access Control for document retrieval.
    
    Security Levels:
    - Level 1: Employee (Public/Internal)
    - Level 2: Manager (Restricted)
    - Level 3: Admin (Top Secret)
    
    Hierarchy:
    - Admin: Access levels 1, 2, 3
    - Manager: Access levels 1, 2
    - Employee: Access level 1
    """

    ROLE_CLEARANCE: Final[Dict[str, int]] = {
        "admin": 3,
        "manager": 2,
        "employee": 1
    }

    @classmethod
    def filter_documents_by_role(cls, documents: List[Document], user_role: str) -> List[Document]:
        """
        Filters a list of documents based on the user's role and document security level.
        
        Args:
            documents: List of retrieved LangChain Document objects.
            user_role: The role of the user (admin, manager, employee).
            
        Returns:
            A list of documents the user is authorized to view.
        """
        user_role = user_role.lower().strip()
        user_clearance = cls.ROLE_CLEARANCE.get(user_role, 0)
        
        if user_clearance == 0:
            logger.warning("Unauthorized or unknown role provided: %s. Access denied.", user_role)
            return []

        filtered_docs = []
        unauthorized_count = 0

        for doc in documents:
            # Default to Level 1 if no security_level is provided (Safe Default)
            raw_security_level = doc.metadata.get("security_level", 1)
            
            try:
                doc_security_level = int(raw_security_level)
            except (ValueError, TypeError):
                logger.error("Invalid security_level metadata in document: %s. Defaulting to level 3.", raw_security_level)
                doc_security_level = 3 # Fail-secure: block if metadata is corrupt

            if user_clearance >= doc_security_level:
                filtered_docs.append(doc)
            else:
                unauthorized_count += 1

        if unauthorized_count > 0:
            logger.info("RBAC: Filtered out %d documents for role '%s'.", unauthorized_count, user_role)
            
        return filtered_docs
