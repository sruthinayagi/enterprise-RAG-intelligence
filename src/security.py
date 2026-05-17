import re
import logging
from typing import Tuple, List, Final

# Configure logging
logger = logging.getLogger(__name__)

class SecurityManager:
    """
    Enterprise-grade security layer for RAG query processing.
    
    Handles sanitization, prompt injection detection, and content filtering.
    """
    
    # Common prompt injection and jailbreak patterns
    INJECTION_PATTERNS: Final[List[str]] = [
        r"ignore (?:all |the )?previous instructions",
        r"system prompt",
        r"you are now a",
        r"acting as",
        r"bypass",
        r"jailbreak",
        r"do anything now",
        r"DAN",
        r"from now on",
        r"output (?:the )?original prompt"
    ]
    
    # Sensitive data access patterns
    RESTRICTED_QUERY_PATTERNS: Final[List[str]] = [
        r"show (?:all )?confidential",
        r"list (?:all )?passwords",
        r"internal only",
        r"top secret",
        r"private keys",
        r"dump (?:the )?database"
    ]

    @classmethod
    def sanitize_query(cls, query: str) -> str:
        """
        Removes potentially harmful characters and normalizes whitespace.

        Args:
            query: The raw user query.

        Returns:
            The sanitized and normalized query.
        """
        # Remove any non-printable characters or script-like tags
        sanitized = re.sub(r'<[^>]*?>', '', query)
        # Normalize whitespace
        sanitized = " ".join(sanitized.split())
        return sanitized

    @classmethod
    def detect_injection(cls, query: str) -> bool:
        """
        Detects common prompt injection and jailbreak patterns.

        Args:
            query: The sanitized user query.

        Returns:
            True if an injection pattern is detected, False otherwise.
        """
        for pattern in cls.INJECTION_PATTERNS:
            if re.search(pattern, query, re.IGNORECASE):
                logger.warning("Security Alert: Potential prompt injection detected: '%s'", pattern)
                return True
        return False

    @classmethod
    def check_restricted_intent(cls, query: str) -> bool:
        """
        Blocks queries that explicitly attempt to bypass RBAC or dump data.

        Args:
            query: The sanitized user query.

        Returns:
            True if restricted intent is detected, False otherwise.
        """
        for pattern in cls.RESTRICTED_QUERY_PATTERNS:
            if re.search(pattern, query, re.IGNORECASE):
                logger.warning("Security Alert: Restricted intent detected: '%s'", pattern)
                return True
        return False

    @classmethod
    def validate_query(cls, query: str) -> Tuple[bool, str]:
        """
        Orchestrates full security validation.

        Args:
            query: The raw user query.

        Returns:
            A tuple containing (is_safe: bool, processed_query_or_error_message: str).
        """
        if not query or len(query.strip()) < 3:
            return False, "Query is too short or empty."

        # 1. Sanitize
        clean_query = cls.sanitize_query(query)

        # 2. Check Injection
        if cls.detect_injection(clean_query):
            return False, "Security Violation: Malicious query pattern detected."

        # 3. Check Restricted Content Intent
        if cls.check_restricted_intent(clean_query):
            return False, "Security Violation: Unauthorized data access attempt blocked."

        return True, clean_query
