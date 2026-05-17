import logging
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.documents import Document

# Configure logging
logger = logging.getLogger(__name__)

class RAGResponse(BaseModel):
    """
    Structured response from the RAG generator.
    
    Attributes:
        answer: The generated response based on context.
        sources: List of unique source citations.
        confidence: Confidence score of the generation.
    """
    answer: str = Field(description="The answer to the user's question based strictly on context.")
    sources: List[str] = Field(description="List of unique source filenames or IDs cited in the answer.")
    confidence: float = Field(description="Confidence score between 0 and 1 based on context availability.")

class RAGGenerator:
    """
    Orchestrates the generation phase of the RAG pipeline.
    
    Ensures answers are grounded in provided context and includes citations.
    """

    def __init__(self, model_name: str = "gpt-4o", temperature: float = 0.0) -> None:
        """
        Initializes the RAG generator.

        Args:
            model_name: The name of the OpenAI-compatible model to use.
            temperature: The sampling temperature for the LLM.
        """
        logger.info(f"Initializing RAG generator with model: {model_name}")
        self.llm = ChatOpenAI(model=model_name, temperature=temperature)
        self.parser = PydanticOutputParser(pydantic_object=RAGResponse)
        
        self.prompt = ChatPromptTemplate.from_template("""
        You are an expert enterprise assistant. Answer the user's question using ONLY the provided context.
        
        STRICT RULES:
        1. If the context does not contain the answer, respond with: "Insufficient information available."
        2. Do NOT use outside knowledge.
        3. Cite your sources using [Source: filename] format within the answer.
        4. Provide a confidence score (0.0 to 1.0) based on how well the context supports the answer.
        5. Your output MUST be in the following JSON format.
        
        {format_instructions}
        
        Context:
        {context}
        
        Question:
        {question}
        
        Final Answer:
        """)

    def _format_context(self, documents: List[Document]) -> str:
        """
        Standardizes context formatting for the LLM prompt.

        Args:
            documents: List of retrieved document chunks.

        Returns:
            A formatted string containing document contents and metadata.
        """
        formatted_chunks: List[str] = []
        for i, doc in enumerate(documents):
            source = doc.metadata.get("source", "Unknown")
            dept = doc.metadata.get("department", "General")
            content = f"--- Document {i} (Source: {source}, Dept: {dept}) ---\n{doc.page_content}"
            formatted_chunks.append(content)
        return "\n\n".join(formatted_chunks)

    def generate(self, query: str, context_docs: List[Document]) -> Dict[str, Any]:
        """
        Generates a grounded answer with citations and confidence score.

        Args:
            query: The user's search query.
            context_docs: List of authorized document chunks for grounding.

        Returns:
            A dictionary containing the structured RAG response.
        """
        logger.info(f"Generating answer for query: {query}")
        
        if not context_docs:
            logger.warning("No context documents provided for generation.")
            return {
                "answer": "Insufficient information available.",
                "sources": [],
                "confidence": 0.0
            }

        context_text = self._format_context(context_docs)
        
        chain = self.prompt | self.llm | self.parser
        
        try:
            response: RAGResponse = chain.invoke({
                "question": query,
                "context": context_text,
                "format_instructions": self.parser.get_format_instructions()
            })
            
            return response.dict()
            
        except Exception as e:
            logger.error(f"Generation phase failed: {str(e)}", exc_info=True)
            return {
                "answer": "Error generating response. Please contact system administrator.",
                "sources": [],
                "confidence": 0.0,
                "error": str(e)
            }
