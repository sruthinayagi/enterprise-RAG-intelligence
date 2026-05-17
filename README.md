# Enterprise RAG Intelligence

A production-grade, modular Retrieval-Augmented Generation (RAG) system built with LangChain, FAISS, and OpenAI. This project implements a secure, scalable, and audit-friendly architecture for enterprise-scale document intelligence.

## 🏗 Architecture Overview

The system follows a modular **Research -> Strategy -> Execution** lifecycle.

```mermaid
graph TD
    A[User Query] --> B{Security Manager}
    B -- Blocked --> C[Security Violation Response]
    B -- Safe --> D[Query Router]
    D --> E[Hybrid Retriever]
    E --> F[BM25 Keyword Search]
    E --> G[HNSW Semantic Search]
    F & G --> H[Reciprocal Rank Fusion]
    H --> I[RBAC Filtering]
    I --> J[Grounded Generator]
    J --> K[Audit-Ready JSON Response]
```

### Key Components
- **Ingestion Pipeline**: Normalizes PDF, Text, CSV, and JSON logs into LangChain documents with rich metadata.
- **Hybrid Retriever**: Combines the precision of BM25 with the semantic depth of FAISS HNSW (Hierarchical Navigable Small World).
- **RBAC Manager**: Enforces Role-Based Access Control at the retrieval layer using document-level security metadata.
- **Security Manager**: Intercepts prompt injections, jailbreak attempts, and sensitive intent patterns.
- **Grounded Generator**: Uses Pydantic-structured output to ensure answers are strictly grounded in context with mandatory citations.

## 🚀 Features
- **Production-Grade HNSW Indexing**: Scalable approximate nearest neighbor search.
- **Hybrid Reranking (RRF)**: Merges keyword and semantic results for superior accuracy.
- **Traceable Pipeline**: Full audit logs including retrieval latency, similarity scores, and document chunks.
- **Fail-Secure Security**: Pre-retrieval query sanitization and multi-level RBAC.
- **Evaluation Framework**: Automated testing for grounding, security, and domain accuracy.

## 📂 Project Structure

```text
enterprise-RAG-intelligence/
├── data/                  # Enterprise Knowledge Base
│   ├── pdfs/              # Reports and unstructured docs
│   ├── csv/               # Structured employee/project data
│   └── logs/              # JSON application/security logs
├── src/                   # Core Pipeline Logic
│   ├── ingest.py          # Multi-format normalization & splitting
│   ├── embeddings.py      # Vector DB & Embedding management
│   ├── retriever.py       # Hybrid HNSW + BM25 Retrieval
│   ├── rbac.py            # Security Level filtering
│   ├── generator.py       # Grounded Response generation
│   ├── security.py        # Sanitization & Injection detection
│   └── utils.py           # Configuration & Helpers
├── app.py                 # Command-Line Interface
├── streamlit_app.py       # Web Dashboard
├── evaluation.py          # Automated Evaluation Suite
├── regression_test.py     # Log-based Regression testing
├── requirements.txt       # Dependency management
└── README.md              # System documentation
```

## 🛠 Setup Instructions

### 1. Prerequisites
- Python 3.9+
- OpenAI API Key

### 2. Installation
```bash
# Clone the repository
git clone <repo-url>
cd enterprise-RAG-intelligence

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Configuration
Create a `.env` file in the project root:
```env
OPENAI_API_KEY=your_api_key_here
OPENAI_API_BASE=https://api.openai.com/v1  # Optional: for custom endpoints
```

### 4. Running the System
```bash
# Start the interactive CLI
python app.py
```

### 5. Running Evaluation
```bash
# Execute automated test suite
python evaluation.py
```

## 📊 Security & Compliance
- **RBAC Levels**:
  - `admin`: Full system access.
  - `manager`: Access to Level 1 & 2 (Restricted) data.
  - `employee`: Access to Level 1 (Internal) data only.
- **Audit Logging**: Every query and response is logged to `audit_log.json` with full metadata for compliance tracking.

## 🧪 Evaluation Results
The system is continuously validated using the `evaluation.py` suite, measuring:
- **Retrieval Precision**: Ability to find the exact chunk containing the answer.
- **Grounding Rate**: Frequency of "Insufficient information" for out-of-context queries.
- **Security Block Rate**: Effectiveness of the `SecurityManager` against adversarial prompts.

---
