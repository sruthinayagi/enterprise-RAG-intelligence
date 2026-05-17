import streamlit as st
import json
from app import EnterpriseRAGApp

# Page Configuration
st.set_page_config(
    page_title="Enterprise RAG Dashboard",
    page_icon="🏢",
    layout="wide"
)

# Initialize Session State for RAG App
if 'rag_app' not in st.session_state:
    with st.spinner("Initializing Enterprise RAG System..."):
        app = EnterpriseRAGApp()
        app.initialize_system()
        st.session_state.rag_app = app

# Sidebar - Settings & Role
st.sidebar.title("🔐 Access Control")
user_role = st.sidebar.selectbox(
    "Select User Role",
    ["employee", "manager", "admin"],
    index=0,
    help="Determines your access level to sensitive documents."
)

st.sidebar.markdown("---")
st.sidebar.info(
    """
    **System Status**: Online 🟢  
    **Search**: Hybrid (HNSW + BM25)  
    **Security**: Enabled 🛡️
    """
)

# Main UI
st.title("🏢 Enterprise RAG Intelligence")
st.markdown("---")

# Query Input with Form
with st.form("query_form"):
    query = st.text_input("Enter your query:", placeholder="e.g., What was the revenue for Q1 2024?")
    submit_button = st.form_submit_button("Submit Query")

if submit_button and query:
    with st.spinner("Analyzing data and generating answer..."):
        try:
            # Execute Pipeline
            response = st.session_state.rag_app.run_query(query, user_role)
            
            # Answer Section
            st.subheader("💡 Answer")
            if "Security Violation" in response['answer']:
                st.error(response['answer'])
            else:
                st.markdown(f"> {response['answer']}")
            
            # Metrics Row
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Confidence", f"{float(response['confidence']):.2%}")
            with col2:
                st.metric("Latency", f"{response['retrieval_metadata'].get('latency_ms', '0')} ms")
            with col3:
                st.metric("Sources Found", len(response['sources']))

            # Sources & Attribution
            if response['sources']:
                st.subheader("📚 Cited Sources")
                st.write(", ".join(response['sources']))

            # Retrieved Chunks (Audit Traceability)
            if response['retrieved_chunks']:
                with st.expander("🔍 View Retrieved Document Chunks (Audit Log)"):
                    for i, chunk in enumerate(response['retrieved_chunks']):
                        st.markdown(f"**Chunk {i+1}** (Source: `{chunk['metadata']['source']}`)")
                        st.code(chunk['content'], language="text")
                        st.json(chunk['metadata'])
                        st.markdown("---")
            elif not "Security Violation" in response['answer']:
                st.warning("No relevant document chunks were retrieved for this query.")

        except Exception as e:
            st.error(f"An error occurred during query processing: {str(e)}")
            st.exception(e)

# Footer
st.markdown("---")
st.caption("Enterprise RAG Intelligence System | Internal Use Only")
