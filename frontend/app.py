import streamlit as st
import requests
from typing import Optional

# Configuration
API_BASE_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Financial Document Analyzer",
    page_icon="📚",
    layout="wide",
)


def init_session_state():
    """Initialize session state variables."""
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "messages" not in st.session_state:
        st.session_state.messages = []


def check_api_health() -> bool:
    """Check if the backend API is running."""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


def upload_files(files) -> list[dict]:
    """Upload files to the backend."""
    files_data = [("files", (f.name, f.getvalue(), "application/pdf")) for f in files]
    response = requests.post(f"{API_BASE_URL}/upload", files=files_data)
    return response.json().get("results", [])


def query_documents(question: str, chat_history: list[dict]) -> dict:
    """Send a query to the backend."""
    response = requests.post(
        f"{API_BASE_URL}/query",
        json={"question": question, "chat_history": chat_history},
    )
    return response.json()


def get_documents() -> list[dict]:
    """Get list of uploaded documents."""
    try:
        response = requests.get(f"{API_BASE_URL}/documents")
        return response.json().get("documents", [])
    except requests.exceptions.RequestException:
        return []


def delete_document(doc_id: str) -> bool:
    """Delete a document."""
    try:
        response = requests.delete(f"{API_BASE_URL}/documents/{doc_id}")
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


def get_config() -> dict:
    """Get current configuration."""
    try:
        response = requests.get(f"{API_BASE_URL}/config")
        return response.json()
    except requests.exceptions.RequestException:
        return {}


def update_config(config: dict) -> bool:
    """Update configuration."""
    try:
        response = requests.post(f"{API_BASE_URL}/config", json=config)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


def render_sidebar():
    """Render the sidebar with document management and settings."""
    with st.sidebar:
        st.header("📁 Document Management")

        # File upload
        uploaded_files = st.file_uploader(
            "Upload PDF documents",
            type=["pdf"],
            accept_multiple_files=True,
            key="file_uploader",
        )

        if uploaded_files:
            if st.button("Process Documents", type="primary"):
                with st.spinner("Processing documents..."):
                    results = upload_files(uploaded_files)
                    for result in results:
                        if result["status"] == "success":
                            st.success(f"✅ {result['filename']}: {result['chunks']} chunks")
                        else:
                            st.error(f"❌ {result['filename']}: {result.get('message', 'Error')}")

        # Document list
        st.divider()
        st.subheader("Uploaded Documents")

        documents = get_documents()
        if documents:
            for doc in documents:
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.text(f"📄 {doc['filename']}")
                    st.caption(f"{doc['chunk_count']} chunks")
                with col2:
                    if st.button("🗑️", key=f"del_{doc['document_id']}"):
                        if delete_document(doc["document_id"]):
                            st.success("Deleted!")
                            st.rerun()
        else:
            st.info("No documents uploaded yet.")

        # Configuration
        st.divider()
        st.subheader("⚙️ Settings")

        config = get_config()
        if config:
            with st.expander("RAG Parameters"):
                new_chunk_size = st.number_input(
                    "Chunk Size",
                    min_value=100,
                    max_value=5000,
                    value=config.get("chunk_size", 1000),
                    step=100,
                )
                new_chunk_overlap = st.number_input(
                    "Chunk Overlap",
                    min_value=0,
                    max_value=500,
                    value=config.get("chunk_overlap", 200),
                    step=50,
                )
                new_top_k = st.number_input(
                    "Top K Results",
                    min_value=1,
                    max_value=10,
                    value=config.get("top_k", 4),
                )

                if st.button("Update Settings"):
                    update_config({
                        "chunk_size": new_chunk_size,
                        "chunk_overlap": new_chunk_overlap,
                        "top_k": new_top_k,
                    })
                    st.success("Settings updated!")

            st.caption(f"Model: {config.get('ollama_model', 'N/A')}")
            st.caption(f"Embeddings: {config.get('embedding_model', 'N/A')}")

        # Clear chat
        st.divider()
        if st.button("🔄 Clear Chat History"):
            st.session_state.chat_history = []
            st.session_state.messages = []
            st.rerun()


def render_chat():
    """Render the main chat interface."""
    st.title("📚 Finance analyzer")
    st.caption("Ask questions about your documents")

    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            # Show sources if available
            if message.get("sources"):
                with st.expander("📎 Sources"):
                    for source in message["sources"]:
                        st.text(f"📄 {source['filename']} (chunk {source['chunk_index']})")
                        st.caption(source["snippet"])

    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.session_state.chat_history.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        # Get response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = query_documents(prompt, st.session_state.chat_history)
                    answer = result.get("answer", "Sorry, I couldn't generate a response.")
                    sources = result.get("sources", [])

                    st.markdown(answer)

                    if sources:
                        with st.expander("📎 Sources"):
                            for source in sources:
                                st.text(f"📄 {source['filename']} (chunk {source['chunk_index']})")
                                st.caption(source["snippet"])

                    # Add to history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    })
                    st.session_state.chat_history.append({"role": "assistant", "content": answer})

                except requests.exceptions.RequestException as e:
                    st.error(f"Error communicating with backend: {e}")


def main():
    init_session_state()

    # Check API health
    if not check_api_health():
        st.error("⚠️ Backend API is not available. Please start the FastAPI server.")
        st.code("cd backend && uvicorn main:app --reload --port 8000")
        return

    render_sidebar()
    render_chat()


if __name__ == "__main__":
    main()
