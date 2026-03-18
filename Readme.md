# RAG - Architecture Documentation

## Overview

A Retrieval-Augmented Generation (RAG) system built with FastAPI, Streamlit, and LangChain for document-based question answering.

## Tech Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| Backend | FastAPI | REST API, async processing |
| Frontend | Streamlit | Interactive web UI |
| RAG Framework | LangChain | Document processing, chain orchestration |
| Vector Database | Qdrant (Docker) | Vector storage and similarity search |
| PDF Parser | PyMuPDF (fitz) | Fast, accurate PDF text extraction |
| Chunking | RecursiveCharacterTextSplitter | Context-aware document splitting |
| LLM | Ollama (Llama3.2) | Local, private text generation |
| Embeddings | Ollama embeddings | Local vector embeddings |

## Features

- **Chat History**: Maintains conversation context for follow-up questions
- **Multi-Document Upload**: Process multiple PDFs simultaneously
- **Configurable Parameters**: Adjust chunk size, overlap, top-k results

## Project Structure

```
RAG/
├── backend/
│   ├── main.py              # FastAPI application entry point
│   ├── api/
│   │   └── routes.py        # API endpoint definitions
│   ├── services/
│   │   ├── document.py      # PDF processing & text chunking
│   │   ├── vectorstore.py   # Qdrant vector operations
│   │   └── rag.py           # LangChain RAG chain logic
│   └── config.py            # Application settings
├── frontend/
│   └── app.py               # Streamlit user interface
├── docker-compose.yml       # Qdrant container configuration
├── requirements.txt         # Python dependencies
├── .env.example             # Environment variables template
└── RAG_Copilot.md           # This documentation
```

## Setup Instructions

### Prerequisites

1. **Docker**: For running Qdrant
2. **Ollama**: For local LLM and embeddings
3. **Python 3.10+**: Runtime environment

### Installation

1. **Clone and setup virtual environment**:
   ```bash
   cd RAG
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Start Qdrant**:
   ```bash
   docker-compose up -d
   ```

3. **Pull Ollama models**:
   ```bash
   ollama pull llama3.2
   ollama pull nomic-embed-text
   ```

4. **Run the backend**:
   ```bash
   cd backend
   uvicorn main:app --reload --port 8000
   ```

5. **Run the frontend** (in a new terminal):
   ```bash
   cd frontend
   streamlit run app.py
   ```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/upload` | Upload PDF documents |
| POST | `/query` | Ask questions against documents |
| GET | `/documents` | List uploaded documents |
| DELETE | `/documents/{id}` | Delete a document |
| GET | `/health` | Health check |

## Configuration

Settings can be adjusted via environment variables or `config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CHUNK_SIZE` | 1000 | Characters per chunk |
| `CHUNK_OVERLAP` | 200 | Overlap between chunks |
| `TOP_K` | 4 | Number of relevant chunks to retrieve |
| `QDRANT_HOST` | localhost | Qdrant server host |
| `QDRANT_PORT` | 6333 | Qdrant server port |
| `OLLAMA_MODEL` | llama3.2 | Ollama LLM model |
| `EMBEDDING_MODEL` | nomic-embed-text | Ollama embedding model |

## Architecture Flow

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Streamlit  │────▶│   FastAPI   │────▶│  LangChain  │
│  Frontend   │◀────│   Backend   │◀────│    RAG      │
└─────────────┘     └─────────────┘     └─────────────┘
                           │                   │
                           ▼                   ▼
                    ┌─────────────┐     ┌─────────────┐
                    │   Qdrant    │     │   Ollama    │
                    │  (Docker)   │     │  (Local)    │
                    └─────────────┘     └─────────────┘
```

### Document Processing Flow

1. User uploads PDF via Streamlit
2. FastAPI receives file, passes to document service
3. PyMuPDF extracts text from PDF
4. RecursiveCharacterTextSplitter chunks the text
5. Ollama generates embeddings for each chunk
6. Chunks + embeddings stored in Qdrant

### Query Flow

1. User asks question via Streamlit
2. FastAPI receives query with chat history
3. Ollama generates embedding for query
4. Qdrant retrieves top-k similar chunks
5. LangChain constructs prompt with context + history
6. Ollama generates response
7. Response returned to user

## Dependencies

- `fastapi` - Web framework
- `uvicorn` - ASGI server
- `langchain` - RAG orchestration
- `langchain-ollama` - Ollama integration
- `langchain-qdrant` - Qdrant integration
- `qdrant-client` - Qdrant Python client
- `pymupdf` - PDF parsing
- `streamlit` - Frontend UI
- `python-multipart` - File uploads
- `pydantic-settings` - Configuration management
