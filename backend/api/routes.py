from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from pydantic import BaseModel
from typing import Optional
import tempfile
import os

from config import Settings, get_settings
from services.document import DocumentService
from services.vectorstore import VectorStoreService
from services.rag import RAGService

router = APIRouter()


class QueryRequest(BaseModel):
    question: str
    chat_history: list[dict] = []


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict] = []


class ConfigUpdate(BaseModel):
    chunk_size: Optional[int] = None
    chunk_overlap: Optional[int] = None
    top_k: Optional[int] = None


# Service instances (initialized in main.py lifespan)
_services = {}


def get_services(settings: Settings = Depends(get_settings)):
    # Services are initialized in main.py lifespan
    if not _services:
        raise HTTPException(
            status_code=503,
            detail="Services not initialized. Server may still be starting up."
        )
    return _services


@router.post("/upload")
async def upload_documents(
    files: list[UploadFile] = File(...),
    services: dict = Depends(get_services),
):
    """Upload one or more PDF documents for processing."""
    results = []

    for file in files:
        if not file.filename.endswith(".pdf"):
            results.append({"filename": file.filename, "status": "error", "message": "Not a PDF file"})
            continue

        try:
            # Save to temp file
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                content = await file.read()
                tmp.write(content)
                tmp_path = tmp.name

            # Process document
            chunks = services["document"].process_pdf(tmp_path, file.filename)

            # Store in vector database
            doc_id = services["vectorstore"].add_documents(chunks, file.filename)

            # Cleanup
            os.unlink(tmp_path)

            results.append({
                "filename": file.filename,
                "status": "success",
                "chunks": len(chunks),
                "document_id": doc_id,
            })

        except Exception as e:
            results.append({"filename": file.filename, "status": "error", "message": str(e)})

    return {"results": results}


@router.post("/query", response_model=QueryResponse)
async def query_documents(
    request: QueryRequest,
    services: dict = Depends(get_services),
):
    """Ask a question against the uploaded documents."""
    try:
        result = services["rag"].query(
            question=request.question,
            chat_history=request.chat_history,
        )
        return QueryResponse(answer=result["answer"], sources=result.get("sources", []))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/documents")
async def list_documents(services: dict = Depends(get_services)):
    """List all uploaded documents."""
    documents = services["vectorstore"].list_documents()
    return {"documents": documents}


@router.delete("/documents/{document_id}")
async def delete_document(
    document_id: str,
    services: dict = Depends(get_services),
):
    """Delete a document by ID."""
    try:
        services["vectorstore"].delete_document(document_id)
        return {"status": "deleted", "document_id": document_id}
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.get("/config")
async def get_config(settings: Settings = Depends(get_settings)):
    """Get current configuration."""
    return {
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "top_k": settings.top_k,
        "ollama_model": settings.ollama_model,
        "embedding_model": settings.embedding_model,
    }


@router.post("/config")
async def update_config(
    config: ConfigUpdate,
    services: dict = Depends(get_services),
    settings: Settings = Depends(get_settings),
):
    """Update configuration parameters."""
    if config.chunk_size is not None:
        settings.chunk_size = config.chunk_size
        services["document"].update_splitter(settings)
    if config.chunk_overlap is not None:
        settings.chunk_overlap = config.chunk_overlap
        services["document"].update_splitter(settings)
    if config.top_k is not None:
        settings.top_k = config.top_k

    return {"status": "updated", "config": config.model_dump(exclude_none=True)}
