from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from api.routes import router, _services
from services.document import DocumentService
from services.vectorstore import VectorStoreService
from services.rag import RAGService
from config import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize all services on startup (single instance)
    settings = get_settings()

    _services["document"] = DocumentService(settings)
    _services["vectorstore"] = VectorStoreService(settings)
    _services["vectorstore"].initialize_collection()
    _services["rag"] = RAGService(settings, _services["vectorstore"])

    print("Services initialized successfully")
    yield
    print("Shutting down...")


app = FastAPI(
    title="RAG Copilot API",
    description="Document-based Question Answering with RAG",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware for Streamlit frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/health")
async def health_check():
    return {"status": "healthy"}
