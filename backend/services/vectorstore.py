from qdrant_client import QdrantClient
from qdrant_client.http import models
from langchain_qdrant import QdrantVectorStore
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document
from config import Settings
import uuid


class VectorStoreService:
    def __init__(self, settings: Settings):
        self.settings = settings

        # Initialize Qdrant client based on mode
        if settings.qdrant_mode == "docker":
            self.client = QdrantClient(
                host=settings.qdrant_host,
                port=settings.qdrant_port,
            )
        elif settings.qdrant_mode == "local":
            # File-based local storage (persists to disk)
            self.client = QdrantClient(path=settings.qdrant_path)
        else:  # "memory"
            # In-memory storage (data lost on restart)
            self.client = QdrantClient(":memory:")

        self.embeddings = OllamaEmbeddings(
            base_url=settings.ollama_base_url,
            model=settings.embedding_model,
        )
        self.vector_store = None

    def initialize_collection(self):
        """Initialize or connect to the Qdrant collection."""
        collections = self.client.get_collections().collections
        collection_names = [c.name for c in collections]

        if self.settings.collection_name not in collection_names:
            # Create collection with appropriate vector size
            # nomic-embed-text produces 768-dimensional vectors
            self.client.create_collection(
                collection_name=self.settings.collection_name,
                vectors_config=models.VectorParams(
                    size=768,
                    distance=models.Distance.COSINE,
                ),
            )

        self.vector_store = QdrantVectorStore(
            client=self.client,
            collection_name=self.settings.collection_name,
            embedding=self.embeddings,
        )

    def add_documents(self, documents: list[Document], filename: str) -> str:
        """Add documents to the vector store."""
        if self.vector_store is None:
            self.initialize_collection()

        # Generate a document ID
        doc_id = str(uuid.uuid4())

        # Add doc_id to all chunks
        for doc in documents:
            doc.metadata["document_id"] = doc_id

        # Add to vector store
        self.vector_store.add_documents(documents)

        return doc_id

    def similarity_search(self, query: str, k: int = None) -> list[Document]:
        """Search for similar documents."""
        if self.vector_store is None:
            self.initialize_collection()

        k = k or self.settings.top_k
        return self.vector_store.similarity_search(query, k=k)

    def list_documents(self) -> list[dict]:
        """List all unique documents in the collection."""
        if self.vector_store is None:
            self.initialize_collection()

        # Scroll through all points to get unique documents
        documents = {}
        offset = None

        while True:
            results, offset = self.client.scroll(
                collection_name=self.settings.collection_name,
                limit=100,
                offset=offset,
                with_payload=True,
            )

            if not results:
                break

            for point in results:
                payload = point.payload or {}
                metadata = payload.get("metadata", {})
                doc_id = metadata.get("document_id")
                source = metadata.get("source")

                if doc_id and doc_id not in documents:
                    documents[doc_id] = {
                        "document_id": doc_id,
                        "filename": source,
                        "chunk_count": 0,
                    }
                if doc_id:
                    documents[doc_id]["chunk_count"] += 1

            if offset is None:
                break

        return list(documents.values())

    def delete_document(self, document_id: str):
        """Delete all chunks belonging to a document."""
        self.client.delete(
            collection_name=self.settings.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="metadata.document_id",
                            match=models.MatchValue(value=document_id),
                        )
                    ]
                )
            ),
        )

    def get_retriever(self, k: int = None):
        """Get a retriever for the vector store."""
        if self.vector_store is None:
            self.initialize_collection()

        k = k or self.settings.top_k
        return self.vector_store.as_retriever(search_kwargs={"k": k})
