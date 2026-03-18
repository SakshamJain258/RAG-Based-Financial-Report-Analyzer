from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # Qdrant Configuration
    qdrant_mode: str = "local"  # "docker", "local" (file-based), or "memory"
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_path: str = "./qdrant_data"  # Path for local file-based storage
    collection_name: str = "documents"

    # Ollama Configuration
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    embedding_model: str = "nomic-embed-text"

    # RAG Configuration
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 4

    # Upload limits
    max_file_size_mb: int = 500  # Max file size in MB

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache
def get_settings() -> Settings:
    return Settings()
