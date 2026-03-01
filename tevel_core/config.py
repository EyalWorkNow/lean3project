"""Central configuration loaded from environment variables."""
from __future__ import annotations
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    # LLM
    llm_provider: str = Field("ollama", alias="TEVEL_LLM_PROVIDER")
    llm_model: str = Field("llama3.1", alias="TEVEL_LLM_MODEL")
    llm_base_url: str = Field("http://localhost:11434", alias="TEVEL_LLM_BASE_URL")
    llm_timeout: int = Field(300, alias="TEVEL_LLM_TIMEOUT")
    llm_max_retries: int = Field(2, alias="TEVEL_LLM_MAX_RETRIES")

    # Storage
    db_path: str = Field("./tevel.db", alias="TEVEL_DB_PATH")
    chroma_path: str = Field("./chroma_store", alias="TEVEL_CHROMA_PATH")

    # API
    api_host: str = Field("127.0.0.1", alias="TEVEL_API_HOST")
    api_port: int = Field(8000, alias="TEVEL_API_PORT")

    # Retrieval
    top_k: int = Field(8, alias="TEVEL_TOP_K")
    min_evidence_chunks: int = Field(1, alias="TEVEL_MIN_EVIDENCE_CHUNKS")

    # Chunking
    chunk_size: int = Field(512, alias="TEVEL_CHUNK_SIZE")
    chunk_overlap: int = Field(64, alias="TEVEL_CHUNK_OVERLAP")

    log_level: str = Field("INFO", alias="TEVEL_LOG_LEVEL")

    model_config = {"env_file": ".env", "populate_by_name": True}


settings = Settings()
