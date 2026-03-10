import os
from pathlib import Path

from pydantic import BaseModel, Field


class Settings(BaseModel):
    app_name: str = "RAG Safety Demo"
    database_path: Path = Field(default=Path("data/rag_demo.sqlite"))
    vector_top_k: int = 5
    bm25_top_k: int = 5
    max_context_chunks: int = 3
    llm_base_url: str = Field(default=os.getenv("LLM_BASE_URL", "http://127.0.0.1:13000/v1"))
    llm_api_key: str = Field(default=os.getenv("LLM_API_KEY", "EMPTY"))
    llm_model: str = Field(default=os.getenv("LLM_MODEL", "qwen3.5-flash"))
    llm_timeout_seconds: float = 30.0


settings = Settings()
