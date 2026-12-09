"""Pydantic schemas for the E-RAG Adaptive Web API."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class EngineSettings(BaseModel):
    model_name: str = Field(default="openai/gpt-oss-20b", min_length=1, max_length=200)
    answer_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    sc_temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    retriever_method: str = Field(default="bm25", description="bm25 | minilm | bge | e5")
    theta_fast: float = Field(default=0.80, ge=0.0, le=1.0)
    theta_gap: float = Field(default=0.60, ge=0.0, le=1.0)
    theta_abs: float = Field(default=0.40, ge=0.0, le=1.0)
    theta_contradiction: float = Field(default=0.80, ge=0.0, le=1.0)
    theta_s: float = Field(default=0.50, ge=0.0, le=1.0)
    theta_c: float = Field(default=0.50, ge=0.0, le=1.0)
    verification_mode: str = Field(default="safe", description="safe | lexical_prefilter")
    max_reasoning_hops: int = Field(default=4, ge=1, le=8)
    max_sc_samples: int = Field(default=5, ge=1, le=8)
    max_pool_size: int = Field(default=15, ge=3, le=30)
    max_llm_calls: int = Field(default=12, ge=2, le=30)
    max_nli_ops: int = Field(default=40, ge=5, le=100)
    max_wall_clock_s: float = Field(default=60.0, ge=5.0, le=300.0)
    use_cache: bool = Field(default=True)


class SettingsUpdateRequest(BaseModel):
    model_name: Optional[str] = Field(default=None, min_length=1, max_length=200)
    answer_temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    sc_temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    retriever_method: Optional[str] = None
    theta_fast: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    theta_gap: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    theta_abs: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    theta_contradiction: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    theta_s: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    theta_c: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    verification_mode: Optional[str] = None
    max_reasoning_hops: Optional[int] = Field(default=None, ge=1, le=8)
    max_sc_samples: Optional[int] = Field(default=None, ge=1, le=8)
    max_pool_size: Optional[int] = Field(default=None, ge=3, le=30)
    max_llm_calls: Optional[int] = Field(default=None, ge=2, le=30)
    max_nli_ops: Optional[int] = Field(default=None, ge=5, le=100)
    max_wall_clock_s: Optional[float] = Field(default=None, ge=5.0, le=300.0)
    use_cache: Optional[bool] = None


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


class PasteTextRequest(BaseModel):
    title: Optional[str] = Field(default=None, max_length=150)
    content: str = Field(..., min_length=1)
    format: str = Field(default="txt", description="txt | md | json | csv")


class DocumentSummary(BaseModel):
    doc_id: str
    filename: str
    file_type: str
    size_bytes: int
    page_count: Optional[int] = None
    word_count: int
    char_count: int
    chunk_count: int
    sha256: str
    uploaded_at: str


class CorpusStatus(BaseModel):
    documents: List[DocumentSummary]
    total_docs: int
    total_chunks: int
    total_words: int
    retriever_method: str
    index_ready: bool


class UploadJobStatus(BaseModel):
    job_id: str
    stage: str  # queued | extracting | chunking | indexing | completed | failed
    percent: int
    current_file: Optional[str] = None
    processed_files: int = 0
    total_files: int = 0
    chunks_created: int = 0
    message: str = ""
    done: bool = False
    error: Optional[str] = None
    added_documents: List[DocumentSummary] = Field(default_factory=list)
    corpus: Optional[CorpusStatus] = None
