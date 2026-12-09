"""FastAPI application for the E-RAG Adaptive Live Research Dashboard."""

import json
from pathlib import Path
from typing import AsyncIterator, List, Tuple

import anyio
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend.ingestion import SUPPORTED_EXTENSIONS
from backend.schemas import (
    AskRequest,
    CorpusStatus,
    EngineSettings,
    PasteTextRequest,
    SettingsUpdateRequest,
    UploadJobStatus,
)
from backend.service import ERAGWebService

REPO_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIST = REPO_ROOT / "frontend" / "dist"

app = FastAPI(
    title="E-RAG Adaptive Research API",
    description="Interactive API wrapping the frozen E-RAG Adaptive epistemic reasoning engine.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

service = ERAGWebService()


@app.get("/api/health")
def health() -> dict:
    info = service.get_health()
    info["supported_extensions"] = sorted(SUPPORTED_EXTENSIONS)
    return info


@app.get("/api/settings", response_model=EngineSettings)
def get_settings() -> EngineSettings:
    return service.settings


@app.post("/api/settings", response_model=EngineSettings)
async def update_settings(req: SettingsUpdateRequest) -> EngineSettings:
    try:
        return await anyio.to_thread.run_sync(service.update_settings, req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/settings/reset", response_model=EngineSettings)
async def reset_settings() -> EngineSettings:
    try:
        return await anyio.to_thread.run_sync(service.reset_settings)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/documents", response_model=CorpusStatus)
def list_documents() -> CorpusStatus:
    return service.get_corpus_status()


@app.get("/api/documents/{doc_id}/chunks")
def get_document_chunks(doc_id: str) -> dict:
    try:
        chunks = service.get_document_chunks(doc_id)
        return {"doc_id": doc_id, "chunks": chunks}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/documents/upload", response_model=UploadJobStatus)
async def upload_documents(files: List[UploadFile] = File(...)) -> UploadJobStatus:
    if not files:
        raise HTTPException(status_code=400, detail="Please select at least one file to upload.")

    payload: List[Tuple[str, bytes]] = []
    for f in files:
        fname = f.filename or "untitled.txt"
        raw = await f.read()
        payload.append((fname, raw))

    return service.start_upload_job(payload)


@app.get("/api/documents/jobs/{job_id}", response_model=UploadJobStatus)
def get_upload_job(job_id: str) -> UploadJobStatus:
    job = service.get_job_status(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Upload job '{job_id}' not found.")
    return job


@app.post("/api/documents/load-sample", response_model=CorpusStatus)
async def load_sample_documents() -> CorpusStatus:
    return await anyio.to_thread.run_sync(service.load_sample_corpus)


@app.post("/api/documents/paste", response_model=CorpusStatus)
async def paste_document(req: PasteTextRequest) -> CorpusStatus:
    try:
        return await anyio.to_thread.run_sync(
            service.ingest_pasted_text, req.title, req.content, req.format
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/documents/{doc_id}", response_model=CorpusStatus)
async def delete_document(doc_id: str) -> CorpusStatus:
    try:
        return await anyio.to_thread.run_sync(service.delete_document, doc_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.delete("/api/documents", response_model=CorpusStatus)
async def clear_documents(clear_history: bool = Query(default=False)) -> CorpusStatus:
    return await anyio.to_thread.run_sync(service.clear_corpus, clear_history)


@app.get("/api/qa/history")
def get_qa_history() -> dict:
    return {"items": service.qa_history}


@app.delete("/api/qa/history")
def clear_qa_history() -> dict:
    service.clear_history()
    return {"cleared": True}


@app.post("/api/qa/ask")
async def ask_question(req: AskRequest) -> dict:
    try:
        return await anyio.to_thread.run_sync(service.ask_question, req.question)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"E-RAG Adaptive execution failed: {exc}") from exc


@app.post("/api/qa/ask-live")
async def ask_question_live(req: AskRequest) -> dict:
    try:
        return await anyio.to_thread.run_sync(service.start_live_execution, req.question)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to launch live execution: {exc}") from exc


@app.get("/api/executions")
def list_executions() -> dict:
    return {"items": service.executions.list_summaries()}


@app.get("/api/executions/{execution_id}")
def get_execution(execution_id: str) -> dict:
    rec = service.executions.get(execution_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Execution '{execution_id}' not found.")
    return rec.to_detail()


@app.get("/api/executions/{execution_id}/stream")
async def stream_execution(execution_id: str) -> StreamingResponse:
    rec = service.executions.get(execution_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Execution '{execution_id}' not found.")

    def _wait_for_batch(cursor: int) -> Tuple[List[dict], str, dict | None, str | None]:
        with rec.condition:
            if cursor >= len(rec.events) and rec.status == "running":
                rec.condition.wait(timeout=0.5)
            batch = list(rec.events[cursor:])
            return batch, rec.status, rec.trace, rec.error

    async def event_generator() -> AsyncIterator[str]:
        cursor = 0
        idle_ticks = 0
        while True:
            batch, status, trace, error = await anyio.to_thread.run_sync(_wait_for_batch, cursor)
            if batch:
                idle_ticks = 0
                for ev in batch:
                    cursor += 1
                    yield f"event: stage_event\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"
            else:
                idle_ticks += 1
                if idle_ticks >= 15:
                    idle_ticks = 0
                    yield ": keepalive\n\n"

            if status == "completed" and cursor >= len(rec.events):
                payload = json.dumps({"execution_id": execution_id, "trace": trace}, ensure_ascii=False)
                yield f"event: execution_complete\ndata: {payload}\n\n"
                break
            if status == "failed" and cursor >= len(rec.events):
                payload = json.dumps({"execution_id": execution_id, "error": error or "Execution failed"}, ensure_ascii=False)
                yield f"event: execution_error\ndata: {payload}\n\n"
                break

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if FRONTEND_DIST.exists() and (FRONTEND_DIST / "index.html").exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> FileResponse:
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(
            str(FRONTEND_DIST / "index.html"),
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )
