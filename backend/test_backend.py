"""Integration tests for document ingestion, FastAPI endpoints, and E-RAG Adaptive wiring."""

import io
import json
import time
from unittest.mock import MagicMock

import docx
from fastapi.testclient import TestClient
from pypdf import PdfWriter

from backend.app import app, service
from backend.ingestion import ingest_document


def _make_docx_bytes(paragraphs: list[str]) -> bytes:
    d = docx.Document()
    d.add_heading("Section Alpha", level=1)
    for p in paragraphs:
        d.add_paragraph(p)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def _make_pdf_bytes_with_text_or_blank() -> bytes:
    """Create a minimal valid blank PDF to verify graceful empty-text PDF rejection."""
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_ingest_multiple_formats():
    txt_doc = ingest_document(
        "notes.txt",
        b"Dr. Elena Vance founded the Meridian Institute in 2014. She earned her PhD at ETH Zurich.",
        "2026-01-01T00:00:00Z",
    )
    assert txt_doc.chunk_count >= 1
    assert txt_doc.chunks[0].sentences

    md_doc = ingest_document(
        "briefing.md",
        b"# Overview\nAurora Observatory orbits the Sun-Earth L2 point.\n\n## Optics\nIt cools its mirror to 38 Kelvin.",
        "2026-01-01T00:00:00Z",
    )
    assert md_doc.chunk_count >= 2
    assert "(" not in md_doc.chunks[0].title

    json_doc = ingest_document(
        "ledger.json",
        json.dumps([{"company": "Nordik Photonics", "headquarters": "Gothenburg, Sweden"}]).encode("utf-8"),
        "2026-01-01T00:00:00Z",
    )
    assert json_doc.chunk_count == 1
    assert "Gothenburg" in json_doc.chunks[0].text

    csv_doc = ingest_document(
        "metrics.csv",
        b"Company,City,Founded\nNordik Photonics,Gothenburg,2011\nVanguard CryoSystems,Delft,2016\n",
        "2026-01-01T00:00:00Z",
    )
    assert csv_doc.chunk_count == 1
    assert "Nordik Photonics" in csv_doc.chunks[0].text

    docx_bytes = _make_docx_bytes(["Helios-IR was manufactured by Nordik Photonics in Gothenburg."])
    docx_doc = ingest_document("report.docx", docx_bytes, "2026-01-01T00:00:00Z")
    assert docx_doc.chunk_count >= 1
    assert "Helios-IR" in docx_doc.chunks[0].text


def test_blank_pdf_and_unsupported_extension_raise():
    import pytest

    with pytest.raises(ValueError, match="Unsupported file format"):
        ingest_document("image.png", b"1234", "2026-01-01T00:00:00Z")

    blank_pdf = _make_pdf_bytes_with_text_or_blank()
    with pytest.raises(ValueError, match="No extractable text"):
        ingest_document("scanned.pdf", blank_pdf, "2026-01-01T00:00:00Z")


def test_fastapi_upload_settings_and_qa_flow():
    client = TestClient(app)
    client.delete("/api/documents?clear_history=true")

    # 1. Health check
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    # 2. Multi-file upload + job polling
    files = [
        ("files", ("doc_a.txt", b"Aurora Observatory uses the Helios-IR spectrometer built by Nordik Photonics.", "text/plain")),
        ("files", ("doc_b.md", b"# Nordik Photonics\nNordik Photonics is headquartered in Gothenburg, Sweden.", "text/markdown")),
    ]
    up = client.post("/api/documents/upload", files=files)
    assert up.status_code == 200
    job_id = up.json()["job_id"]

    job = None
    for _ in range(40):
        r = client.get(f"/api/documents/jobs/{job_id}")
        assert r.status_code == 200
        job = r.json()
        if job["done"]:
            break
        time.sleep(0.05)

    assert job is not None and job["done"] and job["stage"] == "completed"
    assert job["corpus"]["total_docs"] == 2
    assert job["corpus"]["index_ready"] is True

    # 3. Inspect chunks
    doc_id = job["corpus"]["documents"][0]["doc_id"]
    ch_res = client.get(f"/api/documents/{doc_id}/chunks")
    assert ch_res.status_code == 200
    assert len(ch_res.json()["chunks"]) >= 1

    # 4. Switch retriever to MiniLM and back to BM25
    s_res = client.post("/api/settings", json={"retriever_method": "minilm"})
    assert s_res.status_code == 200
    assert s_res.json()["retriever_method"] == "minilm"

    r_res = client.post("/api/settings/reset")
    assert r_res.status_code == 200
    assert r_res.json()["retriever_method"] == "bm25"

    # 5. Delete one doc and clear
    del_res = client.delete(f"/api/documents/{doc_id}")
    assert del_res.status_code == 200
    assert del_res.json()["total_docs"] == 1

    clr_res = client.delete("/api/documents?clear_history=true")
    assert clr_res.status_code == 200
    assert clr_res.json()["total_docs"] == 0

    # 6. Paste text ingestion endpoint
    paste_res = client.post(
        "/api/documents/paste",
        json={
            "title": "Lab Experiment Notes",
            "content": "The prototype reactor reached 420 Kelvin during Cycle 3 in Geneva.",
            "format": "txt",
        },
    )
    assert paste_res.status_code == 200
    p_data = paste_res.json()
    assert p_data["total_docs"] == 1
    assert p_data["documents"][0]["filename"] == "Lab Experiment Notes.txt"
    assert p_data["index_ready"] is True

    empty_paste = client.post("/api/documents/paste", json={"content": "   ", "format": "txt"})
    assert empty_paste.status_code == 400
    client.delete("/api/documents?clear_history=true")
