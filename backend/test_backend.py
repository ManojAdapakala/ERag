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

    # 4. Switch retriever, model_name, and dynamic temperatures, then reset
    s_res = client.post(
        "/api/settings",
        json={
            "retriever_method": "minilm",
            "model_name": "llama-3.3-70b-versatile",
            "answer_temperature": 0.35,
            "sc_temperature": 0.9,
        },
    )
    assert s_res.status_code == 200
    assert s_res.json()["retriever_method"] == "minilm"
    assert s_res.json()["model_name"] == "llama-3.3-70b-versatile"
    assert s_res.json()["answer_temperature"] == 0.35
    assert s_res.json()["sc_temperature"] == 0.9

    r_res = client.post("/api/settings/reset")
    assert r_res.status_code == 200
    assert r_res.json()["retriever_method"] == "bm25"
    assert r_res.json()["model_name"] == "openai/gpt-oss-20b"
    assert r_res.json()["answer_temperature"] == 0.0
    assert r_res.json()["sc_temperature"] == 0.7
    assert r_res.json()["max_wall_clock_s"] == 60.0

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


def test_live_instrumentation_sse_stream_and_replay(monkeypatch):
    """Verify non-invasive live execution events, math accuracy, SSE streaming, and replay."""
    from unittest.mock import patch

    client = TestClient(app)
    client.delete("/api/documents?clear_history=true")
    monkeypatch.setenv("GROQ_API_KEY", "test-key-for-mock")

    client.post(
        "/api/documents/paste",
        json={
            "title": "Observatory Specs",
            "content": "Aurora Observatory operates a 4.2 meter mirror cooled to 38 Kelvin.",
            "format": "txt",
        },
    )

    class StubLLM:
        def __init__(self, *args, **kwargs):
            pass

        def chat(self, messages, tracker, temperature=0.0, max_tokens=None, sample_idx=0):
            tracker.llm_calls += 1
            tracker.in_tokens += 40
            tracker.out_tokens += 10
            sys_msg = messages[0]["content"]
            if "core factual claims" in sys_msg:
                return json.dumps({
                    "claims": [
                        {
                            "text": "Aurora Observatory mirror is cooled to 38 Kelvin.",
                            "answer": True,
                            "depends_on": [],
                        }
                    ]
                })
            return "38 Kelvin"

        def close(self):
            pass

    class StubNLI:
        def __init__(self):
            self.memo = {}
            self.i_ent = 0
            self.i_con = 2

        def _windows(self, p):
            return [f"{p.get('title', '')}: " + " ".join(p.get("sentences", []))]

        def best(self, claim, passage):
            return 0.96, 0.01

        def _save_memo(self):
            pass

    with patch("backend.service.LLM", StubLLM), patch.object(service, "_get_nli", return_value=StubNLI()):
        res = client.post(
            "/api/qa/ask-live",
            json={"question": "What temperature is the Aurora Observatory mirror cooled to?"},
        )
        assert res.status_code == 200
        exec_id = res.json()["execution_id"]
        assert res.json()["status"] == "running"

        # Stream SSE events until execution_complete
        sse_events = []
        completion_payload = None
        with client.stream("GET", f"/api/executions/{exec_id}/stream") as stream:
            assert stream.status_code == 200
            current_event = None
            for line in stream.iter_lines():
                if not line:
                    continue
                if line.startswith("event: "):
                    current_event = line[len("event: "):].strip()
                elif line.startswith("data: "):
                    data = json.loads(line[len("data: "):])
                    if current_event == "stage_event":
                        sse_events.append(data)
                    elif current_event == "execution_complete":
                        completion_payload = data

        assert completion_payload is not None
        assert completion_payload["trace"]["final_answer"] == "38 Kelvin"
        assert completion_payload["trace"]["abstained"] is False

        stages_seen = [ev["stage"] for ev in sse_events]
        for required_stage in [
            "query_profiling",
            "budget_allocation",
            "document_retrieval",
            "initial_answer",
            "claim_decomposition",
            "dag_construction",
            "nli_verification",
            "belief_propagation",
            "adaptive_control",
            "final_decision",
        ]:
            assert required_stage in stages_seen, f"Missing stage {required_stage} in {stages_seen}"

        # Verify exact belief propagation math from frozen AdaptiveBeliefGraph (c0=0.5, w_s=1.8, p_ent=0.96)
        belief_evs = [ev for ev in sse_events if ev["stage"] == "belief_propagation"]
        assert belief_evs
        calc = belief_evs[-1]["calculations"]["claims"][0]
        assert abs(calc["updated_logit"] - (1.8 * 0.96)) < 1e-3
        assert abs(calc["effective_conf"] - calc["sigmoid_conf"]) < 1e-4

        # Verify historical replay endpoints return identical stored events without rerunning
        list_res = client.get("/api/executions")
        assert list_res.status_code == 200
        assert any(item["execution_id"] == exec_id for item in list_res.json()["items"])

        detail_res = client.get(f"/api/executions/{exec_id}")
        assert detail_res.status_code == 200
        detail = detail_res.json()
        assert detail["status"] == "completed"
        assert len(detail["events"]) == len(sse_events)
        assert detail["trace"]["final_answer"] == "38 Kelvin"

    client.delete("/api/documents?clear_history=true")
