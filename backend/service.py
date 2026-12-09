"""Core backend service bridging uploaded documents to the frozen E-RAG Adaptive engine."""

import copy
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

from dotenv import load_dotenv

from src.adaptive.answer import AnswerAbstentionController
from src.adaptive.budget import EmergencyCeilings
from src.adaptive.evidence import EvidenceEvaluator
from src.adaptive.reasoning_controller import AdaptiveExecutionTrace
from src.config import load_cfg
from src.epistemic.nli import NLI
from src.eval.metrics import is_unknown
from src.llm.client import LLM, Tracker
from src.retrieval.index import BM25Retriever, Embedder, MODEL_ALIASES, Retriever

from backend.execution_store import ExecutionRecord, ExecutionStore
from backend.ingestion import DocumentChunk, UploadedDocument, ingest_document
from backend.instrumentation import ExecutionContextState, InstrumentedAdaptiveERAGEngine
from backend.schemas import CorpusStatus, DocumentSummary, EngineSettings, SettingsUpdateRequest, UploadJobStatus


REPO_ROOT = Path(__file__).resolve().parent.parent
ADAPTIVE_CFG_PATH = REPO_ROOT / "configs" / "adaptive.yaml"
WEB_CACHE_DIR = REPO_ROOT / "data" / "cache" / "web_app"
ENV_FILE_PATH = REPO_ROOT / ".env"

if ENV_FILE_PATH.exists():
    load_dotenv(dotenv_path=ENV_FILE_PATH, override=False)


SAMPLE_DEMO_DOCUMENTS: List[Tuple[str, str]] = [
    (
        "aurora_observatory_report.md",
        """# Aurora Deep-Space Observatory Technical Briefing

## Overview and Leadership
The Aurora Deep-Space Observatory (ADSO) is an orbital infrared telescope project launched in March 2023. The observatory was designed by Dr. Elena Vance, who previously served as Chief Systems Architect at the Meridian Astrophysics Institute in Zurich. Dr. Vance founded the Meridian Astrophysics Institute in 2014 before leading the Aurora mission.

## Optical Architecture and Mirrors
The Aurora Deep-Space Observatory operates a 4.2-meter segmented beryllium primary mirror cooled to 38 Kelvin using a closed-cycle cryocooler. Its primary spectrometer, named Helios-IR, operates across the 0.8 to 14 micrometer wavelength band. The Helios-IR detector array was manufactured by Nordik Photonics in Gothenburg, Sweden.

## Mission Milestones
Within its first eighteen months of science operations, ADSO confirmed 112 exoplanet atmospheres containing trace methane and water vapor signatures. The telescope orbits the Sun-Earth L2 Lagrange point, approximately 1.5 million kilometers from Earth.
""",
    ),
    (
        "meridian_institute_profiles.txt",
        """Meridian Astrophysics Institute Annual Fact Sheet (2024)

The Meridian Astrophysics Institute was established in Zurich, Switzerland in 2014 to advance cryogenic space optics. Its founding director, Dr. Elena Vance, completed her doctorate in Applied Physics at ETH Zurich in 2006. Before founding Meridian, she worked on the CryoSat calibration team in Munich from 2007 to 2013.

In 2021, the institute partnered with Nordik Photonics to co-develop radiation-hardened mercury-cadmium-telluride focal plane arrays. These arrays achieved a quantum efficiency of 89 percent at 10 micrometers during thermal vacuum testing in Gothenburg.

The institute's current Director of Cryogenics is Dr. Marcus Thorne, who joined Meridian in 2018 after twelve years at the European Space Propulsion Lab in Toulouse.
""",
    ),
    (
        "nordik_photonics_ledger.json",
        """[
  {
    "company": "Nordik Photonics",
    "headquarters": "Gothenburg, Sweden",
    "founded_year": 2011,
    "ceo": "Astrid Lindqvist",
    "key_product": "Helios-IR Detector Array",
    "client_program": "Aurora Deep-Space Observatory",
    "delivery_year": 2022,
    "operating_temperature_kelvin": 38,
    "quantum_efficiency_percent": 89
  },
  {
    "company": "Vanguard CryoSystems",
    "headquarters": "Delft, Netherlands",
    "founded_year": 2016,
    "ceo": "Henrik Bakker",
    "key_product": "PulseTube-38K Closed-Cycle Cryocooler",
    "client_program": "Aurora Deep-Space Observatory",
    "delivery_year": 2022,
    "cooling_capacity_watts": 2.4
  }
]""",
    ),
]


class ERAGWebService:
    """Thread-safe singleton service orchestrating document ingestion, indexing, and E-RAG Adaptive QA."""

    VALID_RETRIEVERS = {"bm25", "minilm", "bge", "e5"}

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._engine_lock = threading.Lock()
        self._base_cfg: Dict[str, Any] = load_cfg(str(ADAPTIVE_CFG_PATH))
        self.settings: EngineSettings = self._settings_from_cfg(self._base_cfg)

        self.documents: Dict[str, UploadedDocument] = {}
        self.doc_order: List[str] = []
        self.chunks_by_id: Dict[str, DocumentChunk] = {}
        self.chunks_by_title: Dict[str, DocumentChunk] = {}
        self.retriever: Optional[Any] = None

        self._embedders: Dict[str, Embedder] = {}
        self._nli: Optional[NLI] = None
        self._jobs: Dict[str, UploadJobStatus] = {}
        self.qa_history: List[Dict[str, Any]] = []
        self.executions = ExecutionStore()

    @staticmethod
    def _settings_from_cfg(cfg: Dict[str, Any]) -> EngineSettings:
        model_cfg = cfg.get("model", {})
        ret_cfg = cfg.get("retrieval", {})
        nli_cfg = cfg.get("nli", {})
        ep_cfg = cfg.get("epistemic", {})
        ceil_cfg = cfg.get("adaptive_budget", {}).get("emergency_ceilings", {})
        return EngineSettings(
            model_name=str(model_cfg.get("name", "openai/gpt-oss-20b")),
            answer_temperature=0.0,
            sc_temperature=float(cfg.get("erag", {}).get("sc_temperature", 0.7)),
            retriever_method=str(ret_cfg.get("method", "bm25")).lower(),
            theta_fast=float(ep_cfg.get("theta_fast", 0.80)),
            theta_gap=float(ep_cfg.get("theta_gap", 0.60)),
            theta_abs=float(ep_cfg.get("theta_abs", 0.40)),
            theta_contradiction=float(ep_cfg.get("theta_contradiction", 0.80)),
            theta_s=float(nli_cfg.get("theta_s", 0.50)),
            theta_c=float(nli_cfg.get("theta_c", 0.50)),
            verification_mode=str(nli_cfg.get("verification_mode", "safe")),
            max_reasoning_hops=int(ceil_cfg.get("max_reasoning_hops", 4)),
            max_sc_samples=int(ceil_cfg.get("max_sc_samples", 5)),
            max_pool_size=int(ceil_cfg.get("max_pool_size", 15)),
            max_llm_calls=int(ceil_cfg.get("max_llm_calls", 12)),
            max_nli_ops=int(ceil_cfg.get("max_nli_ops", 40)),
            max_wall_clock_s=60.0,
            use_cache=True,
        )

    def _effective_cfg(self) -> Dict[str, Any]:
        """Build runtime config dict merged from frozen configs/adaptive.yaml and active UI settings."""
        cfg = copy.deepcopy(self._base_cfg)
        model_cfg = cfg.setdefault("model", {})
        model_cfg["name"] = self.settings.model_name
        # reasoning_effort is specific to reasoning models like gpt-oss / qwen-qwq; omit on standard models
        if "gpt-oss" not in self.settings.model_name.lower() and "qwen" not in self.settings.model_name.lower():
            model_cfg.pop("reasoning_effort", None)

        cfg.setdefault("retrieval", {})["method"] = self.settings.retriever_method
        nli_cfg = cfg.setdefault("nli", {})
        nli_cfg["theta_s"] = self.settings.theta_s
        nli_cfg["theta_c"] = self.settings.theta_c
        nli_cfg["verification_mode"] = self.settings.verification_mode

        ep_cfg = cfg.setdefault("epistemic", {})
        ep_cfg["theta_fast"] = self.settings.theta_fast
        ep_cfg["theta_gap"] = self.settings.theta_gap
        ep_cfg["theta_abs"] = self.settings.theta_abs
        ep_cfg["theta_contradiction"] = self.settings.theta_contradiction

        ceil_cfg = cfg.setdefault("adaptive_budget", {}).setdefault("emergency_ceilings", {})
        ceil_cfg["max_reasoning_hops"] = self.settings.max_reasoning_hops
        ceil_cfg["max_sc_samples"] = self.settings.max_sc_samples
        ceil_cfg["max_pool_size"] = self.settings.max_pool_size
        ceil_cfg["max_llm_calls"] = self.settings.max_llm_calls
        ceil_cfg["max_nli_ops"] = self.settings.max_nli_ops
        ceil_cfg["max_wall_clock_s"] = self.settings.max_wall_clock_s
        return cfg

    def _get_embedder(self, method: str) -> Embedder:
        key = MODEL_ALIASES.get(method.lower(), method)
        if key not in self._embedders:
            self._embedders[key] = Embedder(key)
        return self._embedders[key]

    def _get_nli(self) -> NLI:
        if self._nli is None:
            nli_cfg = self._base_cfg.get("nli", {})
            nli = NLI(
                name=nli_cfg.get("model", "cross-encoder/nli-deberta-v3-base"),
                window=int(nli_cfg.get("window", 2)),
                batch=int(nli_cfg.get("batch", 16)),
            )
            # Isolate web app NLI memoization from frozen/research results/nli_memo.pkl
            WEB_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            nli.memo_path = WEB_CACHE_DIR / "nli_memo.pkl"
            nli.memo = {}
            if nli.memo_path.exists():
                import pickle
                try:
                    with open(nli.memo_path, "rb") as mf:
                        nli.memo = pickle.load(mf)
                except Exception:
                    nli.memo = {}
            self._nli = nli
        return self._nli

    def _all_passages(self) -> List[Dict[str, Any]]:
        passages: List[Dict[str, Any]] = []
        for doc_id in self.doc_order:
            doc = self.documents.get(doc_id)
            if doc:
                for chunk in doc.chunks:
                    passages.append(chunk.to_retriever_passage())
        return passages

    def _rebuild_index(self) -> None:
        """Rebuild active retriever index across all currently uploaded documents."""
        passages = self._all_passages()
        self.chunks_by_id = {}
        self.chunks_by_title = {}
        for doc_id in self.doc_order:
            doc = self.documents.get(doc_id)
            if doc:
                for chunk in doc.chunks:
                    self.chunks_by_id[chunk.passage_id] = chunk
                    self.chunks_by_title[chunk.title] = chunk

        if not passages:
            self.retriever = None
            return

        method = self.settings.retriever_method.lower()
        if method == "bm25":
            self.retriever = BM25Retriever(passages)
        else:
            emb = self._get_embedder(method)
            self.retriever = Retriever(passages, emb)

    def _ensure_env_loaded(self) -> None:
        """Ensure GROQ_API_KEY from repo .env is loaded regardless of launch working directory."""
        if not os.environ.get("GROQ_API_KEY", "").strip() and ENV_FILE_PATH.exists():
            load_dotenv(dotenv_path=ENV_FILE_PATH, override=False)

    def get_health(self) -> Dict[str, Any]:
        self._ensure_env_loaded()
        groq_ok = bool(os.environ.get("GROQ_API_KEY", "").strip())
        return {
            "status": "ok",
            "groq_configured": groq_ok,
            "model_name": self.settings.model_name,
            "nli_model": self._base_cfg.get("nli", {}).get("model", "cross-encoder/nli-deberta-v3-base"),
            "nli_loaded": self._nli is not None,
            "embedders_loaded": list(self._embedders.keys()),
            "settings": self.settings.model_dump(),
        }

    def get_corpus_status(self) -> CorpusStatus:
        with self._lock:
            docs = [self.documents[did].to_summary_dict() for did in self.doc_order if did in self.documents]
            total_chunks = sum(d["chunk_count"] for d in docs)
            total_words = sum(d["word_count"] for d in docs)
            return CorpusStatus(
                documents=[DocumentSummary(**d) for d in docs],
                total_docs=len(docs),
                total_chunks=total_chunks,
                total_words=total_words,
                retriever_method=self.settings.retriever_method,
                index_ready=self.retriever is not None and total_chunks > 0,
            )

    def update_settings(self, req: SettingsUpdateRequest) -> EngineSettings:
        with self._lock:
            prev_settings = self.settings
            prev_method = self.settings.retriever_method
            updates = req.model_dump(exclude_none=True)
            if "model_name" in updates:
                mn = str(updates["model_name"]).strip()
                if not mn:
                    raise ValueError("model_name cannot be empty.")
                updates["model_name"] = mn
            if "retriever_method" in updates:
                m = str(updates["retriever_method"]).lower().strip()
                if m not in self.VALID_RETRIEVERS:
                    raise ValueError(f"Invalid retriever_method '{m}'. Choose from {sorted(self.VALID_RETRIEVERS)}")
                updates["retriever_method"] = m
            if "verification_mode" in updates:
                vm = str(updates["verification_mode"]).lower().strip()
                if vm not in ("safe", "lexical_prefilter"):
                    raise ValueError("verification_mode must be 'safe' or 'lexical_prefilter'")
                updates["verification_mode"] = vm

            self.settings = self.settings.model_copy(update=updates)
            if self.settings.retriever_method != prev_method and self.documents:
                try:
                    self._rebuild_index()
                except Exception as exc:
                    self.settings = prev_settings
                    raise RuntimeError(
                        f"Failed to switch retriever to '{self.settings.retriever_method}': {exc}"
                    ) from exc
            return self.settings

    def reset_settings(self) -> EngineSettings:
        with self._lock:
            prev_settings = self.settings
            prev_method = self.settings.retriever_method
            self.settings = self._settings_from_cfg(self._base_cfg)
            if self.settings.retriever_method != prev_method and self.documents:
                try:
                    self._rebuild_index()
                except Exception as exc:
                    self.settings = prev_settings
                    raise RuntimeError(
                        f"Failed to reset retriever to '{self.settings.retriever_method}': {exc}"
                    ) from exc
            return self.settings

    def start_upload_job(self, files_payload: List[Tuple[str, bytes]]) -> UploadJobStatus:
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        job = UploadJobStatus(
            job_id=job_id,
            stage="queued",
            percent=5,
            total_files=len(files_payload),
            message=f"Queued {len(files_payload)} file(s) for extraction...",
        )
        with self._lock:
            self._jobs[job_id] = job

        t = threading.Thread(target=self._run_upload_job, args=(job_id, files_payload), daemon=True)
        t.start()
        return job

    def _run_upload_job(self, job_id: str, files_payload: List[Tuple[str, bytes]]) -> None:
        added_docs: List[UploadedDocument] = []
        total = max(1, len(files_payload))
        try:
            for idx, (fname, raw_bytes) in enumerate(files_payload):
                with self._lock:
                    job = self._jobs[job_id]
                    job.stage = "extracting"
                    job.current_file = fname
                    job.processed_files = idx
                    job.percent = min(75, 10 + int((idx / total) * 60))
                    job.message = f"Extracting & chunking {fname} ({idx + 1}/{total})..."

                now_iso = datetime.now(timezone.utc).isoformat()
                doc = ingest_document(fname, raw_bytes, uploaded_at=now_iso)
                added_docs.append(doc)

                with self._lock:
                    job = self._jobs[job_id]
                    job.stage = "chunking"
                    job.processed_files = idx + 1
                    job.chunks_created += doc.chunk_count
                    job.percent = min(80, 15 + int(((idx + 1) / total) * 65))
                    job.message = f"Cleaned & chunked {fname} ({doc.chunk_count} chunks)."

            with self._lock:
                job = self._jobs[job_id]
                job.stage = "indexing"
                job.percent = 88
                job.message = f"Building {self.settings.retriever_method.upper()} retrieval index..."

                for doc in added_docs:
                    self.documents[doc.doc_id] = doc
                    self.doc_order.append(doc.doc_id)

                self._rebuild_index()
                corpus = self.get_corpus_status()
                job.stage = "completed"
                job.percent = 100
                job.done = True
                job.current_file = None
                job.added_documents = [DocumentSummary(**d.to_summary_dict()) for d in added_docs]
                job.corpus = corpus
                job.message = f"Indexed {len(added_docs)} file(s) into {job.chunks_created} chunks."

        except Exception as exc:
            with self._lock:
                job = self._jobs[job_id]
                job.stage = "failed"
                job.done = True
                job.error = str(exc)
                job.message = f"Ingestion failed: {exc}"

    def get_job_status(self, job_id: str) -> Optional[UploadJobStatus]:
        with self._lock:
            return self._jobs.get(job_id)

    def load_sample_corpus(self) -> CorpusStatus:
        with self._lock:
            now_iso = datetime.now(timezone.utc).isoformat()
            existing_names = {self.documents[d].filename for d in self.doc_order if d in self.documents}
            for fname, text in SAMPLE_DEMO_DOCUMENTS:
                if fname in existing_names:
                    continue
                doc = ingest_document(fname, text.encode("utf-8"), uploaded_at=now_iso)
                self.documents[doc.doc_id] = doc
                self.doc_order.append(doc.doc_id)
            self._rebuild_index()
            return self.get_corpus_status()

    def ingest_pasted_text(
        self,
        title: Optional[str],
        content: str,
        fmt: str = "txt",
    ) -> CorpusStatus:
        """Ingest copy-pasted text through the same cleaning, chunking, and indexing pipeline."""
        clean_content = content.strip()
        if not clean_content:
            raise ValueError("Pasted text cannot be empty.")

        ext = fmt.lower().strip().lstrip(".")
        if ext not in ("txt", "md", "json", "csv"):
            raise ValueError("Format must be one of: txt, md, json, csv.")

        raw_title = (title or "").strip()
        if raw_title:
            safe_stem = re.sub(r'[<>:"/\\|?*]+', "_", raw_title).strip(" ._")
            if safe_stem.lower().endswith(f".{ext}"):
                fname = safe_stem
            else:
                fname = f"{safe_stem or 'pasted_note'}.{ext}"
        else:
            with self._lock:
                idx = sum(
                    1
                    for d in self.documents.values()
                    if d.filename.startswith("pasted_note_")
                ) + 1
            fname = f"pasted_note_{idx}.{ext}"

        now_iso = datetime.now(timezone.utc).isoformat()
        doc = ingest_document(fname, clean_content.encode("utf-8"), uploaded_at=now_iso)

        with self._lock:
            self.documents[doc.doc_id] = doc
            self.doc_order.append(doc.doc_id)
            self._rebuild_index()
            return self.get_corpus_status()

    def get_document_chunks(self, doc_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            doc = self.documents.get(doc_id)
            if not doc:
                raise KeyError(f"Document '{doc_id}' not found")
            return [
                {
                    "passage_id": c.passage_id,
                    "paragraph_idx": c.paragraph_idx,
                    "title": c.title,
                    "page": c.page,
                    "section": c.section,
                    "word_count": c.word_count,
                    "sentences": c.sentences,
                    "text": c.text,
                }
                for c in doc.chunks
            ]

    def delete_document(self, doc_id: str) -> CorpusStatus:
        with self._lock:
            if doc_id not in self.documents:
                raise KeyError(f"Document '{doc_id}' not found")
            del self.documents[doc_id]
            self.doc_order = [d for d in self.doc_order if d != doc_id]
            self._rebuild_index()
            return self.get_corpus_status()

    def clear_corpus(self, clear_history: bool = False) -> CorpusStatus:
        with self._lock:
            self.documents.clear()
            self.doc_order.clear()
            self.chunks_by_id.clear()
            self.chunks_by_title.clear()
            self.retriever = None
            if clear_history:
                self.qa_history.clear()
                self.executions.clear()
            return self.get_corpus_status()

    def clear_history(self) -> None:
        with self._lock:
            self.qa_history.clear()
            self.executions.clear()

    def _prepare_qa_context(self, question: str) -> Tuple[str, Any, Dict[str, Any], EngineSettings, Dict[str, DocumentChunk], Dict[str, DocumentChunk]]:
        q = question.strip()
        if not q:
            raise ValueError("Question cannot be empty.")

        with self._lock:
            if self.retriever is None or not self.documents:
                raise ValueError("No documents are currently indexed. Please upload at least one document first.")
            retriever = self.retriever
            cfg = self._effective_cfg()
            settings_snapshot = self.settings.model_copy()
            chunks_by_id = dict(self.chunks_by_id)
            chunks_by_title = dict(self.chunks_by_title)

        self._ensure_env_loaded()
        if not os.environ.get("GROQ_API_KEY", "").strip():
            raise RuntimeError(
                "GROQ_API_KEY is not configured. Set GROQ_API_KEY in .env or your environment before asking questions."
            )
        return q, retriever, cfg, settings_snapshot, chunks_by_id, chunks_by_title

    def _run_execution_sync(
        self,
        q: str,
        execution_id: str,
        rec: ExecutionRecord,
        retriever: Any,
        cfg: Dict[str, Any],
        settings_snapshot: EngineSettings,
        chunks_by_id: Dict[str, DocumentChunk],
        chunks_by_title: Dict[str, DocumentChunk],
    ) -> Dict[str, Any]:
        WEB_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        llm = LLM(
            cfg,
            use_cache=settings_snapshot.use_cache,
            namespace="web_demo_v1",
            cache_path=str(WEB_CACHE_DIR / "llm_cache.sqlite"),
        )
        tracker = Tracker()
        model_name = str(cfg.get("model", {}).get("name", "openai/gpt-oss-20b"))
        ctx = ExecutionContextState(
            emit=rec.add_event,
            total_corpus_chunks=len(chunks_by_id),
            retriever_method=settings_snapshot.retriever_method,
            model_name=model_name,
        )

        try:
            with self._engine_lock:
                nli = self._get_nli()
                ceilings = EmergencyCeilings.from_config(cfg)
                engine = InstrumentedAdaptiveERAGEngine(
                    ctx=ctx,
                    answer_temperature=settings_snapshot.answer_temperature,
                    sc_temperature=settings_snapshot.sc_temperature,
                    ceilings=ceilings,
                    theta_fast=settings_snapshot.theta_fast,
                    theta_gap=settings_snapshot.theta_gap,
                    theta_abs=settings_snapshot.theta_abs,
                    theta_contradiction=settings_snapshot.theta_contradiction,
                    theta_s=settings_snapshot.theta_s,
                    theta_c=settings_snapshot.theta_c,
                    verification_mode=settings_snapshot.verification_mode,
                )

                runner_item = {
                    "id": execution_id,
                    "_id": execution_id,
                    "dataset": "uploaded_documents",
                    "question": q,
                    "answer": "",
                }

                t0 = time.perf_counter()
                trace: AdaptiveExecutionTrace = engine.run(
                    item=runner_item,
                    retriever=retriever,
                    llm=llm,
                    nli=nli,
                    cfg=cfg,
                    tracker=tracker,
                    retriever_name=settings_snapshot.retriever_method,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                nli._save_memo()
        except Exception as exc:
            rec.mark_failed(str(exc))
            raise
        finally:
            llm.close()

        result = self._format_trace_response(
            trace=trace,
            tracker=tracker,
            elapsed_ms=elapsed_ms,
            chunks_by_id=chunks_by_id,
            chunks_by_title=chunks_by_title,
            settings_snapshot=settings_snapshot,
        )
        result["execution_id"] = execution_id
        result["events"] = list(rec.events)

        with self._lock:
            self.qa_history.append(result)
        rec.mark_completed(result)
        return result

    def start_live_execution(self, question: str) -> Dict[str, Any]:
        """Register an execution ID immediately and run E-RAG Adaptive in a background thread."""
        q, retriever, cfg, settings_snapshot, chunks_by_id, chunks_by_title = self._prepare_qa_context(question)
        execution_id = f"exec_{uuid.uuid4().hex[:10]}"
        model_name = str(cfg.get("model", {}).get("name", "openai/gpt-oss-20b"))
        rec = self.executions.create(
            execution_id=execution_id,
            question=q,
            retriever_method=settings_snapshot.retriever_method,
            model_name=model_name,
        )

        def _worker() -> None:
            try:
                self._run_execution_sync(
                    q=q,
                    execution_id=execution_id,
                    rec=rec,
                    retriever=retriever,
                    cfg=cfg,
                    settings_snapshot=settings_snapshot,
                    chunks_by_id=chunks_by_id,
                    chunks_by_title=chunks_by_title,
                )
            except Exception:
                # Failure already recorded on `rec` via mark_failed()
                pass

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        return {
            "execution_id": execution_id,
            "question": q,
            "status": "running",
        }

    def ask_question(self, question: str) -> Dict[str, Any]:
        """Run the actual E-RAG Adaptive engine synchronously while recording full live events."""
        q, retriever, cfg, settings_snapshot, chunks_by_id, chunks_by_title = self._prepare_qa_context(question)
        execution_id = f"exec_{uuid.uuid4().hex[:10]}"
        model_name = str(cfg.get("model", {}).get("name", "openai/gpt-oss-20b"))
        rec = self.executions.create(
            execution_id=execution_id,
            question=q,
            retriever_method=settings_snapshot.retriever_method,
            model_name=model_name,
        )
        return self._run_execution_sync(
            q=q,
            execution_id=execution_id,
            rec=rec,
            retriever=retriever,
            cfg=cfg,
            settings_snapshot=settings_snapshot,
            chunks_by_id=chunks_by_id,
            chunks_by_title=chunks_by_title,
        )

    def _format_trace_response(
        self,
        trace: AdaptiveExecutionTrace,
        tracker: Tracker,
        elapsed_ms: float,
        chunks_by_id: Dict[str, DocumentChunk],
        chunks_by_title: Dict[str, DocumentChunk],
        settings_snapshot: EngineSettings,
    ) -> Dict[str, Any]:
        """Enrich AdaptiveExecutionTrace with document provenance and clean UI-ready structures."""
        abstained = bool(trace.abstained or is_unknown(trace.prediction))
        display_answer = "Unknown" if abstained else trace.prediction

        graph_snap = trace.graph_snapshot or {"claims": [], "evidence": [], "edges": []}
        raw_claims = graph_snap.get("claims", [])
        raw_evidence = graph_snap.get("evidence", [])
        raw_edges = graph_snap.get("edges", [])

        # Map evidence_id (passage_key) -> EvidenceNode & chunk metadata
        ev_by_id: Dict[str, Dict[str, Any]] = {e["id"]: e for e in raw_evidence}

        # Map passage title -> chunk metadata for full source traceability
        def _chunk_meta_for_title(title: str, passage_id: Optional[str] = None) -> Dict[str, Any]:
            ch = None
            if passage_id and passage_id in chunks_by_id:
                ch = chunks_by_id[passage_id]
            elif title in chunks_by_title:
                ch = chunks_by_title[title]
            if ch:
                return {
                    "doc_id": ch.doc_id,
                    "filename": ch.filename,
                    "file_type": ch.file_type,
                    "page": ch.page,
                    "section": ch.section,
                    "chunk_index": ch.paragraph_idx + 1,
                    "passage_id": ch.passage_id,
                    "sentences": ch.sentences,
                    "full_text": ch.text,
                }
            return {
                "doc_id": None,
                "filename": title,
                "file_type": "text",
                "page": None,
                "section": None,
                "chunk_index": None,
                "passage_id": passage_id,
                "sentences": [],
                "full_text": "",
            }

        # Build enriched pool evidence list (preserving retrieval order)
        pool_evidence: List[Dict[str, Any]] = []
        seen_pool_titles = set()
        for p in trace.pool_passages:
            title = p.get("title", "")
            pid = p.get("passage_id")
            meta = _chunk_meta_for_title(title, pid)
            # Find matching NLI graph evidence node if verified
            matched_ev_nodes = [e for e in raw_evidence if e.get("title") == title]
            ev_node = matched_ev_nodes[0] if matched_ev_nodes else None
            seen_pool_titles.add(title)
            pool_evidence.append({
                "passage_id": pid,
                "paragraph_idx": p.get("paragraph_idx"),
                "title": title,
                "evidence_id": ev_node["id"] if ev_node else pid,
                "filename": meta["filename"],
                "file_type": meta["file_type"],
                "page": meta["page"],
                "section": meta["section"],
                "chunk_index": meta["chunk_index"],
                "text": ev_node["text"] if ev_node and ev_node.get("text") else meta["full_text"],
                "sentences": meta["sentences"],
                "verified_in_nli": ev_node is not None,
            })

        # Add any compositional joint evidence nodes if present
        for e in raw_evidence:
            if e.get("source_retriever") == "compositional_joint" and e.get("title") not in seen_pool_titles:
                pool_evidence.append({
                    "passage_id": e["id"],
                    "paragraph_idx": None,
                    "title": e["title"],
                    "evidence_id": e["id"],
                    "filename": "Compositional Synthesis",
                    "file_type": "synthesis",
                    "page": None,
                    "section": "Joint Ancestor Evidence",
                    "chunk_index": None,
                    "text": e.get("text", ""),
                    "sentences": [e.get("text", "")],
                    "verified_in_nli": True,
                })

        # Enrich atomic claims with dependencies & supporting/contradicting links
        claim_details_map = trace.epistemic_state.get("claim_confidence_details", {})
        claims_enriched: List[Dict[str, Any]] = []
        for c in raw_claims:
            cid = c["id"]
            depends_on = [
                edge["target"]
                for edge in raw_edges
                if edge["source"] == cid and edge["type"] == "DEPENDS_ON"
            ]
            sup_links = [
                {
                    "evidence_id": edge["source"],
                    "title": ev_by_id.get(edge["source"], {}).get("title", edge["source"]),
                    "score": float(edge["weight"]),
                }
                for edge in raw_edges
                if edge["target"] == cid and edge["type"] == "SUPPORTS"
            ]
            con_links = [
                {
                    "evidence_id": edge["source"],
                    "title": ev_by_id.get(edge["source"], {}).get("title", edge["source"]),
                    "score": float(edge["weight"]),
                }
                for edge in raw_edges
                if edge["target"] == cid and edge["type"] == "CONTRADICTS"
            ]
            detail = claim_details_map.get(cid, {})
            claims_enriched.append({
                "id": cid,
                "text": c["text"],
                "claim_type": c.get("claim_type", "atomic"),
                "is_answer_bearing": bool(c.get("is_answer_bearing")),
                "status": c.get("status", "unverified"),
                "c0": float(c.get("c0", 0.5)),
                "conf": float(c.get("conf", 0.5)),
                "eff": float(c.get("eff", 0.5)),
                "raw_logit": float(detail.get("raw_logit", c.get("raw_logit", 0.0))),
                "missing_deps": bool(c.get("missing_deps", False)),
                "declared_missing_ids": c.get("declared_missing_ids", []),
                "depends_on": depends_on,
                "supporting_evidence": sup_links,
                "contradicting_evidence": con_links,
            })

        # Enrich NLI audit log with passage title for readable UI table
        raw_audit = trace.adaptive_decisions.get("nli_audit_log", [])
        nli_audit_enriched: List[Dict[str, Any]] = []
        for entry in raw_audit:
            pkey = entry.get("passage_key", "")
            ev_node = ev_by_id.get(pkey)
            p_title = ev_node.get("title") if ev_node else pkey.split("#")[0]
            enriched_entry = dict(entry)
            enriched_entry["passage_title"] = p_title
            nli_audit_enriched.append(enriched_entry)

        sc_samples = int(trace.budget_trace.get("sc_samples", 0))
        sc_stop_reason = trace.adaptive_decisions.get("sc_stop_reason", "not_evaluated")
        sc_triggered = sc_samples > 0

        budget_trace = dict(trace.budget_trace)
        if not budget_trace.get("wall_clock_ms"):
            budget_trace["wall_clock_ms"] = elapsed_ms
        budget_trace["cache_hits"] = tracker.cache_hits
        budget_trace["api_latency_s"] = round(tracker.latency, 3)

        return {
            "question_id": trace.question_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "question": trace.question,
            "final_answer": display_answer,
            "raw_prediction": trace.prediction,
            "draft_answer": trace.draft_answer,
            "abstained": abstained,
            "completed_by_evidence": bool(trace.completed_by_evidence),
            "output_reason": trace.output_reason,
            "stop_reason": trace.stop_reason,
            "retriever": trace.retriever,
            "total_hops": trace.total_hops,
            "self_consistency": {
                "triggered": sc_triggered,
                "samples_allocated": sc_samples,
                "stop_reason": sc_stop_reason,
            },
            "query_profile": trace.query_profile,
            "epistemic_state": trace.epistemic_state,
            "claims": claims_enriched,
            "evidence_sources": pool_evidence,
            "graph_snapshot": graph_snap,
            "hop_decisions": trace.adaptive_decisions.get("hop_decisions", []),
            "dynamic_k_per_retrieval": trace.adaptive_decisions.get("dynamic_k_per_retrieval", []),
            "nli_summary": {
                "pairs_verified": trace.adaptive_decisions.get("nli_pairs_verified", 0),
                "pairs_skipped": trace.adaptive_decisions.get("nli_pairs_skipped", 0),
                "audit_log": nli_audit_enriched,
            },
            "budget_trace": budget_trace,
            "settings_used": settings_snapshot.model_dump(),
        }
