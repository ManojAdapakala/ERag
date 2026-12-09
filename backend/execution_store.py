"""Thread-safe execution registry and SSE event store for Live Process Visualization."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import threading
import time
from typing import Any, Dict, List, Optional


@dataclass
class ExecutionRecord:
    """Stores live and historical events plus final trace for a single question execution."""
    execution_id: str
    question: str
    retriever_method: str
    model_name: str
    created_at: str
    start_perf: float
    status: str = "running"  # running | completed | failed
    events: List[Dict[str, Any]] = field(default_factory=list)
    trace: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    condition: threading.Condition = field(default_factory=threading.Condition)

    def add_event(self, event: Dict[str, Any]) -> Dict[str, Any]:
        with self.condition:
            seq = len(self.events) + 1
            elapsed_ms = max(0.0, (time.perf_counter() - self.start_perf) * 1000.0)
            enriched = {
                "seq": seq,
                "execution_id": self.execution_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "elapsed_ms": round(elapsed_ms, 2),
                **event,
            }
            self.events.append(enriched)
            self.condition.notify_all()
            return enriched

    def mark_completed(self, trace: Dict[str, Any]) -> None:
        with self.condition:
            self.trace = trace
            self.status = "completed"
            self.condition.notify_all()

    def mark_failed(self, error_msg: str) -> None:
        with self.condition:
            self.error = error_msg
            self.status = "failed"
            self.condition.notify_all()

    def to_summary(self) -> Dict[str, Any]:
        tr = self.trace or {}
        bt = tr.get("budget_trace") or {}
        es = tr.get("epistemic_state") or {}
        return {
            "execution_id": self.execution_id,
            "question": self.question,
            "retriever_method": self.retriever_method,
            "model_name": self.model_name,
            "created_at": self.created_at,
            "status": self.status,
            "event_count": len(self.events),
            "final_answer": tr.get("final_answer"),
            "abstained": tr.get("abstained"),
            "answer_confidence": es.get("answer_confidence"),
            "total_hops": tr.get("total_hops"),
            "wall_clock_ms": bt.get("wall_clock_ms"),
            "stop_reason": tr.get("stop_reason"),
            "error": self.error,
        }

    def to_detail(self) -> Dict[str, Any]:
        return {
            **self.to_summary(),
            "events": list(self.events),
            "trace": self.trace,
        }


class ExecutionStore:
    """In-memory ring buffer storing recent live and completed E-RAG Adaptive executions."""

    def __init__(self, max_records: int = 50) -> None:
        self._lock = threading.RLock()
        self._records: Dict[str, ExecutionRecord] = {}
        self._order: List[str] = []
        self._max_records = max_records

    def create(
        self,
        execution_id: str,
        question: str,
        retriever_method: str,
        model_name: str,
    ) -> ExecutionRecord:
        rec = ExecutionRecord(
            execution_id=execution_id,
            question=question,
            retriever_method=retriever_method,
            model_name=model_name,
            created_at=datetime.now(timezone.utc).isoformat(),
            start_perf=time.perf_counter(),
        )
        with self._lock:
            self._records[execution_id] = rec
            self._order.append(execution_id)
            while len(self._order) > self._max_records:
                oldest = self._order.pop(0)
                self._records.pop(oldest, None)
        return rec

    def get(self, execution_id: str) -> Optional[ExecutionRecord]:
        with self._lock:
            return self._records.get(execution_id)

    def list_summaries(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                self._records[eid].to_summary()
                for eid in reversed(self._order)
                if eid in self._records
            ]

    def clear(self) -> None:
        with self._lock:
            self._records.clear()
            self._order.clear()
