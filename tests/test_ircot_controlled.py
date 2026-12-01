"""Unit tests for Phase 5: Validated IRCoT-Controlled Baseline Comparator."""

from typing import Any, Dict, List
import yaml
import pytest

from src.adaptive.ircot_controlled import IRCoTControlledRunner
from src.llm.client import Tracker


class MockIRCoTLLM:
    def __init__(self, responses: List[str]):
        self.responses = list(responses)
        self.call_kwargs: List[Dict[str, Any]] = []

    def chat(self, messages: List[Dict[str, str]], tracker: Tracker, **kwargs) -> str:
        self.call_kwargs.append(kwargs)
        if tracker is not None:
            tracker.llm_calls += 1
            tracker.in_tokens += 150
            tracker.out_tokens += 30
        if self.responses:
            return self.responses.pop(0)
        return ""


class MockIRCoTRetriever:
    def __init__(self, batches: List[List[Dict[str, Any]]]):
        self.batches = list(batches)
        self.queries: List[str] = []

    def search(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        self.queries.append(query)
        if self.batches:
            return self.batches.pop(0)[:k]
        return []


def test_ircot_controlled_from_config():
    with open("configs/adaptive.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    runner = IRCoTControlledRunner.from_config(cfg)
    assert runner.step_max_tokens == 768
    assert runner.max_steps == 4
    assert runner.pool_cap == 12
    assert runner.empty_step_retries == 1


def test_ircot_controlled_interleaving_and_prefix_stop():
    retriever = MockIRCoTRetriever([
        [{"title": "Inception", "sentences": ["Inception was directed by Christopher Nolan."]}],
        [{"title": "Christopher Nolan", "sentences": ["Christopher Nolan was born in London."]}],
    ])
    llm = MockIRCoTLLM([
        "Inception was directed by Christopher Nolan.",
        "So the answer is: London.",
        "London",
    ])

    runner = IRCoTControlledRunner(k=3, max_steps=4, step_max_tokens=768)
    item = {"id": "q1", "question": "Where was the director of Inception born?", "answer": "London"}
    trace = runner.run(item, retriever, llm, retriever_name="bm25")

    assert trace.system == "ircot_controlled"
    assert trace.prediction == "London"
    assert trace.stop_reason == "answer_prefix_reached"
    assert trace.total_hops == 1
    assert len(trace.steps) == 2
    assert trace.budget_trace["llm_calls"] == 3
    assert trace.budget_trace["retrieval_ops"] == 2
    assert trace.budget_trace["api_cost_usd"] > 0.0
    assert llm.call_kwargs[0]["max_tokens"] == 768


def test_ircot_controlled_empty_step_retry_remediates_truncation():
    """Verify F-07 safeguard: empty reasoning step triggers 1 retry at >=1024 tokens."""
    retriever = MockIRCoTRetriever([
        [{"title": "Doc1", "sentences": ["Fact 1."]}],
        [{"title": "Doc2", "sentences": ["Fact 2."]}],
    ])
    llm = MockIRCoTLLM([
        "",  # Simulate truncated empty output on first attempt
        "Doc1 links to Doc2.",  # Retry succeeds!
        "So the answer is: Target.",
        "Target",
    ])

    runner = IRCoTControlledRunner(step_max_tokens=768, empty_step_retries=1)
    trace = runner.run({"id": "q_retry", "question": "Q?", "answer": "Target"}, retriever, llm)

    assert trace.prediction == "Target"
    assert trace.stop_reason == "answer_prefix_reached"
    assert trace.budget_trace["empty_step_retries"] == 1
    assert trace.budget_trace["empty_step_halts"] == 0
    assert llm.call_kwargs[1]["max_tokens"] == 1024


def test_ircot_controlled_persistent_empty_logs_halt():
    """If retry also returns empty, halt is explicitly logged (never silently hidden)."""
    retriever = MockIRCoTRetriever([[{"title": "Doc1", "sentences": ["Text."]}]])
    llm = MockIRCoTLLM(["", "", "unknown"])

    runner = IRCoTControlledRunner(step_max_tokens=768, empty_step_retries=1)
    trace = runner.run({"id": "q_halt", "question": "Q?", "answer": "A"}, retriever, llm)

    assert trace.stop_reason == "empty_step_halt"
    assert trace.budget_trace["empty_step_retries"] == 1
    assert trace.budget_trace["empty_step_halts"] == 1


def test_ircot_controlled_deduplicates_by_title_and_text_identity():
    """Distinct passages sharing the same Wikipedia title (2Wiki/MuSiQue) must NOT be dropped."""
    retriever = MockIRCoTRetriever([
        [{"title": "Paris", "sentences": ["Paris is the capital of France."]}],
        [
            {"title": "Paris", "sentences": ["Paris is the capital of France."]},  # Exact duplicate
            {"title": "Paris", "sentences": ["Paris hosted the 1924 Summer Olympics."]},  # Distinct text!
        ],
    ])
    llm = MockIRCoTLLM([
        "Paris hosted the Olympics.",
        "So the answer is: 1924.",
        "1924",
    ])
    runner = IRCoTControlledRunner(k=3, max_steps=4)
    trace = runner.run({"id": "q_dedup", "question": "When did Paris host Olympics?", "answer": "1924"}, retriever, llm)

    assert trace.budget_trace["pool_size"] == 2

