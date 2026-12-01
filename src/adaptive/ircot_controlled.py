"""Phase 5: Validated IRCoT-Controlled Baseline Comparator.

Implements the controlled adaptation of Interleaving Retrieval with Chain-of-Thought
Reasoning (Trivedi et al., ACL 2023) with:
- Remediation of F-07 (`step_max_tokens=768` vs historical `256` to prevent reasoning-token truncation)
- Explicit empty-step retry and telemetry (never silently swallowing truncation)
- Order-preserving passage identity deduplication supporting multi-dataset schemas
- Comparable corpus access, retrieval methods, LLM prompts, and budget/cost logging
"""

from dataclasses import dataclass, field
import hashlib
import time
from typing import Any, Dict, List, Optional, Set

from src.llm.client import Tracker
from src.llm.prompts import answer_messages, context_block


STEP_SYSTEM = (
    "You are solving a multi-hop question step by step. You get the question, "
    "retrieved paragraphs and the reasoning so far. Write ONLY the next single reasoning sentence. "
    "If you can now answer, write a sentence that begins exactly with 'So the answer is:'."
)


@dataclass
class IRCoTExecutionTrace:
    """Standardized execution trace matching AdaptiveExecutionTrace comparability fields."""
    question_id: str
    dataset: str
    system: str = "ircot_controlled"
    retriever: str = "dense"
    question: str = ""
    gold_answer: str = ""
    prediction: str = ""
    abstained: bool = False
    stop_reason: str = "max_steps_reached"
    total_hops: int = 0
    steps: List[str] = field(default_factory=list)
    pool_titles: List[str] = field(default_factory=list)
    pool_passages: List[Dict[str, Any]] = field(default_factory=list)
    budget_trace: Dict[str, Any] = field(default_factory=dict)
    deviations_metadata: Dict[str, Any] = field(default_factory=dict)


class IRCoTControlledRunner:
    """Validated IRCoT-Controlled baseline sharing corpus, retriever, and LLM interfaces."""

    DEFAULT_PROMPT_PRICE_PER_M = 0.15
    DEFAULT_COMPLETION_PRICE_PER_M = 0.60

    def __init__(
        self,
        k: int = 3,
        max_steps: int = 4,
        pool_cap: int = 12,
        step_max_tokens: int = 768,
        answer_max_tokens: int = 1024,
        empty_step_retries: int = 1,
        temperature: float = 0.0,
        prompt_price_per_m: float = DEFAULT_PROMPT_PRICE_PER_M,
        completion_price_per_m: float = DEFAULT_COMPLETION_PRICE_PER_M,
    ):
        self.k = k
        self.max_steps = max_steps
        self.pool_cap = pool_cap
        self.step_max_tokens = step_max_tokens
        self.answer_max_tokens = answer_max_tokens
        self.empty_step_retries = empty_step_retries
        self.temperature = temperature
        self.prompt_price = prompt_price_per_m
        self.completion_price = completion_price_per_m

    @classmethod
    def from_config(cls, cfg: Optional[Dict[str, Any]]) -> "IRCoTControlledRunner":
        """Instantiate IRCoTControlledRunner from centralized configuration."""
        if not cfg:
            return cls()
        ic = cfg.get("ircot", {})
        mc = cfg.get("model", {})
        return cls(
            k=ic.get("k", 3),
            max_steps=ic.get("max_steps", 4),
            pool_cap=ic.get("pool_cap", 12),
            step_max_tokens=ic.get("step_max_tokens", 768),
            answer_max_tokens=ic.get("answer_max_tokens", 1024),
            empty_step_retries=ic.get("empty_step_retries", 1),
            temperature=ic.get("temperature", 0.0),
            prompt_price_per_m=mc.get("prompt_price_per_m_usd", cls.DEFAULT_PROMPT_PRICE_PER_M),
            completion_price_per_m=mc.get("completion_price_per_m_usd", cls.DEFAULT_COMPLETION_PRICE_PER_M),
        )

    @staticmethod
    def _passage_identity(p: Dict[str, Any]) -> str:
        """Compute unique passage identity from title + text so distinct chunks aren't conflated."""
        title = str(p.get("title", "")).strip()
        sents = p.get("sentences")
        text = " ".join(str(s).strip() for s in sents) if isinstance(sents, list) else str(p.get("text", "")).strip()
        return hashlib.md5(f"{title}||{text}".encode("utf-8")).hexdigest()

    def _next_step(
        self,
        llm: Any,
        question: str,
        pool: List[Dict[str, Any]],
        steps: List[str],
        tracker: Tracker,
        max_tokens: int,
    ) -> str:
        """Generate next single CoT reasoning sentence."""
        user = (
            f"Question: {question}\n\nParagraphs:\n{context_block(pool)}\n\n"
            f"Reasoning so far: {' '.join(steps) if steps else '(none)'}\n\nNext sentence:"
        )
        msgs = [
            {"role": "system", "content": STEP_SYSTEM},
            {"role": "user", "content": user},
        ]
        out = llm.chat(msgs, tracker, max_tokens=max_tokens, temperature=self.temperature)
        lines = [line.strip() for line in (out or "").strip().splitlines() if line.strip()]
        return lines[0] if lines else ""

    def run(
        self,
        item: Dict[str, Any],
        retriever: Any,
        llm: Any,
        cfg: Optional[Dict[str, Any]] = None,
        tracker: Optional[Tracker] = None,
        retriever_name: str = "dense",
    ) -> IRCoTExecutionTrace:
        """Execute validated IRCoT-Controlled pipeline on one question."""
        t0 = time.time()
        q = item.get("question", "")
        q_id = item.get("_id", item.get("id", item.get("question_id", "unknown_id")))
        dataset_name = item.get("dataset", "hotpotqa")
        gold_answer = item.get("answer", "")

        tr = tracker or Tracker()
        in_start = tr.in_tokens
        out_start = tr.out_tokens
        calls_start = tr.llm_calls

        # Step 1: Initial Retrieval
        pool = list(retriever.search(q, k=self.k))[: self.pool_cap]
        seen_ids: Set[str] = {self._passage_identity(p) for p in pool}
        retrieval_ops = 1
        retrieval_candidates = len(pool)

        steps: List[str] = []
        stop_reason = "max_steps_reached"
        empty_retries_used = 0
        empty_halts = 0
        hops = 0

        # Step 2: Interleaved Reasoning and Retrieval Loop
        for _ in range(self.max_steps):
            s = self._next_step(llm, q, pool, steps, tr, max_tokens=self.step_max_tokens)

            # Retry once with higher token ceiling if reasoning tokens caused empty output (F-07 safeguard)
            if not s and self.empty_step_retries > 0:
                for _retry in range(self.empty_step_retries):
                    empty_retries_used += 1
                    s = self._next_step(llm, q, pool, steps, tr, max_tokens=max(self.step_max_tokens, 1024))
                    if s:
                        break

            if not s:
                empty_halts += 1
                stop_reason = "empty_step_halt"
                break

            steps.append(s)

            if "so the answer is" in s.lower():
                stop_reason = "answer_prefix_reached"
                break

            # Retrieve using the latest reasoning sentence as query
            if len(pool) < self.pool_cap:
                candidates = retriever.search(s, k=self.k)
                retrieval_ops += 1
                retrieval_candidates += len(candidates)
                novel = []
                for p in candidates:
                    pid = self._passage_identity(p)
                    if pid not in seen_ids:
                        seen_ids.add(pid)
                        novel.append(p)
                pool = (pool + novel)[: self.pool_cap]
                hops += 1

        # Step 3: Final Grounded Answer Generation using shared prompt
        answer = llm.chat(
            answer_messages(q, pool),
            tr,
            max_tokens=self.answer_max_tokens,
            temperature=self.temperature,
        )

        # Compute exact per-question expenditure
        in_tok = max(0, tr.in_tokens - in_start)
        out_tok = max(0, tr.out_tokens - out_start)
        total_tok = in_tok + out_tok
        llm_calls = max(0, tr.llm_calls - calls_start)
        api_cost = (
            (in_tok / 1_000_000.0) * self.prompt_price
            + (out_tok / 1_000_000.0) * self.completion_price
        )
        wall_clock_ms = (time.time() - t0) * 1000.0

        return IRCoTExecutionTrace(
            question_id=q_id,
            dataset=dataset_name,
            system="ircot_controlled",
            retriever=retriever_name,
            question=q,
            gold_answer=gold_answer,
            prediction=answer,
            abstained=False,
            stop_reason=stop_reason,
            total_hops=hops,
            steps=steps,
            pool_titles=[p.get("title", "") for p in pool if p.get("title")],
            pool_passages=[
                {
                    "passage_id": p.get("passage_id"),
                    "paragraph_idx": p.get("paragraph_idx"),
                    "title": p.get("title", ""),
                }
                for p in pool
            ],
            budget_trace={
                "llm_calls": llm_calls,
                "in_tokens": in_tok,
                "out_tokens": out_tok,
                "total_tokens": total_tok,
                "api_cost_usd": api_cost,
                "retrieval_ops": retrieval_ops,
                "retrieval_candidates": retrieval_candidates,
                "pool_size": len(pool),
                "nli_ops": 0,
                "reasoning_hops": hops,
                "sc_samples": 0,
                "wall_clock_ms": wall_clock_ms,
                "empty_step_retries": empty_retries_used,
                "empty_step_halts": empty_halts,
            },
            deviations_metadata={
                "label": "IRCoT-Controlled",
                "step_max_tokens": self.step_max_tokens,
                "prompting_mode": "zero_shot_controlled",
                "generator": "openai/gpt-oss-20b",
            },
        )

