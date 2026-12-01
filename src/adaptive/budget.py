"""Module 7: Adaptive Budget Manager.

Single centralized authority for:
1. Dynamic operating budget allocation conditioned on QueryProfile.
2. Post-operation marginal cost-benefit evaluation & dynamic budget reallocation.
3. Configurable emergency safety ceilings across all 12 tracked resource dimensions.
4. Graceful ceiling-breach termination preserving state, unresolved requirements, and outcome.
"""

from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class EmergencyCeilings:
    """Centralized configurable emergency ceilings.

    Guardrails against infinite loops, uncontrolled API spending, excessive
    evidence growth, and CPU/RAM exhaustion. Not the normal operating policy.
    """
    max_llm_calls: int = 12
    max_total_tokens: int = 16384
    max_api_cost_usd: float = 0.05
    max_retrieval_ops: int = 6
    max_reasoning_hops: int = 4
    max_pool_size: int = 15
    max_nli_ops: int = 40
    max_sc_samples: int = 5
    max_claims: int = 5
    max_wall_clock_s: float = 45.0

    @classmethod
    def from_config(cls, cfg: Optional[Dict[str, Any]]) -> "EmergencyCeilings":
        """Build EmergencyCeilings from centralized YAML configuration dictionary."""
        if not cfg:
            return cls()
        section = cfg.get("adaptive_budget", {}).get("emergency_ceilings", {})
        if not section:
            section = cfg.get("emergency_ceilings", {})
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        kwargs = {k: v for k, v in section.items() if k in valid}
        return cls(**kwargs)


@dataclass
class OperatingBudget:
    """Dynamic per-question operating budget allocated from query profile and reallocated at runtime."""
    soft_llm_calls: int = 3
    soft_retrieval_ops: int = 2
    soft_sc_samples: int = 2
    soft_nli_ops: int = 12
    complexity_tier: str = "low"  # low | medium | high
    initial_uncertainty: float = 0.30
    reallocations_count: int = 0


@dataclass
class BudgetTrace:
    """Complete telemetry across all 12 required budget dimensions plus safety/outcome logs."""
    # 1-5: LLM & API expenditure
    llm_calls: int = 0
    initial_draft_calls: int = 0
    decomposition_calls: int = 0
    sc_samples: int = 0
    query_reformulation_calls: int = 0
    in_tokens: int = 0
    out_tokens: int = 0
    total_tokens: int = 0
    api_cost_usd: float = 0.0
    # 6-12: Retrieval, NLI, reasoning & latency
    retrieval_ops: int = 0
    retrieval_candidates: int = 0
    pool_size: int = 0
    nli_ops: int = 0
    reasoning_hops: int = 0
    wall_clock_ms: float = 0.0
    # Operating budget & reallocation logs
    operating_budget: Dict[str, Any] = field(default_factory=dict)
    allocation_history: List[Dict[str, Any]] = field(default_factory=list)
    reallocation_log: List[Dict[str, Any]] = field(default_factory=list)
    # Emergency safety ceiling state
    ceiling_breached: bool = False
    breached_dimension: Optional[str] = None
    ceiling_state_snapshot: Optional[Dict[str, Any]] = None
    unresolved_at_termination: List[Dict[str, Any]] = field(default_factory=list)
    final_outcome: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


class AdaptiveBudgetManager:
    """Centralized manager for dynamic operating budgets and emergency safety ceilings."""

    # Default model pricing (Groq openai/gpt-oss-20b: $0.15 / 1M prompt, $0.60 / 1M completion)
    DEFAULT_PROMPT_PRICE_PER_M = 0.15
    DEFAULT_COMPLETION_PRICE_PER_M = 0.60

    def __init__(
        self,
        ceilings: Optional[EmergencyCeilings] = None,
        prompt_price_per_m: float = DEFAULT_PROMPT_PRICE_PER_M,
        completion_price_per_m: float = DEFAULT_COMPLETION_PRICE_PER_M,
        min_utility_ratio: float = 0.15,
        min_epistemic_gain: float = 0.03,
    ):
        self.ceilings = ceilings or EmergencyCeilings()
        self.prompt_price = float(prompt_price_per_m)
        self.completion_price = float(completion_price_per_m)
        self.min_utility_ratio = float(min_utility_ratio)
        self.min_epistemic_gain = float(min_epistemic_gain)
        self.operating = OperatingBudget()
        self.trace = BudgetTrace()
        self._start_time = time.time()
        self._consecutive_unproductive_ops = 0

    @classmethod
    def from_config(cls, cfg: Optional[Dict[str, Any]]) -> "AdaptiveBudgetManager":
        """Instantiate AdaptiveBudgetManager from centralized config dictionary."""
        if not cfg:
            return cls()
        ceilings = EmergencyCeilings.from_config(cfg)
        model_cfg = cfg.get("model", {})
        budget_cfg = cfg.get("adaptive_budget", {})
        return cls(
            ceilings=ceilings,
            prompt_price_per_m=model_cfg.get("prompt_price_per_m_usd", cls.DEFAULT_PROMPT_PRICE_PER_M),
            completion_price_per_m=model_cfg.get("completion_price_per_m_usd", cls.DEFAULT_COMPLETION_PRICE_PER_M),
            min_utility_ratio=budget_cfg.get("min_utility_ratio", 0.15),
            min_epistemic_gain=budget_cfg.get("min_epistemic_gain", 0.03),
        )

    # ------------------------------------------------------------------
    # Dynamic Initial Budget Allocation & Marginal Reallocation
    # ------------------------------------------------------------------

    def allocate_initial_budget(self, profile: Any) -> OperatingBudget:
        """Allocate initial operating budget conditioned on QueryProfile complexity & uncertainty."""
        r_type = getattr(profile, "reasoning_type", "direct")
        est_hops = int(getattr(profile, "estimated_hops", 1))
        bridge_risk = float(getattr(profile, "bridge_risk", 0.15))
        ambiguity = float(getattr(profile, "ambiguity_score", 0.30))
        expected_ev = int(getattr(profile, "expected_evidence_count", 1))

        initial_uncertainty = float(min(1.0, 0.45 * bridge_risk + 0.35 * ambiguity + 0.20 * min(1.0, (est_hops - 1) / 2.0)))

        if r_type == "direct" and bridge_risk < 0.30 and est_hops == 1:
            tier = "low"
            soft_llm = min(2, self.ceilings.max_llm_calls)
            soft_ret = min(2, self.ceilings.max_retrieval_ops)
            soft_sc = min(1, self.ceilings.max_sc_samples)
            soft_nli = min(6, self.ceilings.max_nli_ops)
        elif r_type in ("bridge", "comparison") or est_hops == 2:
            tier = "medium"
            soft_llm = min(5, self.ceilings.max_llm_calls)
            soft_ret = min(3, self.ceilings.max_retrieval_ops)
            soft_sc = min(3, self.ceilings.max_sc_samples)
            soft_nli = min(16, self.ceilings.max_nli_ops)
        else:
            tier = "high"
            soft_llm = min(8, self.ceilings.max_llm_calls)
            soft_ret = min(4, self.ceilings.max_retrieval_ops)
            soft_sc = min(4, self.ceilings.max_sc_samples)
            soft_nli = min(24, self.ceilings.max_nli_ops)

        self.operating = OperatingBudget(
            soft_llm_calls=max(1, soft_llm),
            soft_retrieval_ops=max(1, soft_ret),
            soft_sc_samples=max(0, soft_sc),
            soft_nli_ops=max(1, soft_nli),
            complexity_tier=tier,
            initial_uncertainty=initial_uncertainty,
        )
        snapshot = {
            "event": "initial_allocation",
            "complexity_tier": tier,
            "initial_uncertainty": round(initial_uncertainty, 4),
            "expected_evidence_count": expected_ev,
            "soft_llm_calls": self.operating.soft_llm_calls,
            "soft_retrieval_ops": self.operating.soft_retrieval_ops,
            "soft_sc_samples": self.operating.soft_sc_samples,
            "soft_nli_ops": self.operating.soft_nli_ops,
        }
        self.trace.allocation_history.append(snapshot)
        self.trace.operating_budget = vars(self.operating).copy()
        return self.operating

    def evaluate_operation_utility(
        self,
        operation_type: str,
        epistemic_state: Any,
        prev_state: Optional[Any] = None,
        made_progress: bool = True,
        answer_disagreement: bool = False,
    ) -> Dict[str, float]:
        """Estimate expected epistemic benefit vs marginal API/compute cost for an operation."""
        ev_suf = float(getattr(epistemic_state, "evidence_sufficiency", 0.0))
        dep_comp = bool(getattr(epistemic_state, "dependency_completeness", False))
        ans_conf = float(getattr(epistemic_state, "answer_confidence", 0.0))
        con_risk = float(getattr(epistemic_state, "contradiction_risk", 0.0))

        # 1. Estimate expected epistemic benefit in [0.0, 1.0]
        if operation_type == "retrieval_hop":
            if ev_suf < 1.0 or not dep_comp:
                expected_benefit = min(1.0, 0.70 * (1.0 - ev_suf) + (0.30 if not dep_comp else 0.0))
            elif ans_conf < 0.80:
                expected_benefit = min(0.60, max(0.0, (0.80 - ans_conf) * 1.2))
            elif con_risk >= 0.50:
                expected_benefit = 0.45
            else:
                expected_benefit = 0.0

            # Diminishing returns check across consecutive hops
            if prev_state is not None:
                prev_suf = float(getattr(prev_state, "evidence_sufficiency", 0.0))
                prev_eff = float(getattr(prev_state, "answer_confidence", 0.0))
                delta_suf = ev_suf - prev_suf
                delta_eff = ans_conf - prev_eff
                if not made_progress or (delta_suf <= 0.0 and abs(delta_eff) < self.min_epistemic_gain):
                    self._consecutive_unproductive_ops += 1
                    expected_benefit *= (0.50 ** self._consecutive_unproductive_ops)
                else:
                    self._consecutive_unproductive_ops = 0

        elif operation_type == "sc_sample":
            # Sampling has zero expected benefit when evidence itself is completely missing
            if ev_suf == 0.0:
                expected_benefit = 0.0
            elif ev_suf == 1.0 and dep_comp and ans_conf >= 0.80 and con_risk < 0.80:
                expected_benefit = 0.0
            elif 0.35 <= ans_conf < 0.80 or con_risk >= 0.40 or answer_disagreement:
                base = max(0.50, (0.95 - ans_conf) + 0.25 * con_risk)
                if answer_disagreement:
                    base += 0.25
                expected_benefit = min(0.95, base)
            else:
                expected_benefit = 0.15
        else:
            expected_benefit = 0.30

        # 2. Estimate normalized marginal cost (API + CPU compute pressure)
        llm_pressure = 1.0 / max(1, self.operating.soft_llm_calls)
        token_pressure = max(0.02, self.trace.total_tokens / max(1, self.ceilings.max_total_tokens))
        nli_pressure = 0.10 * (self.trace.nli_ops / max(1, self.ceilings.max_nli_ops))
        marginal_cost = min(1.0, 0.50 * llm_pressure + 0.30 * token_pressure + 0.20 * nli_pressure)

        utility_ratio = expected_benefit / max(marginal_cost, 1e-6)
        return {
            "expected_benefit": float(expected_benefit),
            "marginal_cost": float(marginal_cost),
            "utility_ratio": float(utility_ratio),
        }

    def should_continue_operation(
        self,
        operation_type: str,
        epistemic_state: Any,
        prev_state: Optional[Any] = None,
        made_progress: bool = True,
        answer_disagreement: bool = False,
    ) -> Tuple[bool, str]:
        """Decide whether to authorize another operation based on utility vs cost and ceilings.

        Returns:
            (authorized: bool, reason: str)
        """
        # 1. Hard Emergency Safety Ceilings take absolute priority
        if operation_type == "retrieval_hop":
            if not self.can_afford_hop():
                return False, f"emergency_ceiling:{self.trace.breached_dimension or 'max_reasoning_hops'}"
            if not self.can_afford_retrieval():
                return False, f"emergency_ceiling:{self.trace.breached_dimension or 'max_retrieval_ops'}"
        elif operation_type == "sc_sample":
            if not self.can_afford_sc_sample():
                return False, f"emergency_ceiling:{self.trace.breached_dimension or 'max_sc_samples'}"

        # 2. Evaluate Marginal Cost vs Expected Benefit
        util = self.evaluate_operation_utility(
            operation_type=operation_type,
            epistemic_state=epistemic_state,
            prev_state=prev_state,
            made_progress=made_progress,
            answer_disagreement=answer_disagreement,
        )
        benefit = util["expected_benefit"]
        cost = util["marginal_cost"]
        ratio = util["utility_ratio"]

        # 3. Stop immediately on consecutive unproductive hops (diminishing returns)
        if self._consecutive_unproductive_ops >= 2:
            reason = "operating_budget:diminishing_epistemic_returns"
            self.trace.reallocation_log.append({
                "operation": operation_type,
                "decision": "stopped",
                "reason": reason,
                "expected_benefit": round(benefit, 4),
                "marginal_cost": round(cost, 4),
                "utility_ratio": round(ratio, 4),
            })
            return False, reason

        # 4. Check Operating Budget bounds & Dynamic Reallocation
        over_soft = False
        if operation_type == "retrieval_hop" and self.trace.retrieval_ops >= self.operating.soft_retrieval_ops:
            over_soft = True
        elif operation_type == "sc_sample" and self.trace.sc_samples >= self.operating.soft_sc_samples:
            over_soft = True
        elif self.trace.llm_calls >= self.operating.soft_llm_calls:
            over_soft = True

        if over_soft:
            # Reallocate upward if expected epistemic benefit strongly justifies spending
            if benefit >= 0.45 and ratio >= self.min_utility_ratio and self._consecutive_unproductive_ops < 2:
                if operation_type == "retrieval_hop" and self.operating.soft_retrieval_ops < self.ceilings.max_retrieval_ops:
                    self.operating.soft_retrieval_ops = min(self.ceilings.max_retrieval_ops, self.operating.soft_retrieval_ops + 1)
                if self.operating.soft_llm_calls < self.ceilings.max_llm_calls:
                    self.operating.soft_llm_calls = min(self.ceilings.max_llm_calls, self.operating.soft_llm_calls + 2)
                if operation_type == "sc_sample" and self.operating.soft_sc_samples < self.ceilings.max_sc_samples:
                    self.operating.soft_sc_samples = min(self.ceilings.max_sc_samples, self.operating.soft_sc_samples + 1)
                self.operating.reallocations_count += 1
                self.trace.reallocation_log.append({
                    "operation": operation_type,
                    "decision": "reallocated_upward",
                    "expected_benefit": round(benefit, 4),
                    "marginal_cost": round(cost, 4),
                    "utility_ratio": round(ratio, 4),
                    "new_soft_llm": self.operating.soft_llm_calls,
                    "new_soft_retrieval": self.operating.soft_retrieval_ops,
                })
                self.trace.operating_budget = vars(self.operating).copy()
                return True, "reallocated_for_epistemic_gap"
            else:
                reason = (
                    "operating_budget:diminishing_epistemic_returns"
                    if self._consecutive_unproductive_ops >= 2
                    else "operating_budget:marginal_cost_exceeds_benefit"
                )
                self.trace.reallocation_log.append({
                    "operation": operation_type,
                    "decision": "stopped",
                    "reason": reason,
                    "expected_benefit": round(benefit, 4),
                    "marginal_cost": round(cost, 4),
                    "utility_ratio": round(ratio, 4),
                })
                return False, reason

        if ratio < self.min_utility_ratio and benefit < 0.15:
            reason = "operating_budget:marginal_cost_exceeds_benefit"
            self.trace.reallocation_log.append({
                "operation": operation_type,
                "decision": "stopped",
                "reason": reason,
                "expected_benefit": round(benefit, 4),
                "marginal_cost": round(cost, 4),
                "utility_ratio": round(ratio, 4),
            })
            return False, reason

        self.trace.reallocation_log.append({
            "operation": operation_type,
            "decision": "authorized",
            "expected_benefit": round(benefit, 4),
            "marginal_cost": round(cost, 4),
            "utility_ratio": round(ratio, 4),
        })
        return True, "authorized"

    # ------------------------------------------------------------------
    # Resource Recording & Emergency Ceiling Enforcement
    # ------------------------------------------------------------------

    def record_llm_call(
        self,
        in_tokens: int,
        out_tokens: int,
        role: str = "other",
    ) -> None:
        """Record an LLM completion, classifying its role without double-counting."""
        self.trace.llm_calls += 1
        if role == "initial_draft":
            self.trace.initial_draft_calls += 1
        elif role == "decomposition":
            self.trace.decomposition_calls += 1
        elif role == "sc_sample":
            self.trace.sc_samples += 1
        elif role == "query_reformulation":
            self.trace.query_reformulation_calls += 1

        self.trace.in_tokens += int(in_tokens)
        self.trace.out_tokens += int(out_tokens)
        self.trace.total_tokens += int(in_tokens) + int(out_tokens)

        call_cost = (
            (int(in_tokens) / 1_000_000.0) * self.prompt_price
            + (int(out_tokens) / 1_000_000.0) * self.completion_price
        )
        self.trace.api_cost_usd += call_cost
        self._check_ceilings()

    def record_retrieval(self, candidates_count: int, new_pool_size: int) -> None:
        """Record one search operation against the index and updated pool size."""
        self.trace.retrieval_ops += 1
        self.trace.retrieval_candidates += int(candidates_count)
        self.trace.pool_size = int(new_pool_size)
        self._check_ceilings()

    def record_nli_batch(self, pairs_count: int) -> None:
        """Record NLI cross-encoder pair evaluations."""
        self.trace.nli_ops += int(pairs_count)
        self._check_ceilings()

    def record_reasoning_hop(self) -> None:
        """Record completion of one reasoning/retrieval iteration after initial stage."""
        self.trace.reasoning_hops += 1
        self._check_ceilings()

    def can_afford(self, estimated_calls: int = 1, estimated_tokens: int = 300) -> bool:
        """Backward-compatible alias for can_afford_llm."""
        return self.can_afford_llm(estimated_calls=estimated_calls, estimated_tokens=estimated_tokens)

    def can_afford_llm(self, estimated_calls: int = 1, estimated_tokens: int = 300) -> bool:
        """Check whether an LLM call is permitted under emergency ceilings."""
        self._refresh_wall_clock()
        if self.trace.ceiling_breached:
            return False
        if (self.trace.llm_calls + estimated_calls) > self.ceilings.max_llm_calls:
            self._trigger_ceiling("max_llm_calls", self.trace.llm_calls + estimated_calls, self.ceilings.max_llm_calls)
            return False
        if (self.trace.total_tokens + estimated_tokens) > self.ceilings.max_total_tokens:
            self._trigger_ceiling("max_total_tokens", self.trace.total_tokens + estimated_tokens, self.ceilings.max_total_tokens)
            return False
        if self.trace.api_cost_usd >= self.ceilings.max_api_cost_usd:
            self._trigger_ceiling("max_api_cost_usd", self.trace.api_cost_usd, self.ceilings.max_api_cost_usd)
            return False
        return True

    def can_afford_retrieval(self) -> bool:
        """Check whether another retrieval search operation is permitted under ceilings."""
        self._refresh_wall_clock()
        if self.trace.ceiling_breached:
            return False
        if self.trace.retrieval_ops >= self.ceilings.max_retrieval_ops:
            self._trigger_ceiling("max_retrieval_ops", self.trace.retrieval_ops + 1, self.ceilings.max_retrieval_ops)
            return False
        return True

    def can_afford_sc_sample(self) -> bool:
        """Check whether another self-consistency sample is permitted."""
        if not self.can_afford_llm(estimated_calls=1, estimated_tokens=200):
            return False
        if self.trace.sc_samples >= self.ceilings.max_sc_samples:
            self._trigger_ceiling("max_sc_samples", self.trace.sc_samples + 1, self.ceilings.max_sc_samples)
            return False
        return True

    def can_afford_hop(self) -> bool:
        """Check whether another iterative reasoning hop is permitted."""
        self._refresh_wall_clock()
        if self.trace.ceiling_breached:
            return False
        if self.trace.reasoning_hops >= self.ceilings.max_reasoning_hops:
            self._trigger_ceiling("max_reasoning_hops", self.trace.reasoning_hops + 1, self.ceilings.max_reasoning_hops)
            return False
        if self.trace.pool_size >= self.ceilings.max_pool_size:
            self._trigger_ceiling("max_pool_size", self.trace.pool_size, self.ceilings.max_pool_size)
            return False
        return True

    def remaining_nli_budget(self) -> int:
        """Return remaining NLI pair evaluations before ceiling."""
        self._refresh_wall_clock()
        if self.trace.ceiling_breached:
            return 0
        return max(0, self.ceilings.max_nli_ops - self.trace.nli_ops)

    def remaining_pool_capacity(self) -> int:
        """Return remaining evidence pool slots before max_pool_size ceiling."""
        return max(0, self.ceilings.max_pool_size - self.trace.pool_size)

    def attach_unresolved_requirements(self, unresolved: List[Dict[str, Any]]) -> None:
        """Preserve unresolved epistemic requirements upon termination or ceiling trigger."""
        self.trace.unresolved_at_termination = list(unresolved)

    def record_final_outcome(
        self,
        abstained: bool,
        output_reason: str,
        completed_by_evidence: bool,
    ) -> None:
        """Record whether an answer was returned or abstained."""
        self.trace.final_outcome = {
            "answer_returned": not abstained,
            "abstained": bool(abstained),
            "output_reason": output_reason,
            "completed_by_evidence": bool(completed_by_evidence),
        }

    def _refresh_wall_clock(self) -> float:
        elapsed = time.time() - self._start_time
        self.trace.wall_clock_ms = elapsed * 1000.0
        if not self.trace.ceiling_breached and elapsed >= self.ceilings.max_wall_clock_s:
            self._trigger_ceiling("max_wall_clock_s", elapsed, self.ceilings.max_wall_clock_s)
        return elapsed

    def _check_ceilings(self) -> None:
        """Enforce centralized hard limits and capture state snapshot on first breach."""
        elapsed = time.time() - self._start_time
        self.trace.wall_clock_ms = elapsed * 1000.0
        if self.trace.ceiling_breached:
            return

        if self.trace.llm_calls > self.ceilings.max_llm_calls:
            self._trigger_ceiling("max_llm_calls", self.trace.llm_calls, self.ceilings.max_llm_calls)
        elif self.trace.total_tokens > self.ceilings.max_total_tokens:
            self._trigger_ceiling("max_total_tokens", self.trace.total_tokens, self.ceilings.max_total_tokens)
        elif self.trace.api_cost_usd > self.ceilings.max_api_cost_usd:
            self._trigger_ceiling("max_api_cost_usd", self.trace.api_cost_usd, self.ceilings.max_api_cost_usd)
        elif self.trace.retrieval_ops > self.ceilings.max_retrieval_ops:
            self._trigger_ceiling("max_retrieval_ops", self.trace.retrieval_ops, self.ceilings.max_retrieval_ops)
        elif self.trace.reasoning_hops > self.ceilings.max_reasoning_hops:
            self._trigger_ceiling("max_reasoning_hops", self.trace.reasoning_hops, self.ceilings.max_reasoning_hops)
        elif self.trace.pool_size > self.ceilings.max_pool_size:
            self._trigger_ceiling("max_pool_size", self.trace.pool_size, self.ceilings.max_pool_size)
        elif self.trace.nli_ops > self.ceilings.max_nli_ops:
            self._trigger_ceiling("max_nli_ops", self.trace.nli_ops, self.ceilings.max_nli_ops)
        elif elapsed >= self.ceilings.max_wall_clock_s:
            self._trigger_ceiling("max_wall_clock_s", elapsed, self.ceilings.max_wall_clock_s)

    def _trigger_ceiling(self, dimension: str, current: float, limit: float) -> None:
        """Record first safety ceiling breach and capture current resource state."""
        if self.trace.ceiling_breached:
            return
        self.trace.ceiling_breached = True
        self.trace.breached_dimension = dimension
        self.trace.ceiling_state_snapshot = {
            "dimension": dimension,
            "observed_value": current,
            "configured_ceiling": limit,
            "llm_calls": self.trace.llm_calls,
            "total_tokens": self.trace.total_tokens,
            "api_cost_usd": self.trace.api_cost_usd,
            "retrieval_ops": self.trace.retrieval_ops,
            "retrieval_candidates": self.trace.retrieval_candidates,
            "pool_size": self.trace.pool_size,
            "nli_ops": self.trace.nli_ops,
            "reasoning_hops": self.trace.reasoning_hops,
            "sc_samples": self.trace.sc_samples,
            "wall_clock_ms": self.trace.wall_clock_ms,
        }

    def finalize(self) -> BudgetTrace:
        """Finalize wall-clock latency and return complete BudgetTrace."""
        self._refresh_wall_clock()
        self.trace.operating_budget = vars(self.operating).copy()
        return self.trace
