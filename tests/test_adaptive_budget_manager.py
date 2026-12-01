"""Unit and integration tests for Phase 4: Dynamic Budget Manager & Emergency Ceilings."""

import time
import yaml
import pytest

from src.adaptive.budget import (
    AdaptiveBudgetManager,
    EmergencyCeilings,
    OperatingBudget,
)
from src.adaptive.query_analyzer import QueryAnalyzer
from src.adaptive.reasoning_controller import EpistemicState


def test_budget_from_central_yaml_config():
    """Verify centralized configuration loading from configs/adaptive.yaml."""
    with open("configs/adaptive.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    mgr = AdaptiveBudgetManager.from_config(cfg)
    assert mgr.ceilings.max_llm_calls == 12
    assert mgr.ceilings.max_total_tokens == 16384
    assert mgr.ceilings.max_retrieval_ops == 6
    assert mgr.ceilings.max_reasoning_hops == 4
    assert mgr.ceilings.max_pool_size == 15
    assert mgr.ceilings.max_nli_ops == 40
    assert mgr.ceilings.max_sc_samples == 5
    assert mgr.ceilings.max_wall_clock_s == 45.0
    assert mgr.prompt_price == pytest.approx(0.15)
    assert mgr.completion_price == pytest.approx(0.60)


def test_dynamic_initial_allocation_scales_with_query_complexity():
    """Verify simple direct, bridge, and compositional queries get distinct operating budgets."""
    analyzer = QueryAnalyzer()

    p_direct = analyzer.analyze("When was Christopher Nolan born?")
    p_bridge = analyzer.analyze("Where was the director of Inception born?")
    p_comp = analyzer.analyze("What is the birth year of the spouse of the founder of Apple Inc and Pixar?")

    mgr_low = AdaptiveBudgetManager()
    b_low = mgr_low.allocate_initial_budget(p_direct)

    mgr_med = AdaptiveBudgetManager()
    b_med = mgr_med.allocate_initial_budget(p_bridge)

    mgr_high = AdaptiveBudgetManager()
    b_high = mgr_high.allocate_initial_budget(p_comp)

    assert b_low.complexity_tier == "low"
    assert b_med.complexity_tier == "medium"
    assert b_high.complexity_tier == "high"
    assert b_low.soft_llm_calls < b_med.soft_llm_calls <= b_high.soft_llm_calls
    assert b_low.soft_retrieval_ops < b_high.soft_retrieval_ops
    assert len(mgr_low.trace.allocation_history) == 1


def test_dynamic_reallocation_upward_on_epistemic_gap():
    """When an epistemic gap persists above soft limit, manager reallocates upward within ceilings."""
    analyzer = QueryAnalyzer()
    profile = analyzer.analyze("When was Christopher Nolan born?")

    mgr = AdaptiveBudgetManager(ceilings=EmergencyCeilings(max_llm_calls=10, max_retrieval_ops=5))
    mgr.allocate_initial_budget(profile)
    # low tier starts at soft_llm_calls=2, soft_retrieval_ops=2
    mgr.record_llm_call(200, 50, role="initial_draft")
    mgr.record_llm_call(200, 50, role="hop_draft")
    mgr.record_retrieval(1, 1)
    mgr.record_retrieval(2, 3)

    # Strong unresolved epistemic gap (evidence_sufficiency = 0.0, dep_complete = False)
    gap_state = EpistemicState(
        answer_confidence=0.45,
        evidence_sufficiency=0.0,
        dependency_completeness=False,
        contradiction_risk=0.0,
    )
    authorized, reason = mgr.should_continue_operation("retrieval_hop", gap_state, made_progress=True)

    assert authorized is True
    assert reason == "reallocated_for_epistemic_gap"
    assert mgr.operating.reallocations_count == 1
    assert mgr.operating.soft_retrieval_ops == 3
    assert mgr.trace.ceiling_breached is False


def test_marginal_cost_exceeds_benefit_and_diminishing_returns_stop():
    """Verify manager halts unproductive loops via operating budget without hitting hard ceiling."""
    analyzer = QueryAnalyzer()
    profile = analyzer.analyze("When was Christopher Nolan born?")

    mgr = AdaptiveBudgetManager(ceilings=EmergencyCeilings(max_llm_calls=12, max_retrieval_ops=6))
    mgr.allocate_initial_budget(profile)

    # Already satisfied state -> expected benefit is 0 -> operating policy denies extra retrieval
    satisfied_state = EpistemicState(
        answer_confidence=0.92,
        evidence_sufficiency=1.0,
        dependency_completeness=True,
        contradiction_risk=0.01,
    )
    authorized, reason = mgr.should_continue_operation("retrieval_hop", satisfied_state)
    assert authorized is False
    assert reason == "operating_budget:marginal_cost_exceeds_benefit"
    assert mgr.trace.ceiling_breached is False

    # Consecutive unproductive hops trigger diminishing returns stop
    mgr2 = AdaptiveBudgetManager(ceilings=EmergencyCeilings(max_llm_calls=12, max_retrieval_ops=6))
    mgr2.allocate_initial_budget(profile)
    mgr2.record_retrieval(1, 1)
    mgr2.record_retrieval(1, 1)
    st1 = EpistemicState(answer_confidence=0.40, evidence_sufficiency=0.0, dependency_completeness=False)
    st2 = EpistemicState(answer_confidence=0.40, evidence_sufficiency=0.0, dependency_completeness=False)

    # First unproductive hop increments counter; second triggers diminishing_epistemic_returns
    mgr2.should_continue_operation("retrieval_hop", st2, prev_state=st1, made_progress=False)
    auth2, reason2 = mgr2.should_continue_operation("retrieval_hop", st2, prev_state=st1, made_progress=False)
    assert auth2 is False
    assert reason2 == "operating_budget:diminishing_epistemic_returns"


def test_all_twelve_dimensions_and_retrieval_ceiling():
    """Verify all 12 dimensions are tracked and max_retrieval_ops ceiling triggers safely."""
    mgr = AdaptiveBudgetManager(ceilings=EmergencyCeilings(max_retrieval_ops=2))
    mgr.record_llm_call(300, 60, role="initial_draft")
    mgr.record_retrieval(2, 2)
    mgr.record_retrieval(2, 4)
    mgr.record_nli_batch(4)
    mgr.record_reasoning_hop()
    mgr.record_final_outcome(abstained=True, output_reason="abstained_ceiling:max_retrieval_ops", completed_by_evidence=False)

    assert mgr.can_afford_retrieval() is False
    trace = mgr.finalize()

    assert trace.ceiling_breached is True
    assert trace.breached_dimension == "max_retrieval_ops"
    assert trace.llm_calls == 1
    assert trace.in_tokens == 300
    assert trace.out_tokens == 60
    assert trace.total_tokens == 360
    assert trace.api_cost_usd > 0.0
    assert trace.retrieval_ops == 2
    assert trace.retrieval_candidates == 4
    assert trace.pool_size == 4
    assert trace.nli_ops == 4
    assert trace.reasoning_hops == 1
    assert trace.wall_clock_ms >= 0.0
    assert trace.final_outcome["abstained"] is True
    assert trace.final_outcome["answer_returned"] is False

