"""Unit tests for Phase 2: Adaptive E-RAG Architectural Components.

Validates QueryAnalyzer, AdaptiveBeliefGraph, AdaptiveBudgetManager,
AdaptiveRetrievalController, EvidenceEvaluator, and AnswerAbstentionController.
"""

import pytest
from src.adaptive.query_analyzer import QueryAnalyzer, QueryProfile
from src.adaptive.graph import (
    AdaptiveBeliefGraph,
    ClaimNode,
    EvidenceNode,
    EdgeType,
    CycleDetectedError,
)
from src.adaptive.budget import AdaptiveBudgetManager, EmergencyCeilings
from src.adaptive.retrieval_controller import AdaptiveRetrievalController
from src.adaptive.evidence import EvidenceEvaluator
from src.adaptive.answer import AnswerAbstentionController


# -----------------------------------------------------------------------------
# 1. Query Analyzer Tests
# -----------------------------------------------------------------------------

def test_query_analyzer_direct_query():
    analyzer = QueryAnalyzer()
    profile = analyzer.analyze("When was Christopher Nolan born?")
    assert profile.reasoning_type == "direct"
    assert "Christopher Nolan" in profile.entities
    assert profile.estimated_hops == 1
    assert profile.initial_k == 1  # Single crisp entity lookup
    assert profile.bridge_risk < 0.50


def test_query_analyzer_ordinary_direct_query():
    analyzer = QueryAnalyzer()
    profile = analyzer.analyze("What major sporting event happened in the capital city in 1992?")
    assert profile.reasoning_type == "direct"
    assert profile.initial_k == 2  # Higher ambiguity direct query gets k=2


def test_query_analyzer_comparison_query():
    analyzer = QueryAnalyzer()
    profile = analyzer.analyze("Who lived earlier, Leonardo da Vinci or Isaac Newton?")
    assert profile.reasoning_type == "comparison"
    assert "Leonardo da Vinci" in profile.entities or "Isaac Newton" in profile.entities
    assert profile.estimated_hops >= 2
    assert profile.initial_k == 4


def test_query_analyzer_bridge_query():
    analyzer = QueryAnalyzer()
    profile = analyzer.analyze("Where was the director of Inception born?")
    assert profile.reasoning_type == "bridge"
    assert profile.bridge_risk >= 0.70
    assert profile.estimated_hops == 2


# -----------------------------------------------------------------------------
# 2. Adaptive Belief Graph Tests & Cycle Enforcement
# -----------------------------------------------------------------------------

def test_graph_typed_edges_and_propagation():
    graph = AdaptiveBeliefGraph(w_s=1.0, w_c=1.5, propagate=True)
    
    # Add claims: c1 (intermediate premise), c2 (final answer depending on c1)
    graph.add_claim("c1", "Christopher Nolan directed Inception.", is_answer_bearing=False, c0=0.8)
    graph.add_claim("c2", "Christopher Nolan was born in London.", is_answer_bearing=True, c0=0.9, depends_on=["c1"])
    
    # Add evidence supporting c1
    graph.add_evidence("ev1", "Inception (film)", "Inception was directed by Christopher Nolan.")
    graph.add_nli_verification("ev1", "c1", p_ent=0.95, p_con=0.01)
    
    graph.update()
    
    assert graph.claims["c1"].status == "supported"
    assert graph.claims["c1"].eff > 0.80
    assert graph.claims["c2"].eff > 0.80
    
    # Answer critical claims should contain both c1 and c2
    critical = graph.answer_critical_claims()
    assert {c.id for c in critical} == {"c1", "c2"}


def test_graph_detects_and_rejects_cycles():
    graph = AdaptiveBeliefGraph()
    graph.add_claim("c1", "Claim 1")
    graph.add_claim("c2", "Claim 2", depends_on=["c1"])
    graph.add_claim("c3", "Claim 3", depends_on=["c2"])
    
    # Self-loop must raise CycleDetectedError
    with pytest.raises(CycleDetectedError):
        graph.add_dependency("c1", "c1")
        
    # Circular dependency (c1 depends on c3) must raise CycleDetectedError
    with pytest.raises(CycleDetectedError):
        graph.add_dependency("c1", "c3")


def test_graph_weakest_link_propagation_on_refutation():
    graph = AdaptiveBeliefGraph(w_s=1.0, w_c=2.0, propagate=True)
    graph.add_claim("c1", "Premise claim", is_answer_bearing=False, c0=0.9)
    graph.add_claim("c2", "Conclusion claim", is_answer_bearing=True, c0=0.9, depends_on=["c1"])
    
    # Refute premise c1
    graph.add_evidence("ev_refute", "Debunking article", "Premise claim is completely false.")
    graph.add_nli_verification("ev_refute", "c1", p_ent=0.01, p_con=0.99)
    
    graph.update()
    
    assert graph.claims["c1"].status == "refuted"
    assert graph.claims["c1"].eff < 0.20
    # Weakest link: conclusion c2 effective confidence must collapse with c1
    assert graph.claims["c2"].eff <= graph.claims["c1"].eff


# -----------------------------------------------------------------------------
# 3. Budget Manager & Safety Ceilings Tests
# -----------------------------------------------------------------------------

def test_budget_manager_token_and_cost_accounting():
    ceilings = EmergencyCeilings(max_llm_calls=5, max_total_tokens=2000)
    mgr = AdaptiveBudgetManager(ceilings=ceilings, prompt_price_per_m=0.15, completion_price_per_m=0.60)
    
    # Record first call
    mgr.record_llm_call(in_tokens=500, out_tokens=100)
    assert mgr.trace.llm_calls == 1
    assert mgr.trace.in_tokens == 500
    assert mgr.trace.out_tokens == 100
    assert mgr.trace.total_tokens == 600
    assert mgr.trace.api_cost_usd > 0.0
    assert not mgr.trace.ceiling_breached
    assert mgr.can_afford(estimated_calls=1, estimated_tokens=500)


def test_budget_manager_triggers_emergency_ceiling():
    ceilings = EmergencyCeilings(max_llm_calls=2, max_total_tokens=1000)
    mgr = AdaptiveBudgetManager(ceilings=ceilings)
    
    mgr.record_llm_call(in_tokens=400, out_tokens=100)
    assert not mgr.trace.ceiling_breached
    
    mgr.record_llm_call(in_tokens=400, out_tokens=200)
    # Exceeded max_llm_calls (2) and max_total_tokens (1100 >= 1000)
    assert mgr.trace.ceiling_breached
    assert mgr.trace.breached_dimension in ("max_llm_calls", "max_total_tokens")
    assert not mgr.can_afford()


# -----------------------------------------------------------------------------
# 4. Retrieval Controller Tests
# -----------------------------------------------------------------------------

def test_retrieval_controller_selects_weakest_gap():
    controller = AdaptiveRetrievalController(theta_gap=0.60, theta_fast=0.80)
    analyzer = QueryAnalyzer()
    profile = analyzer.analyze("Where was the director of Inception born?")
    
    graph = AdaptiveBeliefGraph()
    graph.add_claim("c1", "Christopher Nolan directed Inception.", is_answer_bearing=False, c0=0.40)
    graph.add_claim("c2", "Christopher Nolan was born in London.", is_answer_bearing=True, c0=0.75, depends_on=["c1"])
    graph.update()
    
    decision = controller.plan_next_retrieval(
        graph=graph,
        profile=profile,
        current_pool=[],
        hop=0,
        seen_titles=set(),
    )
    
    assert decision.should_retrieve is True
    assert decision.target_claim.id == "c1"  # c1 has lowest effective confidence (0.40 < 0.75)
    assert decision.dynamic_k in (2, 3, 4)
    assert any("Inception" in q for q in decision.queries)


def test_retrieval_controller_triggers_fast_path():
    controller = AdaptiveRetrievalController(theta_gap=0.60, theta_fast=0.80)
    analyzer = QueryAnalyzer()
    profile = analyzer.analyze("When was Christopher Nolan born?")
    
    graph = AdaptiveBeliefGraph()
    c = graph.add_claim("c1", "Christopher Nolan was born in 1970.", is_answer_bearing=True, c0=0.90)
    c.status = "supported"
    c.eff = 0.90
    
    decision = controller.plan_next_retrieval(
        graph=graph,
        profile=profile,
        current_pool=[{"title": "Christopher Nolan"}],
        hop=0,
        seen_titles={"Christopher Nolan"},
    )
    
    assert decision.should_retrieve is False
    assert decision.stop_reason == "sufficient_evidence_verified"


# -----------------------------------------------------------------------------
# 5. Evidence Evaluator Tests
# -----------------------------------------------------------------------------

def test_evidence_evaluator_selective_pair_filtering():
    evaluator = EvidenceEvaluator(verification_mode="safe")
    graph = AdaptiveBeliefGraph()
    c1 = graph.add_claim("c1", "Christopher Nolan was born in London.", is_answer_bearing=True, c0=0.90)
    c1.status = "supported"
    c1.eff = 0.90  # Even at high eff, new unverified passages must be checked for contradictions
    c2 = graph.add_claim("c2", "Background non-critical claim.", is_answer_bearing=False, c0=0.50)

    p1 = {"title": "Christopher Nolan (director)", "sentences": ["Christopher Nolan was born in Westminster, London."]}
    p2 = {"title": "Contradiction Source", "sentences": ["He was actually born in Manchester, not London."]}

    # Pre-mark (c1, p1) as already verified in an earlier hop
    evaluator.verified_pairs.add(("c1", evaluator.passage_key(p1)))

    pairs = evaluator.select_pairs_for_verification(graph, [p1, p2], only_critical=True)
    # (c1, p1) skipped (already_verified_pair); (c2, *) skipped (non_critical_claim_deferred);
    # (c1, p2) MUST be selected so contradiction is not missed!
    assert len(pairs) == 1
    assert pairs[0][0].id == "c1"
    assert pairs[0][1]["title"] == "Contradiction Source"
    skip_reasons = [e["skip_reason"] for e in evaluator.pair_audit_log if e["action"] == "skipped"]
    assert "already_verified_pair" in skip_reasons
    assert "non_critical_claim_deferred" in skip_reasons


# -----------------------------------------------------------------------------
# 6. Answer & Abstention Controller Tests
# -----------------------------------------------------------------------------

def test_answer_controller_contradiction_veto():
    controller = AnswerAbstentionController(theta_abs=0.40, theta_veto_c=0.80)
    graph = AdaptiveBeliefGraph()
    graph.add_claim("c1", "Target claim", is_answer_bearing=True, c0=0.90)
    graph.add_evidence("ev_contra", "Refutation", "Target claim is completely false.")
    
    # Strong contradiction without supporting evidence
    graph.add_nli_verification("ev_contra", "c1", p_ent=0.05, p_con=0.92)
    graph.update()
    
    decision = controller.decide(graph, draft_answer="Draft Result")
    assert decision.abstained is True
    assert decision.final_answer == "unknown"
    assert decision.output_reason == "abstained_contradiction_veto"
    assert decision.has_contradiction_veto is True


def test_answer_controller_verified_success():
    controller = AnswerAbstentionController(theta_abs=0.40)
    graph = AdaptiveBeliefGraph()
    graph.add_claim("c1", "Valid premise", is_answer_bearing=False, c0=0.85)
    graph.add_claim("c2", "Valid conclusion", is_answer_bearing=True, c0=0.90, depends_on=["c1"])
    
    graph.add_evidence("ev1", "Source 1", "Valid premise verified.")
    graph.add_evidence("ev2", "Source 2", "Valid conclusion verified.")
    graph.add_nli_verification("ev1", "c1", p_ent=0.92, p_con=0.02)
    graph.add_nli_verification("ev2", "c2", p_ent=0.95, p_con=0.01)
    graph.update()
    
    decision = controller.decide(graph, draft_answer="Christopher Nolan")
    assert decision.abstained is False
    assert decision.final_answer == "Christopher Nolan"
    assert decision.output_reason == "answered"
    assert decision.critical_chain_verified is True

