"""Unit and integration tests for Phase 3 (Corrected): Genuine Adaptive Reasoning.

Covers:
1. Conditional self-consistency (1 completion on verified evidence, incremental SC when uncertain,
   strict sample accounting without double-counting deterministic draft).
2. Hop 0 evidence-first stopping vs uncertain direct query continuation.
3. Dynamic top-k (k=1..4) decoupled from retrieval operations and hops.
4. Adversarial selective NLI verification (contradictions on high-eff claims, missing bridge,
   negation, entity mismatch, temporal mismatch, irrelevant passages, alias/disjoint bridge).
5. Independent verification of all 6 epistemic variables and structured breakdowns.
6. Centralized emergency safety ceilings (graceful halt, state snapshot, never misreported).
"""

from typing import Any, Dict, List, Optional, Tuple
import pytest

from src.adaptive.budget import EmergencyCeilings
from src.adaptive.engine import AdaptiveERAGEngine
from src.adaptive.evidence import EvidenceEvaluator
from src.adaptive.graph import AdaptiveBeliefGraph
from src.adaptive.reasoning_controller import AdaptiveReasoningController
from src.llm.client import Tracker


class MockRetriever:
    """Deterministic mock retriever tracking exact k requested per search."""

    def __init__(self, corpus: Dict[str, List[Dict[str, Any]]]):
        self.corpus = corpus
        self.search_history: List[Tuple[str, int]] = []

    def search(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        self.search_history.append((query, k))
        q_low = query.lower()
        results: List[Dict[str, Any]] = []
        seen = set()
        for key, docs in self.corpus.items():
            if key != "default" and key.lower() in q_low:
                for d in docs:
                    if d["title"] not in seen:
                        results.append(d)
                        seen.add(d["title"])
        if not results:
            results = list(self.corpus.get("default", []))
        return results[:k]


class MockLLM:
    """Mock LLM supporting sequence/temperature-dependent responses and token tracking."""

    def __init__(
        self,
        responses: Optional[Dict[str, str]] = None,
        sc_sequence: Optional[List[str]] = None,
        default_resp: str = "Christopher Nolan",
    ):
        self.responses = responses or {}
        self.sc_sequence = sc_sequence or []
        self.sc_idx = 0
        self.default_resp = default_resp
        self.chat_calls = 0

    def chat(self, messages: List[Dict[str, str]], tracker: Any = None, **kwargs) -> str:
        self.chat_calls += 1
        if tracker is not None:
            tracker.llm_calls += 1
            tracker.in_tokens += 120
            tracker.out_tokens += 25

        temp = kwargs.get("temperature", 0.0)
        if temp > 0.0 and self.sc_sequence:
            resp = self.sc_sequence[min(self.sc_idx, len(self.sc_sequence) - 1)]
            self.sc_idx += 1
            return resp

        prompt_text = " ".join(m.get("content", "") for m in messages).lower()
        for k, v in self.responses.items():
            if k.lower() in prompt_text:
                return v
        return self.default_resp


class MockNLI:
    """Mock NLI cross-encoder supporting passage-specific and claim-specific scoring."""

    def __init__(
        self,
        rules: Optional[List[Tuple[str, str, float, float]]] = None,
    ):
        # rules: list of (claim_substr, passage_substr, p_ent, p_con)
        self.rules = rules or []
        self.calls: List[Tuple[str, str]] = []

    def best(self, claim: str, passage: Dict[str, Any]) -> Tuple[float, float]:
        claim_low = claim.lower()
        title_low = passage.get("title", "").lower()
        sents = passage.get("sentences", [])
        text_low = (" ".join(sents) if isinstance(sents, list) else passage.get("text", "")).lower()
        full_p = f"{title_low} {text_low}"
        self.calls.append((claim, passage.get("title", "")))

        for c_sub, p_sub, ent, con in self.rules:
            if (not c_sub or c_sub.lower() in claim_low) and (not p_sub or p_sub.lower() in full_p):
                return ent, con
        return 0.10, 0.05


# -----------------------------------------------------------------------------
# 1 & 2. Hop 0 Evidence-First Stopping & Conditional SC (1 Completion vs Continuation)
# -----------------------------------------------------------------------------

def test_hop0_direct_query_sufficient_evidence_uses_single_completion():
    """Sufficiently verified direct question finishes at Hop 0 with ONLY 1 LLM call (0 SC calls)."""
    corpus = {
        "christopher nolan": [
            {"title": "Christopher Nolan", "sentences": ["Christopher Nolan was born in Westminster, London, England."]}
        ]
    }
    retriever = MockRetriever(corpus)
    llm = MockLLM(default_resp="London")
    nli = MockNLI([("london", "christopher nolan", 0.95, 0.01)])

    engine = AdaptiveERAGEngine()
    item = {"id": "q_direct_1call", "question": "Where was Christopher Nolan born?", "answer": "London"}

    trace = engine.run(item, retriever, llm, nli, retriever_name="minilm")

    assert trace.query_profile["initial_k"] == 1
    assert retriever.search_history[0][1] == 1
    assert trace.total_hops == 0
    assert trace.stop_reason == "sufficient_evidence_verified"
    assert trace.completed_by_evidence is True
    assert trace.abstained is False
    assert trace.prediction == "London"
    # Strictly 1 LLM call: 1 initial draft, 0 decomposition calls, 0 SC calls!
    assert trace.budget_trace["llm_calls"] == 1
    assert trace.budget_trace["initial_draft_calls"] == 1
    assert trace.budget_trace["sc_samples"] == 0
    assert trace.adaptive_decisions["sc_stop_reason"] == "skipped_sufficient_evidence"


def test_uncertain_direct_query_continues_to_hop1_and_resolves():
    """An uncertain direct query (missing evidence at Hop 0) MUST NOT stop at Hop 0."""
    # Query asks a direct question, but Hop 0 doc lacks the birth place; Hop 1 retrieves bio
    corpus = {
        "christopher nolan": [
            {"title": "Christopher Nolan Filmography", "sentences": ["Christopher Nolan directed Memento and Inception."]},
        ],
        "born": [
            {"title": "Christopher Nolan Biography", "sentences": ["Christopher Nolan was born in London in 1970."]},
        ],
    }
    retriever = MockRetriever(corpus)
    llm = MockLLM(
        responses={
            "born in london": "London",
        },
        default_resp="London",
    )
    nli = MockNLI([
        ("london", "filmography", 0.15, 0.05),   # Hop 0 doc does NOT support birth city
        ("london", "biography", 0.96, 0.01),     # Hop 1 doc strongly supports birth city
    ])

    engine = AdaptiveERAGEngine()
    item = {"id": "q_direct_uncertain", "question": "Where was Christopher Nolan born?", "answer": "London"}

    trace = engine.run(item, retriever, llm, nli, retriever_name="minilm")

    assert trace.total_hops == 1
    assert trace.prediction == "London"
    assert trace.completed_by_evidence is True
    assert trace.budget_trace["retrieval_ops"] == 2
    assert trace.budget_trace["sc_samples"] == 0  # Resolved by Hop 1 evidence!


def test_conditional_self_consistency_sample_accounting_when_uncertain():
    """When evidence remains partial after retrieval, conditional SC runs incrementally without double-counting draft."""
    corpus = {
        "nolan": [
            {"title": "Nolan Notes", "sentences": ["Nolan grew up around London and Chicago."]}
        ]
    }
    retriever = MockRetriever(corpus)
    # Draft is "London"; SC samples disagree initially ("Chicago", "London", "London", ...)
    llm = MockLLM(default_resp="London", sc_sequence=["Chicago", "London", "London"])
    # Moderate partial support (0.55 >= theta_s, but eff = sigmoid(1.8*0.55) = 0.729 < 0.80 theta_fast)
    nli = MockNLI([("london", "nolan notes", 0.55, 0.05)])

    engine = AdaptiveERAGEngine()
    item = {"id": "q_sc_uncertain", "question": "Where was Christopher Nolan born?", "answer": "London"}

    trace = engine.run(item, retriever, llm, nli)

    # Hop 0 has partial support (0.729 < 0.80), Hop 1 finds no novel evidence, so conditional SC runs
    assert trace.budget_trace["initial_draft_calls"] == 1
    assert trace.budget_trace["sc_samples"] >= 2  # Drew SC samples incrementally due to initial disagreement
    assert trace.budget_trace["llm_calls"] == (
        trace.budget_trace["initial_draft_calls"]
        + trace.budget_trace["decomposition_calls"]
        + trace.budget_trace["sc_samples"]
    )


# -----------------------------------------------------------------------------
# 3. Multi-Hop Bridge Query Expansion
# -----------------------------------------------------------------------------

def test_adaptive_engine_bridge_query_hop_expansion():
    """Bridge query where Hop 0 lacks bridge target regenerates answer after Hop 1 retrieves target doc."""
    corpus = {
        "inception": [
            {"title": "Inception (film)", "sentences": ["Inception is a 2010 science fiction film directed by Christopher Nolan."]}
        ],
        "christopher nolan": [
            {"title": "Christopher Nolan", "sentences": ["Christopher Nolan was born in Westminster, London."]}
        ],
    }
    retriever = MockRetriever(corpus)
    claims_json = '{"claims": [{"text": "Christopher Nolan directed Inception.", "answer": false, "depends_on": []}, {"text": "Christopher Nolan was born in London.", "answer": true, "depends_on": [0]}]}'
    llm = MockLLM(
        responses={
            # Check claim extraction system prompt BEFORE context match!
            "return only json": claims_json,
            # When both Inception and Christopher Nolan are in context, draft becomes London;
            # when only Inception is in context, LLM replies unknown.
            "westminster, london": "London",
        },
        default_resp="unknown",
    )

    nli = MockNLI([
        ("directed inception", "inception", 0.94, 0.01),
        ("born in london", "christopher nolan", 0.96, 0.01),
    ])

    engine = AdaptiveERAGEngine()
    item = {"id": "q_bridge_01", "question": "Where was the director of Inception born?", "answer": "London"}

    trace = engine.run(item, retriever, llm, nli, retriever_name="bge")

    assert trace.query_profile["reasoning_type"] == "bridge"
    assert trace.total_hops == 1
    assert trace.prediction == "London"
    assert trace.completed_by_evidence is True
    assert trace.epistemic_state["dependency_completeness"] is True


# -----------------------------------------------------------------------------
# 4. Adversarial Selective NLI Tests (7 Required Scenarios)
# -----------------------------------------------------------------------------

def test_adversarial_nli_high_confidence_claim_contradicted():
    """Scenario 1: High-prior claim (eff >= 0.85) MUST NOT skip contradiction checks on new passages."""
    evaluator = EvidenceEvaluator(verification_mode="safe")
    graph = AdaptiveBeliefGraph()
    c1 = graph.add_claim("c1", "Christopher Nolan was born in London.", is_answer_bearing=True, c0=0.95)
    c1.eff = 0.92
    c1.status = "supported"

    new_contra_passage = {
        "title": "Biographical Correction",
        "sentences": ["Christopher Nolan was born in Manchester, not London."],
    }
    pairs = evaluator.select_pairs_for_verification(graph, [new_contra_passage], only_critical=True)
    assert len(pairs) == 1  # Must NOT be skipped despite eff >= 0.85

    nli = MockNLI([("london", "correction", 0.02, 0.94)])
    p_ent, p_con = nli.best(c1.text, new_contra_passage)
    evaluator.apply_verifications(graph, [(c1, new_contra_passage, p_ent, p_con)])
    graph.update()

    assert graph.claims["c1"].status == "ambiguous" or graph.claims["c1"].status == "refuted"
    decision = AdaptiveReasoningController().answer_controller.decide(graph, "London")
    assert decision.abstained is True
    assert decision.has_contradiction_veto is True


def test_adversarial_nli_missing_bridge_evidence():
    """Scenario 2: Missing bridge premise blocks completion even if final answer text appears plausible."""
    corpus = {
        "inception": [
            {"title": "Christopher Nolan", "sentences": ["Christopher Nolan was born in London."]}
        ]
    }
    retriever = MockRetriever(corpus)
    claims_json = '{"claims": [{"text": "Christopher Nolan directed Inception.", "answer": false, "depends_on": []}, {"text": "Christopher Nolan was born in London.", "answer": true, "depends_on": [0]}]}'
    llm = MockLLM(
        responses={"return only json": claims_json},
        default_resp="London",
    )
    # c0 ("directed Inception") has NO evidence; c1 ("born in London") is supported!
    nli = MockNLI([
        ("directed inception", "christopher nolan", 0.10, 0.05),
        ("born in london", "christopher nolan", 0.95, 0.01),
    ])

    engine = AdaptiveERAGEngine(ceilings=EmergencyCeilings(max_reasoning_hops=0))
    item = {"id": "q_adv_bridge", "question": "Where was the director of Inception born?", "answer": "London"}
    trace = engine.run(item, retriever, llm, nli)

    assert trace.epistemic_state["dependency_completeness"] is False
    assert trace.epistemic_state["evidence_sufficiency"] == 0.5  # 1 of 2 critical claims supported
    assert len(trace.epistemic_state["unresolved_requirements"]) == 1
    assert trace.abstained is True


def test_adversarial_nli_negation():
    """Scenario 3: Explicit negation ('did not win') triggers contradiction veto."""
    corpus = {"best picture": [{"title": "Oscar Records", "sentences": ["Inception did not win Best Picture."]}]}
    retriever = MockRetriever(corpus)
    llm = MockLLM(default_resp="Yes")
    nli = MockNLI([("yes", "oscar records", 0.02, 0.93)])

    engine = AdaptiveERAGEngine()
    item = {"id": "q_neg", "question": "Did Inception win Best Picture?", "answer": "No"}
    trace = engine.run(item, retriever, llm, nli)

    assert trace.abstained is True
    assert trace.output_reason == "abstained_contradiction_veto"


def test_adversarial_nli_entity_mismatch():
    """Scenario 4: Entity mismatch (wrong subject entity in passage) triggers contradiction/abstention."""
    corpus = {"smith": [{"title": "John Smith (Actor)", "sentences": ["John Smith was born in 1980, while Jane Smith was born in 1990."]}]}
    retriever = MockRetriever(corpus)
    llm = MockLLM(default_resp="1990")
    nli = MockNLI([("1990", "john smith", 0.04, 0.89)])

    engine = AdaptiveERAGEngine()
    item = {"id": "q_ent_mismatch", "question": "When was John Smith born?", "answer": "1980"}
    trace = engine.run(item, retriever, llm, nli)

    assert trace.abstained is True
    assert trace.output_reason == "abstained_contradiction_veto"


def test_adversarial_nli_temporal_mismatch():
    """Scenario 5: Temporal mismatch (wrong year/date) triggers contradiction."""
    corpus = {"apollo": [{"title": "Apollo 11", "sentences": ["Apollo 11 landed on the Moon in July 1969."]}]}
    retriever = MockRetriever(corpus)
    llm = MockLLM(default_resp="1968")
    nli = MockNLI([("1968", "apollo 11", 0.01, 0.95)])

    engine = AdaptiveERAGEngine()
    item = {"id": "q_temp_mismatch", "question": "When did Apollo 11 land?", "answer": "1969"}
    trace = engine.run(item, retriever, llm, nli)

    assert trace.abstained is True
    assert trace.epistemic_state["contradiction_risk"] >= 0.90


def test_adversarial_nli_irrelevant_passages():
    """Scenario 6: Irrelevant passages leave claim unverified and abstain rather than guessing."""
    corpus = {"default": [{"title": "Quantum Mechanics", "sentences": ["Wave-particle duality is a concept in physics."]}]}
    retriever = MockRetriever(corpus)
    llm = MockLLM(default_resp="London")
    nli = MockNLI()  # Default returns (0.10, 0.05)

    engine = AdaptiveERAGEngine(ceilings=EmergencyCeilings(max_reasoning_hops=1, max_sc_samples=1))
    item = {"id": "q_irrel", "question": "Where was Christopher Nolan born?", "answer": "London"}
    trace = engine.run(item, retriever, llm, nli)

    assert trace.epistemic_state["evidence_sufficiency"] == 0.0
    assert trace.abstained is True


def test_adversarial_nli_surface_disjoint_useful_bridge_passage():
    """Scenario 7: Alias/coreference bridge passage with disjoint keywords MUST NOT be filtered out."""
    evaluator = EvidenceEvaluator(verification_mode="safe")
    graph = AdaptiveBeliefGraph()
    bridge_claim = graph.add_claim("c0", "Christopher Nolan directed Inception.", is_answer_bearing=False, c0=0.50)
    ans_claim = graph.add_claim("c1", "Christopher Nolan was born in London.", is_answer_bearing=True, c0=0.50, depends_on=["c0"])

    # Passage uses alias ("The British-American filmmaker" & "his 2010 dream-heist blockbuster") without "Christopher Nolan" or "Inception"
    disjoint_bridge_passage = {
        "title": "2010 Cinema Retrospective",
        "sentences": ["The British-American filmmaker behind the 2010 dream-heist blockbuster crafted the screenplay over ten years."],
    }

    pairs = evaluator.select_pairs_for_verification(graph, [disjoint_bridge_passage], only_critical=True)
    # Both critical claims MUST be evaluated against the surface-disjoint bridge passage
    assert len(pairs) == 2
    assert {c.id for c, _ in pairs} == {"c0", "c1"}


# -----------------------------------------------------------------------------
# 5. Independent Tests for All 6 Distinct Epistemic Variables
# -----------------------------------------------------------------------------

def test_epistemic_var_1_claim_confidence_is_explicit_heuristic():
    graph = AdaptiveBeliefGraph(w_s=1.8, w_c=2.5)
    graph.add_claim("c0", "Claim text", is_answer_bearing=True, c0=0.50)
    graph.add_evidence("e1", "Doc", "Claim text")
    graph.add_nli_verification("e1", "c0", p_ent=0.90, p_con=0.02)
    graph.update()

    state = AdaptiveReasoningController().compute_epistemic_state(graph)
    detail = state.claim_confidence_details["c0"]
    assert detail["is_calibrated"] is False
    assert abs(detail["raw_logit"] - 1.62) < 1e-4
    assert detail["heuristic_conf"] > 0.80


def test_epistemic_var_2_answer_confidence_weakest_link():
    graph = AdaptiveBeliefGraph(w_s=1.8, w_c=2.5, propagate=True)
    graph.add_claim("c0", "Weak premise", is_answer_bearing=False, c0=0.50)
    graph.add_claim("c1", "Strong premise", is_answer_bearing=False, c0=0.50)
    graph.add_claim("c2", "Conclusion", is_answer_bearing=True, c0=0.50, depends_on=["c0", "c1"])
    graph.add_evidence("e1", "D1", "Strong premise")
    graph.add_evidence("e2", "D2", "Conclusion")
    graph.add_nli_verification("e1", "c1", p_ent=0.99, p_con=0.01)
    graph.add_nli_verification("e2", "c2", p_ent=0.99, p_con=0.01)
    graph.update()

    state = AdaptiveReasoningController().compute_epistemic_state(graph)
    # Even though c1 and c2 are ~0.85, c0 is unverified at 0.50 -> answer_confidence dragged down to 0.50
    assert state.answer_confidence == pytest.approx(0.50, abs=1e-4)
    assert state.answer_confidence_detail["limiting_claim_id"] == "c0"


def test_epistemic_var_3_evidence_sufficiency_numerator_denominator():
    ctrl = AdaptiveReasoningController()
    # Empty graph must yield 0.0, NOT 1.0
    empty_state = ctrl.compute_epistemic_state(AdaptiveBeliefGraph())
    assert empty_state.evidence_sufficiency == 0.0
    assert empty_state.evidence_sufficiency_detail["total_critical_claims"] == 0

    graph = AdaptiveBeliefGraph()
    graph.add_claim("c0", "P1", is_answer_bearing=False, c0=0.50)
    graph.add_claim("c1", "P2", is_answer_bearing=False, c0=0.50)
    graph.add_claim("c2", "Ans", is_answer_bearing=True, c0=0.50, depends_on=["c0", "c1"])
    graph.add_evidence("e0", "Doc", "P1")
    graph.add_nli_verification("e0", "c0", p_ent=0.90, p_con=0.01)
    graph.update()

    state = ctrl.compute_epistemic_state(graph)
    assert state.evidence_sufficiency == pytest.approx(1.0 / 3.0)
    assert state.evidence_sufficiency_detail["supported_critical_claims"] == 1
    assert state.evidence_sufficiency_detail["total_critical_claims"] == 3
    assert set(state.evidence_sufficiency_detail["unsupported_claim_ids"]) == {"c1", "c2"}


def test_epistemic_var_4_dependency_completeness_structured():
    graph = AdaptiveBeliefGraph()
    graph.add_claim("c0", "Bridge", is_answer_bearing=False, c0=0.50)
    graph.add_claim("c1", "Answer", is_answer_bearing=True, c0=0.50, depends_on=["c0", "c_missing"])
    graph.update()

    state = AdaptiveReasoningController().compute_epistemic_state(graph)
    rep = state.dependency_completeness_detail
    assert state.dependency_completeness is False
    assert rep["is_complete"] is False
    assert "c_missing" in rep["missing_dependency_ids"]
    assert rep["individual_status"]["c0"] == "unverified"
    assert ["c0", "c1"] in rep["unverified_critical_paths"]


def test_epistemic_var_5_contradiction_risk():
    graph = AdaptiveBeliefGraph()
    graph.add_claim("c0", "P1", is_answer_bearing=False, c0=0.50)
    graph.add_claim("c1", "Ans", is_answer_bearing=True, c0=0.50, depends_on=["c0"])
    graph.add_evidence("e_con", "Contra", "False")
    graph.add_nli_verification("e_con", "c0", p_ent=0.05, p_con=0.87)
    graph.update()

    state = AdaptiveReasoningController().compute_epistemic_state(graph)
    assert state.contradiction_risk == pytest.approx(0.87)
    assert state.contradiction_risk_detail["per_claim_max_contradiction"]["c0"] == pytest.approx(0.87)
    assert len(state.contradiction_risk_detail["contradicting_evidence"]) == 1


def test_epistemic_var_6_unresolved_requirements_preserves_details():
    graph = AdaptiveBeliefGraph()
    graph.add_claim("c0", "Bridge premise text", is_answer_bearing=False, c0=0.50)
    graph.add_claim("c1", "Target answer text", is_answer_bearing=True, c0=0.50, depends_on=["c0"])
    graph.update()

    state = AdaptiveReasoningController().compute_epistemic_state(graph)
    assert len(state.unresolved_requirements) == 2
    texts = {r["text"] for r in state.unresolved_requirements}
    assert texts == {"Bridge premise text", "Target answer text"}
    assert all("reason" in r and "status" in r for r in state.unresolved_requirements)


# -----------------------------------------------------------------------------
# 6. Emergency Safety Ceilings Validation
# -----------------------------------------------------------------------------

def test_emergency_ceiling_graceful_halt_and_never_misreported():
    """Ceiling-triggered termination preserves state, logs exact reason, and never reports evidence completion."""
    corpus = {
        "default": [{"title": "Unhelpful Doc", "sentences": ["Nothing relevant here."]}]
    }
    retriever = MockRetriever(corpus)
    llm = MockLLM(default_resp="Guessed Answer")
    nli = MockNLI()  # Low entailment -> evidence remains unverified -> tries to continue

    # Tight ceiling: 1 LLM call max -> draft succeeds (1 call), next step hits max_llm_calls ceiling!
    tight_ceilings = EmergencyCeilings(max_llm_calls=1, max_reasoning_hops=3)
    engine = AdaptiveERAGEngine(ceilings=tight_ceilings)

    item = {"id": "q_ceiling_01", "question": "Where was the director of Inception born?", "answer": "London"}
    trace = engine.run(item, retriever, llm, nli)

    assert trace.budget_trace["ceiling_breached"] is True
    assert trace.budget_trace["breached_dimension"] == "max_llm_calls"
    assert trace.budget_trace["ceiling_state_snapshot"] is not None
    assert len(trace.budget_trace["unresolved_at_termination"]) >= 1
    assert trace.stop_reason == "emergency_ceiling:max_llm_calls"
    assert trace.completed_by_evidence is False
    assert trace.abstained is True
    assert trace.output_reason == "abstained_ceiling:max_llm_calls"


def test_evidence_evaluator_filters_same_passage_and_different_entity_false_contradictions():
    """Verify false-contradiction filters keep genuine grounded contradictions while suppressing distractor noise."""
    evaluator = EvidenceEvaluator()
    graph = AdaptiveBeliefGraph()
    c = graph.add_claim("c0", "Carol Ann Duffy wrote Havisham in 1993.", is_answer_bearing=True, c0=0.50)

    # 1. Supporting passage whose background window also triggered high raw contradiction
    p_havisham = {"title": "Havisham", "sentences": ["Havisham is a 1993 poem by Carol Ann Duffy about Miss Havisham."]}
    # 2. Different-entity distractor (Glenn Chandler != Carol Ann Duffy)
    p_distractor = {"title": "Glenn Chandler", "sentences": ["Glenn Chandler is a Scottish playwright."]}
    # 3. Different first name sharing surname (Edward Ullman != Berthold Louis Ullman)
    c_ullman = graph.add_claim("c1", "Berthold Louis Ullman died in Rome.", is_answer_bearing=False, c0=0.50)
    p_edward = {"title": "Edward Ullman", "sentences": ["Edward Ullman was an American geographer."]}
    # 4. Omission noise: mentions entity name without predicate overlap or negation
    c_feynman = graph.add_claim("c2", "Joan Feynman is an astrophysicist who studied solar wind.", is_answer_bearing=False, c0=0.50)
    p_son = {"title": "Charles Hirshberg", "sentences": ["Charles Hirshberg is an author whose mother is Joan Feynman."]}

    evaluator.apply_verifications(graph, [
        (c, p_havisham, 0.99, 0.98),
        (c, p_distractor, 0.01, 0.99),
        (c_ullman, p_edward, 0.01, 0.99),
        (c_feynman, p_son, 0.01, 0.99),
    ])
    graph.update()

    assert graph.claims["c0"].status == "supported"
    assert graph.claims["c0"].eff > 0.80
    assert graph.claims["c1"].status == "unverified"  # NOT falsely refuted by Edward Ullman!
    assert graph.claims["c2"].status == "unverified"  # NOT falsely refuted by omission in Charles Hirshberg!


def test_evidence_evaluator_primary_support_guards_against_secondary_omission_and_disambiguation():
    """Strong primary support must not be overturned by non-negated secondary omission or disambiguation distractors."""
    evaluator = EvidenceEvaluator()
    graph = AdaptiveBeliefGraph()
    c_dir = graph.add_claim("c0", "Jean de Limur directed the film La Grande Meute.", is_answer_bearing=True, c0=0.50)
    c_idol = graph.add_claim("c1", "The third season of American Idol aired in 2004.", is_answer_bearing=True, c0=0.50)
    c_loc = graph.add_claim("c2", "Cromwell station is located in Glen Burnie, Maryland.", is_answer_bearing=True, c0=0.50)

    p_film = {"title": "La Grande Meute", "sentences": ["La Grande Meute is a 1945 French film directed by Jean de Limur."]}
    p_bio_omission = {"title": "Jean de Limur", "sentences": ["Jean de Limur directed La Garconne and The Letter."]}
    p_s3 = {"title": "American Idol (season 3)", "sentences": ["The third season of American Idol aired in 2004."]}
    p_s16 = {"title": "American Idol (season 16)", "sentences": ["American Idol (season 16) aired in 2018."]}
    p_crom = {"title": "Cromwell station", "sentences": ["Cromwell station is a station in Glen Burnie, Maryland."]}
    p_linth = {"title": "Linthicum station", "sentences": ["Linthicum station is in Linthicum Heights, Maryland, serving trains to Cromwell station."]}

    evaluator.apply_verifications(graph, [
        (c_dir, p_film, 0.998, 0.001),
        (c_dir, p_bio_omission, 0.001, 0.93),
        (c_idol, p_s3, 0.998, 0.001),
        (c_idol, p_s16, 0.001, 0.999),
        (c_loc, p_crom, 0.998, 0.001),
        (c_loc, p_linth, 0.001, 0.985),
    ])
    graph.update()

    assert graph.claims["c0"].status == "supported"
    assert graph.claims["c1"].status == "supported"
    assert graph.claims["c2"].status == "supported"


def test_evidence_evaluator_numeric_entity_and_sentence_local_negation():
    """Numbered entities ('10 Hudson Yards') must not match sibling sites ('500 West 30th Street ... Hudson Yards'),
    and unrelated background negations must not bypass secondary omission guards."""
    evaluator = EvidenceEvaluator()
    graph = AdaptiveBeliefGraph()
    c_10hy = graph.add_claim("c0", "10 Hudson Yards was completed in 2016.", is_answer_bearing=True, c0=0.50)
    c_mormon = graph.add_claim("c1", "Joseph Smith Jr. found the sacred writings that became the Book of Mormon.", is_answer_bearing=True, c0=0.50)

    p_neighbor = {"title": "500 West 30th Street", "sentences": ["500 West 30th Street is outside the Hudson Yards Redevelopment Project."]}
    p_alma = {
        "title": "Alma the Younger",
        "sentences": [
            "According to the Book of Mormon, Alma the Younger was a prophet.",
            "These appellations are not used in the Book of Mormon directly.",
        ],
    }

    evaluator.apply_verifications(graph, [
        (c_10hy, p_neighbor, 0.001, 0.999),
        (c_mormon, p_alma, 0.001, 0.998),
    ])
    graph.update()

    assert graph.claims["c0"].status == "unverified"
    assert graph.claims["c1"].status == "unverified"


def test_engine_blocks_negated_answer_claim_and_entity_swap():
    """Decomposer integrity guards block 'X is not...' claims, fragments, and silent draft-entity swaps."""
    corpus = {
        "default": [{"title": "Random Show", "sentences": ["Sam Elliott is not married to Sue Lyon."]}],
        "cromwell": [{"title": "Cromwell station", "sentences": ["Cromwell station is in Anne Arundel County."]}],
    }
    retriever = MockRetriever(corpus)
    # Hallucinated draft "Sue Lyon" with LLM emitting a negated answer claim -> must NOT get supported!
    bad_claims = '{"claims": [{"text": "Sue Lyon is not the wife of Sam Elliott.", "answer": true, "depends_on": []}]}'
    llm = MockLLM(responses={"candidate answer verbatim": bad_claims}, default_resp="Sue Lyon")
    nli = MockNLI([("is not", "random show", 0.95, 0.01)])
    engine = AdaptiveERAGEngine(ceilings=EmergencyCeilings(max_reasoning_hops=0, max_sc_samples=0))
    trace = engine.run({"id": "q_neg_swap", "question": "Who is the wife of Sam Elliott?", "answer": "Katharine Ross"}, retriever, llm, nli)
    assert trace.abstained is True
    assert trace.completed_by_evidence is False

    # Draft "Baltimore County" while decomposer swaps in "Anne Arundel County" -> must NOT accept "Baltimore County"!
    swap_claims = '{"claims": [{"text": "Cromwell station is in Anne Arundel County.", "answer": true, "depends_on": []}]}'
    llm2 = MockLLM(responses={"candidate answer verbatim": swap_claims}, default_resp="Baltimore County")
    nli2 = MockNLI([("anne arundel", "cromwell", 0.99, 0.01), ("baltimore county", "cromwell", 0.02, 0.95)])
    trace2 = engine.run({"id": "q_ent_swap", "question": "Cromwell station is in which county?", "answer": "Anne Arundel County"}, retriever, llm2, nli2)
    assert trace2.prediction != "Baltimore County"
    assert trace2.abstained is True


def test_engine_links_orphaned_bridge_premise_and_computes_weakest_link():
    """Orphaned premise c0 must still link to answer claim c1 so unverified c0 prevents false high confidence."""
    corpus = {"ullman": [{"title": "Vatican City", "sentences": ["Vatican City has an area of 110 acres."]}]}
    retriever = MockRetriever(corpus)
    orphan_claims = '{"claims": [{"text": "Berthold Louis Ullman died in Vatican City.", "answer": false, "depends_on": []}, {"text": "Vatican City has an area of 110 acres.", "answer": true, "depends_on": []}]}'
    llm = MockLLM(responses={"candidate answer verbatim": orphan_claims}, default_resp="110")
    nli = MockNLI([("110 acres", "vatican city", 0.99, 0.01), ("ullman", "vatican city", 0.05, 0.05)])
    engine = AdaptiveERAGEngine(ceilings=EmergencyCeilings(max_reasoning_hops=0, max_sc_samples=0))
    trace = engine.run({"id": "q_orphan", "question": "Where did Ullman die and how large is it?", "answer": "110"}, retriever, llm, nli)
    assert trace.epistemic_state["evidence_sufficiency"] == 0.5
    assert trace.epistemic_state["answer_confidence"] <= 0.55
    assert trace.abstained is True


def test_engine_strips_non_final_meta_claim_and_normalizes_punctuation():
    """Exp A: Bare 'Answer: X' claims at c0 must be stripped and claims must end with terminal punctuation."""
    corpus = {"thunderbirds": [{"title": "Thunderbirds (1952 film)", "sentences": ["Thunderbirds features the 45th Infantry Division."]}]}
    retriever = MockRetriever(corpus)
    meta_c0 = '{"claims": [{"text": "Answer: 45th Infantry Division", "answer": false, "depends_on": []}, {"text": "Thunderbirds features the 45th Infantry Division", "answer": true, "depends_on": [0]}]}'
    llm = MockLLM(responses={"candidate answer verbatim": meta_c0}, default_resp="45th Infantry Division")
    nli = MockNLI([("division.", "thunderbirds", 0.99, 0.01), ("answer:", "thunderbirds", 0.01, 0.99)])
    engine = AdaptiveERAGEngine(ceilings=EmergencyCeilings(max_reasoning_hops=0, max_sc_samples=0))
    trace = engine.run({"id": "q_meta_c0", "question": "What division did Thunderbirds feature?", "answer": "45th Infantry Division"}, retriever, llm, nli)
    assert trace.abstained is False
    assert trace.prediction == "45th Infantry Division"
    claims = trace.graph_snapshot["claims"]
    assert len(claims) == 1
    assert claims[0]["text"].endswith(".")


def test_engine_single_sentence_entailment_rescue_neutral_only():
    """Exp B: When window=2 returns neutral on multi-sentence prose, single-sentence entailment rescues support without altering p_con."""
    import numpy as np

    class FakeProbNLI:
        def __init__(self):
            self.i_ent = 1
            self.i_con = 0

        def best(self, claim, passage):
            return (0.10, 0.05)  # Neutral window=2

        def _probs(self, wins, claim):
            return np.array([[0.01, 0.96, 0.03] if "completed in 2016" in w else [0.02, 0.05, 0.93] for w in wins])

    corpus = {"building": [{"title": "10 Hudson Yards", "sentences": ["10 Hudson Yards was completed in 2016.", "Adjacent unimportant tower sentence."]}]}
    retriever = MockRetriever(corpus)
    claims_json = '{"claims": [{"text": "10 Hudson Yards was completed in 2016.", "answer": true, "depends_on": []}]}'
    llm = MockLLM(responses={"candidate answer verbatim": claims_json}, default_resp="10 Hudson Yards")
    engine = AdaptiveERAGEngine(ceilings=EmergencyCeilings(max_reasoning_hops=0, max_sc_samples=0))
    trace = engine.run({"id": "q_sent_rescue", "question": "Which building finished in 2016?", "answer": "10 Hudson Yards"}, retriever, llm, FakeProbNLI())
    assert trace.abstained is False
    assert trace.prediction == "10 Hudson Yards"


def test_evidence_evaluator_strict_same_sentence_negation_and_coherence():
    """Exp C: Negation in adjacent sentence must not bleed into neighbor entity sentence; moderate p_ent>=theta_s without negation suppresses self-contradiction."""
    evaluator = EvidenceEvaluator()
    graph = AdaptiveBeliefGraph()
    c_fass = graph.add_claim("c0", "Rainer Werner Fassbinder died on 10 June 1982.", is_answer_bearing=True, c0=0.50)
    c_philip = graph.add_claim("c1", "Louis of France (1264-1276) was the son of Philip III of France.", is_answer_bearing=True, c0=0.50)

    p_fass = {"title": "Rainer Werner Fassbinder", "sentences": ["Rainer Werner Fassbinder died on 10 June 1982."]}
    p_miss_lovely = {
        "title": "Miss Lovely",
        "sentences": [
            "Critics called it a shock to the system unlike anything I'd never seen.",
            "It has been compared to Rainer Werner Fassbinder's work.",
        ],
    }
    p_philip = {
        "title": "Philip III of France",
        "sentences": ["Philip III had a son Louis of France (1264-1276).", "His father Louis IX died in Tunis."],
    }

    evaluator.apply_verifications(graph, [
        (c_fass, p_fass, 0.997, 0.001),
        (c_fass, p_miss_lovely, 0.001, 0.999),
        (c_philip, p_philip, 0.515, 0.995),
    ])
    graph.update()

    assert graph.claims["c0"].status == "supported"
    assert graph.claims["c1"].status == "supported"




