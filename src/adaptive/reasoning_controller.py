"""Module 6: Adaptive Reasoning Controller.

Orchestrates conditional self-consistency, epistemic state extraction across
six distinct variables, and evidence-first stopping rules.

Sample-Accounting Policy:
- The initial draft (`temperature=0.0`) is a preliminary deterministic candidate answer.
  It is NOT an i.i.d. stochastic (`temperature=0.7`) sample, so it is tracked separately
  as `initial_draft_calls=1` and NEVER double-counted in `sc_samples`.
- When independent evidence verification satisfies sufficiency, completeness, and
  non-contradiction criteria, the system terminates with 1 completion (`sc_samples=0`).
- Conditional self-consistency (`temperature=0.7`) runs ONLY when uncertainty remains,
  allocating 1 sample at a time up to `budget_mgr.ceilings.max_sc_samples` (default 5).
"""

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.adaptive.answer import AnswerAbstentionController
from src.adaptive.budget import AdaptiveBudgetManager
from src.adaptive.evidence import EvidenceEvaluator
from src.adaptive.graph import AdaptiveBeliefGraph, EdgeType
from src.adaptive.query_analyzer import QueryAnalyzer, QueryProfile
from src.adaptive.retrieval_controller import AdaptiveRetrievalController
from src.eval.metrics import normalize_answer
from src.llm.prompts import answer_messages


@dataclass
class EpistemicState:
    """Six distinct epistemic variables with explicit semantics and breakdowns."""
    answer_confidence: float = 0.0
    evidence_sufficiency: float = 0.0
    dependency_completeness: bool = False
    contradiction_risk: float = 0.0
    unresolved_requirements: List[Dict[str, Any]] = field(default_factory=list)
    claim_confidences: Dict[str, float] = field(default_factory=dict)

    # Detailed breakdowns preventing information collapse
    claim_confidence_details: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    answer_confidence_detail: Dict[str, Any] = field(default_factory=dict)
    evidence_sufficiency_detail: Dict[str, Any] = field(default_factory=dict)
    dependency_completeness_detail: Dict[str, Any] = field(default_factory=dict)
    contradiction_risk_detail: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AdaptiveExecutionTrace:
    """Full execution trace of adaptive decisions, budget, and epistemic state."""
    question_id: str
    dataset: str
    system: str = "erag_adaptive"
    retriever: str = "dense"
    question: str = ""
    gold_answer: str = ""
    prediction: str = ""
    draft_answer: str = ""
    abstained: bool = False
    completed_by_evidence: bool = False
    output_reason: str = "answered"
    stop_reason: str = "sufficient_evidence_verified"
    total_hops: int = 0
    query_profile: Dict[str, Any] = field(default_factory=dict)
    epistemic_state: Dict[str, Any] = field(default_factory=dict)
    adaptive_decisions: Dict[str, Any] = field(default_factory=dict)
    budget_trace: Dict[str, Any] = field(default_factory=dict)
    pool_titles: List[str] = field(default_factory=list)
    pool_passages: List[Dict[str, Any]] = field(default_factory=list)
    graph_snapshot: Dict[str, Any] = field(default_factory=dict)


class AdaptiveReasoningController:
    """Coordinates conditional sampling, epistemic state extraction, and stopping rules."""

    def __init__(
        self,
        query_analyzer: Optional[QueryAnalyzer] = None,
        retrieval_controller: Optional[AdaptiveRetrievalController] = None,
        evidence_evaluator: Optional[EvidenceEvaluator] = None,
        answer_controller: Optional[AnswerAbstentionController] = None,
        theta_fast: float = 0.80,
        theta_gap: float = 0.60,
        theta_abs: float = 0.40,
        theta_contradiction: float = 0.80,
    ):
        self.query_analyzer = query_analyzer or QueryAnalyzer()
        self.retrieval_controller = retrieval_controller or AdaptiveRetrievalController(
            theta_gap=theta_gap,
            theta_fast=theta_fast,
            theta_contradiction=theta_contradiction,
        )
        self.evidence_evaluator = evidence_evaluator or EvidenceEvaluator()
        self.answer_controller = answer_controller or AnswerAbstentionController(
            theta_abs=theta_abs,
            theta_veto_c=theta_contradiction,
        )
        self.theta_fast = theta_fast
        self.theta_gap = theta_gap
        self.theta_abs = theta_abs
        self.theta_contradiction = theta_contradiction

    def conditional_self_consistency(
        self,
        llm: Any,
        question: str,
        pool: List[Dict[str, Any]],
        draft: str,
        epistemic_state: EpistemicState,
        budget_mgr: AdaptiveBudgetManager,
        temperature: float = 0.7,
    ) -> Tuple[float, int, str, str]:
        """Conditionally draw stochastic completions only when epistemic uncertainty remains.

        Note: Never forces a minimum of 2 samples. Returns (consensus_ratio, sc_samples_drawn,
        sc_stop_reason, selected_candidate_answer).
        """
        # 1. If independent evidence already satisfies all criteria, accept single draft (0 SC calls)
        if (
            epistemic_state.evidence_sufficiency == 1.0
            and epistemic_state.dependency_completeness
            and epistemic_state.contradiction_risk < self.theta_contradiction
            and epistemic_state.answer_confidence >= self.theta_fast
        ):
            return epistemic_state.answer_confidence, 0, "skipped_sufficient_evidence", draft

        # 2. Check dynamic operating budget + emergency ceilings before drawing first sample
        authorized, auth_reason = budget_mgr.should_continue_operation(
            "sc_sample", epistemic_state, answer_disagreement=False
        )
        if not authorized:
            return epistemic_state.answer_confidence, 0, auth_reason, draft

        # 3. Draw stochastic samples incrementally, 1 at a time, up to emergency max_sc_samples
        max_sc = budget_mgr.ceilings.max_sc_samples
        samples: List[str] = []
        msgs = answer_messages(question, pool)
        norm_draft = normalize_answer(draft)

        for i in range(max_sc):
            if i > 0:
                has_disagreement = any(normalize_answer(s) != norm_draft for s in samples) or len({normalize_answer(s) for s in samples}) > 1
                authorized, auth_reason = budget_mgr.should_continue_operation(
                    "sc_sample", epistemic_state, answer_disagreement=has_disagreement
                )
                if not authorized:
                    norm_samples = [normalize_answer(s) for s in samples]
                    counts = Counter(norm_samples)
                    top_norm, top_cnt = counts.most_common(1)[0]
                    best_raw = next(s for s in samples if normalize_answer(s) == top_norm)
                    return float(top_cnt / len(samples)), len(samples), auth_reason, best_raw

            tracker = getattr(budget_mgr, "legacy_tracker", None)
            in_before = getattr(tracker, "in_tokens", 0) if tracker else 0
            out_before = getattr(tracker, "out_tokens", 0) if tracker else 0

            resp = llm.chat(msgs, tracker, temperature=temperature, sample_idx=i)

            in_delta = (getattr(tracker, "in_tokens", 0) - in_before) if tracker else 100
            out_delta = (getattr(tracker, "out_tokens", 0) - out_before) if tracker else 20
            budget_mgr.record_llm_call(
                in_tokens=max(0, in_delta),
                out_tokens=max(0, out_delta),
                role="sc_sample",
            )
            samples.append(resp)

            norm_samples = [normalize_answer(s) for s in samples]
            counts = Counter(norm_samples)
            top_norm, top_cnt = counts.most_common(1)[0]

            # Stopping Condition A: First stochastic sample agrees with deterministic draft
            # and evidence is moderately present (no need for redundant samples; if evidence is
            # completely missing, stop SC and let Retrieval Hop 1 fetch missing evidence).
            if len(samples) == 1 and norm_samples[0] == norm_draft:
                return 0.75 if epistemic_state.evidence_sufficiency > 0 else 0.50, 1, "agreed_with_draft", draft

            # Stopping Condition B: Two or more stochastic samples reach unanimous consensus
            if len(samples) >= 2 and top_cnt == len(samples):
                best_raw = next(s for s in samples if normalize_answer(s) == top_norm)
                return float(top_cnt / len(samples)), len(samples), "unanimous_sc_consensus", best_raw

            # Stopping Condition C: Strict majority achieved across at least 3 stochastic samples
            if len(samples) >= 3 and top_cnt > (max_sc / 2.0):
                best_raw = next(s for s in samples if normalize_answer(s) == top_norm)
                return float(top_cnt / len(samples)), len(samples), "majority_sc_reached", best_raw

        if not samples:
            return epistemic_state.answer_confidence, 0, "no_samples_drawn", draft

        norm_samples = [normalize_answer(s) for s in samples]
        counts = Counter(norm_samples)
        top_norm, top_cnt = counts.most_common(1)[0]
        best_raw = next(s for s in samples if normalize_answer(s) == top_norm)
        return float(top_cnt / len(samples)), len(samples), "max_sc_samples_reached", best_raw

    def compute_epistemic_state(self, graph: AdaptiveBeliefGraph) -> EpistemicState:
        """Compute all six distinct epistemic variables with explicit provenance."""
        critical_claims = graph.answer_critical_claims()
        ans_claim = graph.answer_claim()

        # 1. Claim Confidence (bounded logit-sigmoid heuristic scores, NOT calibrated probs)
        claim_confs = {cid: float(c.eff) for cid, c in graph.claims.items()}
        claim_details = {
            cid: {
                "raw_logit": float(c.raw_logit),
                "heuristic_conf": float(c.conf),
                "effective_conf": float(c.eff),
                "c0_prior": float(c.c0),
                "status": c.status,
                "is_calibrated": False,
            }
            for cid, c in graph.claims.items()
        }

        # 2. Answer Confidence (weakest-link min across ALL critical claims)
        limiting_claim = min(critical_claims, key=lambda c: c.eff) if critical_claims else None
        ans_conf = float(limiting_claim.eff) if limiting_claim else (float(ans_claim.eff) if ans_claim else 0.0)
        ans_detail = {
            "aggregation": "weakest_link_min",
            "answer_claim_id": ans_claim.id if ans_claim else None,
            "limiting_claim_id": limiting_claim.id if limiting_claim else None,
            "limiting_eff": float(limiting_claim.eff) if limiting_claim else 0.0,
            "is_calibrated": False,
        }

        # 3. Evidence Sufficiency (fraction of critical claims with verified NLI support)
        total_crit = len(critical_claims)
        if total_crit == 0:
            ev_sufficiency = 0.0
            supported_crit = 0
            unsupported_ids: List[str] = []
        else:
            supported_crit = sum(1 for c in critical_claims if c.status == "supported")
            unsupported_ids = [c.id for c in critical_claims if c.status != "supported"]
            ev_sufficiency = float(supported_crit / total_crit)

        ev_detail = {
            "supported_critical_claims": supported_crit,
            "total_critical_claims": total_crit,
            "unsupported_claim_ids": unsupported_ids,
        }

        # 4. Dependency Completeness (structured report with paths and missing IDs)
        dep_report = graph.dependency_completeness_report()
        dep_complete = bool(dep_report["is_complete"])

        # 5. Contradiction Risk (peak NLI contradiction edge weight across critical path)
        per_claim_con: Dict[str, float] = {}
        contradicting_ev: List[Dict[str, Any]] = []
        peak_con = 0.0
        for c in critical_claims:
            con_edges = [
                e for e in graph.edges
                if e.target_id == c.id and e.edge_type == EdgeType.CONTRADICTS
            ]
            c_max = max((e.weight for e in con_edges), default=0.0)
            per_claim_con[c.id] = float(c_max)
            if c_max > peak_con:
                peak_con = float(c_max)
            for e in con_edges:
                contradicting_ev.append({
                    "claim_id": c.id,
                    "evidence_id": e.source_id,
                    "contradiction_prob": float(e.weight),
                })

        con_detail = {
            "peak_critical_contradiction": peak_con,
            "per_claim_max_contradiction": per_claim_con,
            "contradicting_evidence": contradicting_ev,
        }

        # 6. Unresolved Requirements (actual missing/unverified/refuted claims & reasons)
        unresolved: List[Dict[str, Any]] = []
        for c in critical_claims:
            if c.status != "supported" or c.missing_deps:
                reason = "missing_dependency" if c.missing_deps else f"status_{c.status}"
                unresolved.append({
                    "claim_id": c.id,
                    "text": c.text,
                    "claim_type": c.claim_type,
                    "status": c.status,
                    "effective_conf": float(c.eff),
                    "missing_dependency_ids": list(c.declared_missing_ids),
                    "reason": reason,
                })

        return EpistemicState(
            answer_confidence=ans_conf,
            evidence_sufficiency=ev_sufficiency,
            dependency_completeness=dep_complete,
            contradiction_risk=peak_con,
            unresolved_requirements=unresolved,
            claim_confidences=claim_confs,
            claim_confidence_details=claim_details,
            answer_confidence_detail=ans_detail,
            evidence_sufficiency_detail=ev_detail,
            dependency_completeness_detail=dep_report,
            contradiction_risk_detail=con_detail,
        )
