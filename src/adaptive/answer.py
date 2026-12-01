"""Module 8: Answer and Abstention Controller.

Synthesizes the final answer or enforces calibrated abstention based on
contradiction veto, chain completeness, effective epistemic confidence,
and safety-ceiling integrity.
"""

from dataclasses import dataclass
from typing import Optional
from src.adaptive.graph import AdaptiveBeliefGraph


@dataclass
class AnswerDecision:
    """Final answer output with explicit epistemic and safety justification."""
    final_answer: str
    draft_answer: str
    abstained: bool
    output_reason: str
    answer_confidence: float
    critical_chain_verified: bool
    has_contradiction_veto: bool
    completed_by_evidence: bool


class AnswerAbstentionController:
    """Evaluates final belief graph state to decide whether to emit answer or abstain."""

    def __init__(
        self,
        theta_abs: float = 0.40,
        theta_veto_c: float = 0.80,
        theta_veto_s: float = 0.70,
    ):
        self.theta_abs = theta_abs
        self.theta_veto_c = theta_veto_c
        self.theta_veto_s = theta_veto_s

    def decide(
        self,
        graph: AdaptiveBeliefGraph,
        draft_answer: str,
        ceiling_breached: bool = False,
        breached_dimension: Optional[str] = None,
    ) -> AnswerDecision:
        """Evaluate graph, draft answer, and ceiling state to produce final decision."""
        critical_claims = graph.answer_critical_claims()
        ans_claim = graph.answer_claim()
        ans_eff = ans_claim.eff if ans_claim else 0.0

        # 1. Contradiction Veto: check if any critical claim has unmitigated contradiction
        has_contradiction_veto = False
        for c in critical_claims:
            con_edges = [
                e.weight for e in graph.edges
                if e.target_id == c.id and e.edge_type.value == "CONTRADICTS"
            ]
            sup_edges = [
                e.weight for e in graph.edges
                if e.target_id == c.id and e.edge_type.value == "SUPPORTS"
            ]
            max_con = max(con_edges) if con_edges else 0.0
            max_sup = max(sup_edges) if sup_edges else 0.0

            if max_con >= self.theta_veto_c and max_sup < self.theta_veto_s:
                has_contradiction_veto = True
                break

        # 2. Chain Completeness: check for missing dependencies, refuted claims, or unverified premises
        missing_dep_found = any(c.missing_deps or c.status == "refuted" for c in critical_claims)
        all_supported = bool(critical_claims) and all(c.status == "supported" for c in critical_claims)
        premises = [c for c in critical_claims if not c.is_answer_bearing]
        all_premises_supported = bool(premises) and all(c.status == "supported" for c in premises)
        supported_count = sum(1 for c in critical_claims if c.status == "supported")
        ev_sufficiency = (supported_count / len(critical_claims)) if critical_claims else 0.0

        # Critical chain is verified if all critical nodes are supported, OR (for multi-claim
        # compositional/comparison graphs) all upstream factual premises are supported with >=50%
        # critical evidence sufficiency and no contradiction/refutation.
        critical_chain_verified = (
            not missing_dep_found
            and (
                all_supported
                or (len(critical_claims) >= 2 and all_premises_supported and ev_sufficiency >= 0.50)
            )
        )

        # 3. Low Confidence Check
        low_confidence = (ans_eff < self.theta_abs) or not critical_chain_verified

        # 4. Decision Gate (ceiling terminations with unverified evidence NEVER count as evidence-verified)
        if has_contradiction_veto:
            final_answer = "unknown"
            abstained = True
            output_reason = "abstained_contradiction_veto"
            completed_by_evidence = False
        elif ceiling_breached and not critical_chain_verified:
            final_answer = "unknown"
            abstained = True
            output_reason = f"abstained_ceiling:{breached_dimension or 'unknown'}"
            completed_by_evidence = False
        elif missing_dep_found:
            final_answer = "unknown"
            abstained = True
            output_reason = "abstained_missing_dependency"
            completed_by_evidence = False
        elif low_confidence:
            final_answer = "unknown"
            abstained = True
            output_reason = "abstained_low_confidence"
            completed_by_evidence = False
        else:
            final_answer = draft_answer
            abstained = False
            output_reason = "answered"
            completed_by_evidence = True

        return AnswerDecision(
            final_answer=final_answer,
            draft_answer=draft_answer,
            abstained=abstained,
            output_reason=output_reason,
            answer_confidence=ans_eff,
            critical_chain_verified=critical_chain_verified,
            has_contradiction_veto=has_contradiction_veto,
            completed_by_evidence=completed_by_evidence,
        )
