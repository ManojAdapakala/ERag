"""Module 4: Adaptive Retrieval Controller.

Dynamically controls query targeting, top-k per retrieval operation, and stopping
decisions conditioned on the graph's epistemic state.

Terminology distinction:
- `top_k`: Number of candidate documents requested in one search call.
- `retrieval_op`: One search query execution against the retriever index.
- `hop`: One additional iterative reasoning/retrieval cycle after the initial stage.

All hard ceilings (max_pool_size, max_reasoning_hops) are owned exclusively by
AdaptiveBudgetManager, never hardcoded here.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set
from src.adaptive.graph import AdaptiveBeliefGraph, ClaimNode, EdgeType
from src.adaptive.query_analyzer import QueryProfile


@dataclass
class RetrievalDecision:
    """Action plan emitted by the retrieval controller."""
    should_retrieve: bool
    target_claim: Optional[ClaimNode]
    queries: List[str]
    dynamic_k: int
    stop_reason: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class AdaptiveRetrievalController:
    """Selects targeted queries and dynamic candidate top-k conditioned on graph gaps."""

    def __init__(
        self,
        theta_gap: float = 0.60,
        theta_fast: float = 0.80,
        theta_contradiction: float = 0.80,
        redundancy_threshold: float = 0.75,
    ):
        self.theta_gap = theta_gap
        self.theta_fast = theta_fast
        self.theta_contradiction = theta_contradiction
        self.redundancy_threshold = redundancy_threshold

    def plan_next_retrieval(
        self,
        graph: AdaptiveBeliefGraph,
        profile: QueryProfile,
        current_pool: List[Dict[str, Any]],
        hop: int,
        seen_titles: Set[str],
        remaining_pool_capacity: Optional[int] = None,
    ) -> RetrievalDecision:
        """Evaluate epistemic state after retrieval and decide whether to stop or expand."""
        critical_claims = graph.answer_critical_claims()
        if not critical_claims:
            return RetrievalDecision(
                should_retrieve=False,
                target_claim=None,
                queries=[],
                dynamic_k=0,
                stop_reason="no_critical_claims",
            )

        # Evaluate contradiction risk on critical path
        max_con = 0.0
        for c in critical_claims:
            con_weights = [
                e.weight for e in graph.edges
                if e.target_id == c.id and e.edge_type == EdgeType.CONTRADICTS
            ]
            if con_weights:
                max_con = max(max_con, max(con_weights))

        # Evidence-first stopping: stop immediately if critical chain is sufficiently supported,
        # complete, and free of strong contradictions.
        all_supported = all(
            c.status == "supported" and c.eff >= self.theta_fast and not c.missing_deps
            for c in critical_claims
        )
        if all_supported and max_con < self.theta_contradiction:
            return RetrievalDecision(
                should_retrieve=False,
                target_claim=None,
                queries=[],
                dynamic_k=0,
                stop_reason="sufficient_evidence_verified",
            )

        # Check pool capacity if budget manager provided remaining slots
        if remaining_pool_capacity is not None and remaining_pool_capacity <= 0:
            return RetrievalDecision(
                should_retrieve=False,
                target_claim=None,
                queries=[],
                dynamic_k=0,
                stop_reason="emergency_ceiling:max_pool_size",
            )

        # Identify weakest gap on the critical path (prioritizing missing/unverified/refuted)
        critical_gaps = [
            c for c in critical_claims
            if c.status != "supported" or c.eff < self.theta_gap or c.missing_deps
        ]
        if not critical_gaps:
            # If status is supported across critical claims but max_con is elevated, target contradicted claim
            if max_con >= self.theta_contradiction:
                critical_gaps = critical_claims
            else:
                return RetrievalDecision(
                    should_retrieve=False,
                    target_claim=None,
                    queries=[],
                    dynamic_k=0,
                    stop_reason="epistemic_convergence",
                )

        target = min(critical_gaps, key=lambda c: c.eff)
        dynamic_k = self._select_dynamic_k(target, profile, hop, remaining_pool_capacity)
        queries = self._formulate_queries(target, profile)

        return RetrievalDecision(
            should_retrieve=True,
            target_claim=target,
            queries=queries,
            dynamic_k=dynamic_k,
        )

    def _select_dynamic_k(
        self,
        target: ClaimNode,
        profile: QueryProfile,
        hop: int,
        remaining_pool_capacity: Optional[int],
    ) -> int:
        """Select candidate count k in [1, 4] bounded by remaining budget headroom."""
        if target.claim_type == "bridge" or target.eff < 0.35 or target.missing_deps:
            k = 3
        elif profile.reasoning_type == "comparison" and hop == 0:
            k = 4
        elif target.claim_type == "atomic" and target.eff >= 0.50:
            k = 2
        else:
            k = 2

        if remaining_pool_capacity is not None:
            k = max(1, min(k, remaining_pool_capacity))
        return k

    def _formulate_queries(self, target: ClaimNode, profile: QueryProfile) -> List[str]:
        """Construct targeted search queries for the gap claim."""
        queries = [target.text]
        matched_entities = [e for e in profile.entities if e.lower() in target.text.lower()]
        if matched_entities:
            queries.append(" ".join(matched_entities))
        return queries

    def check_evidence_redundancy(
        self,
        new_passages: List[Dict[str, Any]],
        seen_titles: Set[str],
    ) -> bool:
        """Check if retrieved candidates are overwhelmingly redundant with already-seen titles."""
        if not new_passages:
            return True
        novel_count = sum(1 for p in new_passages if p.get("title") not in seen_titles)
        novelty_ratio = novel_count / len(new_passages)
        return novelty_ratio < (1.0 - self.redundancy_threshold)
