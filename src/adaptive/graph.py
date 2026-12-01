"""Module 3: Claim Dependency Graph.

Explicit Directed Acyclic Graph (DAG) with typed edges for epistemic reasoning,
evidence verification, and weakest-link uncertainty propagation.

Mathematical note on confidence values:
`conf` and `eff` are bounded logit-sigmoid heuristic scores derived from prior
belief c0 and weighted NLI entailment/contradiction scores. They are NOT
calibrated probabilities unless subjected to post-hoc calibration.
"""

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Dict, List, Optional, Set, Tuple


class EdgeType(str, Enum):
    """Explicit semantic edge types connecting reasoning nodes."""
    SUPPORTS = "SUPPORTS"              # Evidence -> Claim (weight = NLI entailment score)
    CONTRADICTS = "CONTRADICTS"        # Evidence -> Claim (weight = NLI contradiction score)
    DEPENDS_ON = "DEPENDS_ON"          # Claim -> Claim (child relies on parent)
    DERIVED_FROM = "DERIVED_FROM"      # Claim -> Evidence / Generator
    RETRIEVED_FROM = "RETRIEVED_FROM"  # Evidence -> Query


def logit(p: float, eps: float = 0.05) -> float:
    """Bounded logit transformation: log(p / (1 - p)) clipped to [eps, 1 - eps]."""
    p_clipped = min(max(float(p), eps), 1.0 - eps)
    return math.log(p_clipped / (1.0 - p_clipped))


def sigmoid(z: float) -> float:
    """Numerically stable sigmoid function."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


@dataclass
class ClaimNode:
    """Node representing an atomic, bridge, or answer factual claim.

    Note: `conf` and `eff` are bounded heuristic belief scores in [0, 1], not calibrated probabilities.
    """
    id: str
    text: str
    claim_type: str = "atomic"  # atomic | bridge | final_answer | comparison
    is_answer_bearing: bool = False
    c0: float = 0.5
    raw_logit: float = 0.0
    conf: float = 0.5
    eff: float = 0.5
    status: str = "unverified"  # unverified | supported | refuted | ambiguous
    missing_deps: bool = False
    declared_missing_ids: List[str] = field(default_factory=list)
    is_calibrated: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvidenceNode:
    """Node representing a retrieved passage or evidence block."""
    id: str
    title: str
    text: str
    source_retriever: str = "dense"
    retrieval_hop: int = 0
    score: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphEdge:
    """Typed directed edge with numeric weight."""
    source_id: str
    target_id: str
    edge_type: EdgeType
    weight: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)


class CycleDetectedError(ValueError):
    """Raised when a proposed dependency edge introduces a directed cycle."""
    pass


class AdaptiveBeliefGraph:
    """Unified epistemic DAG governing claims, evidence, and weakest-link belief propagation."""

    def __init__(
        self,
        w_s: float = 1.8,
        w_c: float = 2.5,
        clip: float = 6.0,
        propagate: bool = True,
    ):
        self.w_s = float(w_s)
        self.w_c = float(w_c)
        self.clip = float(clip)
        self.propagate = propagate

        self.claims: Dict[str, ClaimNode] = {}
        self.evidence: Dict[str, EvidenceNode] = {}
        self.edges: List[GraphEdge] = []

    def add_claim(
        self,
        claim_id: str,
        text: str,
        is_answer_bearing: bool = False,
        c0: float = 0.5,
        claim_type: str = "atomic",
        depends_on: Optional[List[str]] = None,
    ) -> ClaimNode:
        """Add a claim node and register declared parent dependencies."""
        node = ClaimNode(
            id=claim_id,
            text=text,
            claim_type=claim_type,
            is_answer_bearing=is_answer_bearing,
            c0=c0,
            raw_logit=logit(c0),
            conf=c0,
            eff=c0,
        )
        self.claims[claim_id] = node

        if depends_on:
            for parent_id in depends_on:
                self.add_dependency(child_id=claim_id, parent_id=parent_id)

        return node

    def add_evidence(
        self,
        evidence_id: str,
        title: str,
        text: str,
        source_retriever: str = "dense",
        hop: int = 0,
        score: float = 0.0,
    ) -> EvidenceNode:
        """Add or retrieve an evidence node."""
        if evidence_id in self.evidence:
            return self.evidence[evidence_id]

        node = EvidenceNode(
            id=evidence_id,
            title=title,
            text=text,
            source_retriever=source_retriever,
            retrieval_hop=hop,
            score=score,
        )
        self.evidence[evidence_id] = node
        return node

    def add_dependency(self, child_id: str, parent_id: str) -> None:
        """Add a DEPENDS_ON edge: child depends on parent. Strictly validates acyclicity."""
        if child_id not in self.claims:
            raise KeyError(f"Child claim {child_id} not found in graph")
        if parent_id not in self.claims:
            self.claims[child_id].missing_deps = True
            if parent_id not in self.claims[child_id].declared_missing_ids:
                self.claims[child_id].declared_missing_ids.append(parent_id)
            return

        if child_id == parent_id:
            raise CycleDetectedError(f"Self-dependency detected on claim {child_id}")

        if self._is_reachable(source_id=parent_id, target_id=child_id):
            raise CycleDetectedError(f"Cycle detected: {parent_id} already reaches {child_id}")

        edge = GraphEdge(
            source_id=child_id,
            target_id=parent_id,
            edge_type=EdgeType.DEPENDS_ON,
            weight=1.0,
        )
        self.edges.append(edge)

    def _is_reachable(self, source_id: str, target_id: str) -> bool:
        """Check if target_id is reachable from source_id following DEPENDS_ON edges."""
        visited: Set[str] = set()
        queue = [source_id]
        while queue:
            curr = queue.pop(0)
            if curr == target_id:
                return True
            if curr in visited:
                continue
            visited.add(curr)
            parents = [
                e.target_id for e in self.edges
                if e.source_id == curr and e.edge_type == EdgeType.DEPENDS_ON
            ]
            queue.extend(parents)
        return False

    def add_nli_verification(
        self,
        evidence_id: str,
        claim_id: str,
        p_ent: float,
        p_con: float,
        theta_s: float = 0.5,
        theta_c: float = 0.5,
        p_neu: Optional[float] = None,
    ) -> None:
        """Register NLI verification edges between evidence and claim."""
        if claim_id not in self.claims or evidence_id not in self.evidence:
            return

        meta = {"p_ent": p_ent, "p_con": p_con}
        if p_neu is not None:
            meta["p_neu"] = p_neu

        if p_ent >= theta_s:
            self.edges.append(GraphEdge(
                source_id=evidence_id,
                target_id=claim_id,
                edge_type=EdgeType.SUPPORTS,
                weight=float(p_ent),
                metadata=meta,
            ))
        if p_con >= theta_c:
            self.edges.append(GraphEdge(
                source_id=evidence_id,
                target_id=claim_id,
                edge_type=EdgeType.CONTRADICTS,
                weight=float(p_con),
                metadata=meta,
            ))

    def update(self) -> "AdaptiveBeliefGraph":
        """Compute bounded logit-sigmoid belief updates and weakest-link topological propagation."""
        # Step 1: Logit-space heuristic update per claim
        for cid, claim in self.claims.items():
            sup_weights = [
                e.weight for e in self.edges
                if e.target_id == cid and e.edge_type == EdgeType.SUPPORTS
            ]
            con_weights = [
                e.weight for e in self.edges
                if e.target_id == cid and e.edge_type == EdgeType.CONTRADICTS
            ]

            z = logit(claim.c0) + self.w_s * sum(sup_weights) - self.w_c * sum(con_weights)
            z_clipped = max(-self.clip, min(self.clip, z))
            claim.raw_logit = float(z_clipped)
            claim.conf = sigmoid(z_clipped)

            has_sup = bool(sup_weights)
            has_con = bool(con_weights)
            max_sup = max(sup_weights, default=0.0)
            max_con = max(con_weights, default=0.0)
            if has_con and not has_sup:
                claim.status = "refuted"
            elif has_sup and not has_con:
                claim.status = "supported"
            elif has_sup and has_con:
                # Strong primary support (>=0.85) is not overturned by sub-veto contradiction noise (<0.80)
                if max_sup >= 0.85 and max_con < 0.80:
                    claim.status = "supported"
                else:
                    claim.status = "ambiguous"
            else:
                claim.status = "unverified"

        # Step 2: Weakest-link propagation in topological order
        # eff_i = min(conf_i, min_{p in parents(i)} eff_p)
        topo_order = self._get_topological_order()
        for cid in topo_order:
            claim = self.claims[cid]
            parents = [
                e.target_id for e in self.edges
                if e.source_id == cid and e.edge_type == EdgeType.DEPENDS_ON
            ]
            if self.propagate and parents:
                parent_effs = [self.claims[p].eff for p in parents if p in self.claims]
                claim.eff = min([claim.conf] + parent_effs)
            else:
                claim.eff = claim.conf

            if claim.status == "refuted":
                claim.eff = min(claim.eff, 0.15)
            elif claim.missing_deps:
                claim.eff = min(claim.eff, 0.20)

        return self

    def _get_topological_order(self) -> List[str]:
        """Compute topological ordering (dependencies processed before dependent claims)."""
        in_degree = {cid: 0 for cid in self.claims}
        children_map: Dict[str, List[str]] = {cid: [] for cid in self.claims}

        for e in self.edges:
            if e.edge_type == EdgeType.DEPENDS_ON and e.source_id in in_degree and e.target_id in in_degree:
                in_degree[e.source_id] += 1
                children_map[e.target_id].append(e.source_id)

        queue = [cid for cid, deg in in_degree.items() if deg == 0]
        order = []
        while queue:
            curr = queue.pop(0)
            order.append(curr)
            for child in children_map[curr]:
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    queue.append(child)

        for cid in self.claims:
            if cid not in order:
                order.append(cid)
        return order

    def answer_critical_claims(self) -> List[ClaimNode]:
        """Traverse backwards from answer-bearing claims along DEPENDS_ON edges."""
        ans_nodes = [c for c in self.claims.values() if c.is_answer_bearing]
        if not ans_nodes and self.claims:
            ans_nodes = [list(self.claims.values())[-1]]

        critical_ids: Set[str] = set()
        queue = [c.id for c in ans_nodes]
        while queue:
            curr = queue.pop(0)
            if curr not in critical_ids and curr in self.claims:
                critical_ids.add(curr)
                parents = [
                    e.target_id for e in self.edges
                    if e.source_id == curr and e.edge_type == EdgeType.DEPENDS_ON
                ]
                queue.extend(parents)

        return [self.claims[cid] for cid in sorted(critical_ids)]

    def answer_claim(self) -> Optional[ClaimNode]:
        """Return the answer-bearing claim with lowest effective confidence."""
        critical = [c for c in self.claims.values() if c.is_answer_bearing]
        if not critical:
            return list(self.claims.values())[-1] if self.claims else None
        return min(critical, key=lambda c: c.eff)

    def dependency_completeness_report(self) -> Dict[str, Any]:
        """Return structured dependency completeness analysis for critical paths."""
        critical = self.answer_critical_claims()
        if not critical:
            return {
                "is_complete": False,
                "individual_status": {},
                "missing_dependency_ids": [],
                "unverified_critical_paths": [],
            }

        individual_status = {c.id: c.status for c in critical}
        missing_ids: List[str] = []
        for c in critical:
            for mid in c.declared_missing_ids:
                if mid not in missing_ids:
                    missing_ids.append(mid)

        # Trace all critical paths from answer-bearing nodes back to roots
        ans_nodes = [c for c in critical if c.is_answer_bearing]
        if not ans_nodes:
            ans_nodes = [critical[-1]]

        unverified_paths: List[List[str]] = []

        def _walk_paths(node_id: str, current_path: List[str]) -> None:
            parents = [
                e.target_id for e in self.edges
                if e.source_id == node_id and e.edge_type == EdgeType.DEPENDS_ON and e.target_id in self.claims
            ]
            if not parents:
                # Reached root of path (reverse so it reads root -> ... -> answer)
                full_path = list(reversed(current_path))
                if any(
                    self.claims[nid].status != "supported" or self.claims[nid].missing_deps
                    for nid in full_path
                ):
                    unverified_paths.append(full_path)
                return
            for p in parents:
                _walk_paths(p, current_path + [p])

        for ans in ans_nodes:
            _walk_paths(ans.id, [ans.id])

        is_complete = (
            not missing_ids
            and not any(c.missing_deps for c in critical)
            and len(unverified_paths) == 0
        )

        return {
            "is_complete": is_complete,
            "individual_status": individual_status,
            "missing_dependency_ids": missing_ids,
            "unverified_critical_paths": unverified_paths,
        }

    def gaps(self, theta_gap: float = 0.6) -> List[ClaimNode]:
        """Identify claims that are unverified or fall below effective threshold."""
        return [
            c for c in self.claims.values()
            if c.status != "supported" or c.eff < theta_gap or c.missing_deps
        ]

    def to_json(self) -> Dict[str, Any]:
        """Serialize complete graph state into structured dictionary."""
        return {
            "claims": [vars(c).copy() for c in self.claims.values()],
            "evidence": [vars(e).copy() for e in self.evidence.values()],
            "edges": [
                {
                    "source": e.source_id,
                    "target": e.target_id,
                    "type": e.edge_type.value,
                    "weight": e.weight,
                }
                for e in self.edges
            ],
        }
