"""Module 1: Query Analyzer.

Performs fast, multi-dimensional structural decomposition of natural language queries
to produce a structured QueryProfile before retrieval begins.
Does NOT impose hard operational ceilings (ceilings live solely in AdaptiveBudgetManager).
"""

from dataclasses import dataclass, field
import re
from typing import List


@dataclass
class QueryProfile:
    """Multi-dimensional structural profile of an incoming query."""
    question: str
    estimated_hops: int
    entities: List[str]
    reasoning_type: str  # direct | comparison | bridge | compositional
    ambiguity_score: float  # [0.0, 1.0]
    bridge_risk: float      # [0.0, 1.0]
    expected_evidence_count: int
    initial_k: int          # Query-conditioned initial top-k policy (1..4)
    metadata: dict = field(default_factory=dict)


class QueryAnalyzer:
    """Analyzes question structure to estimate reasoning requirements without LLM calls."""

    COMPARISON_WORDS = {
        "both", "more", "less", "older", "younger", "earlier", "later", "faster", "slower",
        "taller", "shorter", "same", "different", "which", "compare", "first", "last",
        "either", "neither", "between", "surpass", "exceed",
    }

    BRIDGE_RELATIONS = {
        "director", "author", "writer", "creator", "founder", "mother", "father", "son",
        "daughter", "husband", "wife", "spouse", "inventor", "producer", "composer",
        "singer", "star", "actor", "actress", "leader", "president", "capital", "headquarters",
    }

    IGNORE_CAPS = {
        "The", "A", "An", "What", "Which", "Who", "Where", "When", "Why", "How", "In", "On",
        "At", "Is", "Was", "Are", "Were", "Did", "Do", "Does", "Both", "And", "Or", "If",
    }

    def analyze(self, question: str) -> QueryProfile:
        """Extract multi-dimensional profile from raw question string."""
        q = question.strip()
        entities = self._extract_entities(q)
        reasoning_type = self._classify_reasoning_type(q, entities)
        bridge_risk = self._estimate_bridge_risk(q, entities, reasoning_type)
        estimated_hops = self._estimate_hops(reasoning_type, bridge_risk, len(entities))
        ambiguity_score = self._estimate_ambiguity(q, entities)
        initial_k = self._select_initial_k(reasoning_type, len(entities), ambiguity_score, bridge_risk)
        expected_ev = max(1, estimated_hops)

        return QueryProfile(
            question=q,
            estimated_hops=estimated_hops,
            entities=entities,
            reasoning_type=reasoning_type,
            ambiguity_score=ambiguity_score,
            bridge_risk=bridge_risk,
            expected_evidence_count=expected_ev,
            initial_k=initial_k,
        )

    def _extract_entities(self, text: str) -> List[str]:
        """Extract named entities, quoted titles, and capitalized noun chunks."""
        entities: List[str] = []
        quoted = re.findall(r'"([^"]+)"|\'([^\']+)\'', text)
        for q1, q2 in quoted:
            item = (q1 or q2).strip()
            if len(item) >= 2 and item not in entities:
                entities.append(item)

        caps = re.findall(r'\b(?:[A-Z0-9][a-zA-Z0-9/\'-]*(?:\s+[A-Z0-9][a-zA-Z0-9/\'-]*)*)\b', text)
        for c in caps:
            cleaned = " ".join(w for w in c.split() if w not in self.IGNORE_CAPS).strip()
            if len(cleaned) >= 2 and cleaned not in entities:
                entities.append(cleaned)

        return entities

    def _classify_reasoning_type(self, text: str, entities: List[str]) -> str:
        """Classify question into direct, comparison, bridge, or compositional."""
        low = text.lower()
        words = set(re.findall(r'\w+', low))

        bridge_rel_hits = sum(
            1 for rel in self.BRIDGE_RELATIONS
            if f"{rel} of" in low or f"{rel} who" in low
        )
        if bridge_rel_hits >= 2 or (" that " in low and " who " in low):
            return "compositional"

        if words & self.COMPARISON_WORDS or " or " in low:
            if len(entities) >= 2 or any(w in words for w in ("both", "which", "same", "between")):
                return "comparison"

        if len(entities) >= 3:
            return "compositional"

        if bridge_rel_hits == 1:
            return "bridge"

        if len(entities) >= 2 and (" and " in low or " with " in low):
            return "bridge"

        if len(entities) >= 1 and any(marker in low for marker in (" that ", " whose ")):
            return "bridge"

        return "direct"

    def _estimate_bridge_risk(self, text: str, entities: List[str], r_type: str) -> float:
        """Estimate likelihood that question requires an unmentioned bridge entity."""
        if r_type == "bridge":
            return 0.85
        if r_type == "compositional":
            return 0.75
        if r_type == "comparison":
            return 0.35
        low = text.lower()
        if any(rel in low for rel in self.BRIDGE_RELATIONS):
            return 0.65
        return 0.15

    def _estimate_hops(self, r_type: str, bridge_risk: float, num_entities: int) -> int:
        """Estimate likely reasoning steps required."""
        if r_type == "compositional":
            return 3
        if r_type in ("bridge", "comparison") or bridge_risk >= 0.6:
            return 2
        if num_entities <= 1 and bridge_risk < 0.3:
            return 1
        return 2

    def _estimate_ambiguity(self, text: str, entities: List[str]) -> float:
        """Estimate lexical ambiguity: queries without clear entities have higher ambiguity."""
        words = text.split()
        if not entities:
            return 0.80
        entity_len = sum(len(e.split()) for e in entities)
        total_len = len(words)
        ratio = entity_len / max(1, total_len)
        return float(max(0.1, min(0.9, 1.0 - ratio)))

    def _select_initial_k(
        self,
        r_type: str,
        num_entities: int,
        ambiguity: float,
        bridge_risk: float,
    ) -> int:
        """Query-conditioned initial candidate count k in {1, 2, 3, 4}."""
        if r_type == "comparison":
            return 4
        if r_type == "compositional":
            return 4
        if r_type == "bridge":
            return 4 if ambiguity > 0.5 else 3
        # Direct lookup: k=1 when single crisp entity with low ambiguity and low bridge risk
        if r_type == "direct" and num_entities == 1 and bridge_risk < 0.25 and ambiguity <= 0.65:
            return 1
        if r_type == "direct":
            return 2
        return 3
