"""Adaptive E-RAG package: Query-conditioned reasoning, dynamic budgeting, and epistemic verification."""

from src.adaptive.query_analyzer import QueryAnalyzer, QueryProfile
from src.adaptive.graph import AdaptiveBeliefGraph, ClaimNode, EvidenceNode, EdgeType
from src.adaptive.budget import AdaptiveBudgetManager, BudgetTrace, EmergencyCeilings
from src.adaptive.retrieval_controller import AdaptiveRetrievalController, RetrievalDecision
from src.adaptive.evidence import EvidenceEvaluator
from src.adaptive.answer import AnswerAbstentionController, AnswerDecision
from src.adaptive.reasoning_controller import (
    AdaptiveReasoningController,
    EpistemicState,
    AdaptiveExecutionTrace,
)
from src.adaptive.engine import AdaptiveERAGEngine
from src.adaptive.ircot_controlled import IRCoTControlledRunner, IRCoTExecutionTrace

__all__ = [
    "QueryAnalyzer",
    "QueryProfile",
    "AdaptiveBeliefGraph",
    "ClaimNode",
    "EvidenceNode",
    "EdgeType",
    "AdaptiveBudgetManager",
    "BudgetTrace",
    "EmergencyCeilings",
    "AdaptiveRetrievalController",
    "RetrievalDecision",
    "EvidenceEvaluator",
    "AnswerAbstentionController",
    "AnswerDecision",
    "AdaptiveReasoningController",
    "EpistemicState",
    "AdaptiveExecutionTrace",
    "AdaptiveERAGEngine",
    "IRCoTControlledRunner",
    "IRCoTExecutionTrace",
]
