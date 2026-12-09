"""Non-invasive runtime instrumentation wrappers around the frozen E-RAG Adaptive engine.

All wrappers delegate directly to the frozen `src/adaptive/*`, `src/epistemic/*`,
`src/retrieval/*`, and `src/llm/*` implementations without altering any algorithms,
thresholds, calculations, or control-flow decisions.
"""

from contextlib import contextmanager
import math
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Set, Tuple

import src.adaptive.engine as engine_module
from src.adaptive.answer import AnswerAbstentionController, AnswerDecision
from src.adaptive.budget import AdaptiveBudgetManager, BudgetTrace, OperatingBudget
from src.adaptive.engine import AdaptiveERAGEngine
from src.adaptive.evidence import EvidenceEvaluator
from src.adaptive.graph import AdaptiveBeliefGraph, EdgeType
from src.adaptive.query_analyzer import QueryAnalyzer, QueryProfile
from src.adaptive.reasoning_controller import (
    AdaptiveExecutionTrace,
    AdaptiveReasoningController,
    EpistemicState,
)
from src.adaptive.retrieval_controller import AdaptiveRetrievalController, RetrievalDecision
from src.eval.metrics import normalize_answer
from src.llm.client import Tracker


EmitFn = Callable[[Dict[str, Any]], None]

STAGE_LABELS: Dict[str, str] = {
    "query_profiling": "Query Profiling",
    "budget_allocation": "Adaptive Budget Allocation",
    "document_retrieval": "Document Retrieval",
    "initial_answer": "Answer Draft Generation",
    "claim_decomposition": "Atomic Claim Decomposition",
    "dag_construction": "Epistemic Dependency DAG",
    "nli_verification": "Dual-Granularity NLI Verification",
    "belief_propagation": "Belief & Confidence Propagation",
    "adaptive_control": "Adaptive Retrieval & Self-Consistency",
    "final_decision": "Final Answer / Abstention Gate",
}


class ExecutionContextState:
    """Mutable per-execution observation state shared across wrappers during one run."""

    def __init__(self, emit: EmitFn, total_corpus_chunks: int, retriever_method: str, model_name: str):
        self.emit = emit
        self.total_corpus_chunks = total_corpus_chunks
        self.retriever_method = retriever_method
        self.model_name = model_name
        self.current_hop = 0
        self.operations_completed = 0
        self.seen_passage_keys: Set[str] = set()
        self.last_retrieval_reason: Optional[Dict[str, Any]] = None
        self.last_nli_windows: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.last_single_sentence_rescue: Dict[str, Dict[str, Any]] = {}
        self.sc_samples_log: List[Dict[str, Any]] = []
        self.prev_epistemic_snapshot: Optional[Dict[str, Any]] = None
        self.budget_mgr_ref: Optional[AdaptiveBudgetManager] = None
        self.profile_ref: Optional[QueryProfile] = None

    def send(
        self,
        stage: str,
        operation: str,
        status: str,
        explanation: str,
        input_data: Optional[Dict[str, Any]] = None,
        output_data: Optional[Dict[str, Any]] = None,
        calculations: Optional[Dict[str, Any]] = None,
        duration_ms: Optional[float] = None,
        hop: Optional[int] = None,
    ) -> None:
        if status in ("completed", "waiting_evidence", "alert"):
            self.operations_completed += 1
        self.emit({
            "stage": stage,
            "stage_label": STAGE_LABELS.get(stage, stage),
            "operation": operation,
            "status": status,
            "hop": self.current_hop if hop is None else hop,
            "duration_ms": round(duration_ms, 2) if duration_ms is not None else None,
            "operations_completed": self.operations_completed,
            "explanation": explanation,
            "input_data": input_data or {},
            "output_data": output_data or {},
            "calculations": calculations,
        })


class ObservedQueryAnalyzer(QueryAnalyzer):
    def __init__(self, ctx: ExecutionContextState):
        super().__init__()
        self._ctx = ctx

    def analyze(self, question: str) -> QueryProfile:
        self._ctx.send(
            stage="query_profiling",
            operation="query_analysis_started",
            status="active",
            explanation=f"Analyzing the structure of your question without any LLM call to detect reasoning type, named entities, and initial retrieval depth.",
            input_data={"question": question},
        )
        t0 = time.perf_counter()
        profile = super().analyze(question)
        dt = (time.perf_counter() - t0) * 1000.0
        self._ctx.profile_ref = profile

        rationale = (
            f"Classified as '{profile.reasoning_type}' "
            f"(estimated {profile.estimated_hops} hop(s), bridge risk {(profile.bridge_risk*100):.0f}%, "
            f"ambiguity {(profile.ambiguity_score*100):.0f}%), selecting initial retrieval depth k0 = {profile.initial_k}."
        )
        self._ctx.send(
            stage="query_profiling",
            operation="query_profiled",
            status="completed",
            duration_ms=dt,
            explanation=rationale,
            input_data={"question": question},
            output_data={
                "reasoning_type": profile.reasoning_type,
                "estimated_hops": profile.estimated_hops,
                "entities": list(profile.entities),
                "bridge_risk": profile.bridge_risk,
                "ambiguity_score": profile.ambiguity_score,
                "initial_k": profile.initial_k,
                "expected_evidence_count": profile.expected_evidence_count,
            },
            calculations={
                "formula": "k0 conditioned on reasoning_type, entity count, ambiguity, and bridge_risk",
                "initial_k": profile.initial_k,
                "bridge_risk": round(profile.bridge_risk, 4),
                "ambiguity_score": round(profile.ambiguity_score, 4),
            },
        )
        return profile


class ObservedRetrievalController(AdaptiveRetrievalController):
    def __init__(self, ctx: ExecutionContextState, **kwargs: Any):
        super().__init__(**kwargs)
        self._ctx = ctx

    def plan_next_retrieval(
        self,
        graph: AdaptiveBeliefGraph,
        profile: QueryProfile,
        current_pool: List[Dict[str, Any]],
        hop: int,
        seen_titles: Set[str],
        remaining_pool_capacity: Optional[int] = None,
    ) -> RetrievalDecision:
        t0 = time.perf_counter()
        decision = super().plan_next_retrieval(
            graph=graph,
            profile=profile,
            current_pool=current_pool,
            hop=hop,
            seen_titles=seen_titles,
            remaining_pool_capacity=remaining_pool_capacity,
        )
        dt = (time.perf_counter() - t0) * 1000.0
        self._ctx.last_retrieval_reason = {
            "source": "retrieval_controller",
            "should_retrieve": decision.should_retrieve,
            "target_claim_id": decision.target_claim.id if decision.target_claim else None,
            "target_claim_text": decision.target_claim.text if decision.target_claim else None,
            "target_claim_eff": decision.target_claim.eff if decision.target_claim else None,
            "queries": list(decision.queries),
            "dynamic_k": decision.dynamic_k,
            "stop_reason": decision.stop_reason,
        }
        if decision.should_retrieve:
            self._ctx.send(
                stage="adaptive_control",
                operation="targeted_retrieval_planned",
                status="waiting_evidence",
                duration_ms=dt,
                explanation=(
                    f"Evidence gap detected on claim '{decision.target_claim.id if decision.target_claim else '?'}'. "
                    f"Planning targeted retrieval with dynamic k = {decision.dynamic_k} using query: \"{decision.queries[0] if decision.queries else ''}\"."
                ),
                input_data={
                    "current_pool_size": len(current_pool),
                    "remaining_pool_capacity": remaining_pool_capacity,
                    "theta_gap": self.theta_gap,
                    "theta_fast": self.theta_fast,
                },
                output_data=dict(self._ctx.last_retrieval_reason),
            )
        else:
            self._ctx.send(
                stage="adaptive_control",
                operation="retrieval_stopped",
                status="completed",
                duration_ms=dt,
                explanation=f"Retrieval controller stopped further hops ({decision.stop_reason}).",
                output_data=dict(self._ctx.last_retrieval_reason),
            )
        return decision


class ObservedEvidenceEvaluator(EvidenceEvaluator):
    def __init__(self, ctx: ExecutionContextState, **kwargs: Any):
        super().__init__(**kwargs)
        self._ctx = ctx

    def apply_verifications(
        self,
        graph: AdaptiveBeliefGraph,
        pairs_with_scores: List[Tuple[Any, Dict[str, Any], float, float]],
    ) -> None:
        before_len = len(self.pair_audit_log)
        super().apply_verifications(graph, pairs_with_scores)
        new_entries = self.pair_audit_log[before_len:]
        claim_text_map = {cid: c.text for cid, c in graph.claims.items()}
        passage_map = {self.passage_key(p): p for _, p, _, _ in pairs_with_scores}

        for entry in new_entries:
            cid = entry.get("claim_id", "")
            pkey = entry.get("passage_key", "")
            p_obj = passage_map.get(pkey, {})
            p_title = p_obj.get("title") or pkey.split("#")[0]
            win_info = self._ctx.last_nli_windows.get((claim_text_map.get(cid, ""), pkey), {})
            rescue_info = self._ctx.last_single_sentence_rescue.get(claim_text_map.get(cid, ""), {})

            eff_ent = float(entry.get("effective_ent", 0.0))
            eff_con = float(entry.get("effective_con", 0.0))
            p_neu = float(entry.get("p_neu", max(0.0, 1.0 - eff_ent - eff_con)))
            filter_note = entry.get("filter_note")

            if eff_con >= self.theta_c and eff_ent < self.theta_s:
                decision_label = "CONTRADICTS"
                status = "alert"
            elif eff_ent >= self.theta_s and eff_con < self.theta_c:
                decision_label = "SUPPORTS"
                status = "completed"
            elif eff_ent >= self.theta_s and eff_con >= self.theta_c:
                decision_label = "AMBIGUOUS"
                status = "waiting_evidence"
            else:
                decision_label = "NEUTRAL / UNRESOLVED"
                status = "completed"

            exp = (
                f"Verified claim {cid.upper()} against '{p_title}': "
                f"Entailment={eff_ent:.2f}, Neutral={p_neu:.2f}, Contradiction={eff_con:.2f} → {decision_label}."
            )
            if filter_note:
                exp += f" Guard applied: {filter_note}."

            self._ctx.send(
                stage="nli_verification",
                operation="nli_pair_verified",
                status=status,
                explanation=exp,
                input_data={
                    "claim_id": cid,
                    "claim_text": claim_text_map.get(cid, ""),
                    "passage_key": pkey,
                    "passage_title": p_title,
                    "evidence_text": p_obj.get("text") or " ".join(p_obj.get("sentences") or []),
                    "windows": win_info.get("windows", []),
                    "single_sentence_rescue": rescue_info if rescue_info.get("passage_key") == pkey else None,
                },
                output_data={
                    "action": entry.get("action"),
                    "raw_ent": entry.get("raw_ent"),
                    "raw_con": entry.get("raw_con"),
                    "effective_ent": eff_ent,
                    "effective_con": eff_con,
                    "p_neu": p_neu,
                    "theta_s": self.theta_s,
                    "theta_c": self.theta_c,
                    "filter_note": filter_note,
                    "decision": decision_label,
                    "memo_hit": win_info.get("memo_hit"),
                },
            )


class ObservedReasoningController(AdaptiveReasoningController):
    def __init__(self, ctx: ExecutionContextState, sc_temperature: float = 0.7, **kwargs: Any):
        super().__init__(**kwargs)
        self._ctx = ctx
        self._sc_temperature = float(sc_temperature)

    def compute_epistemic_state(self, graph: AdaptiveBeliefGraph) -> EpistemicState:
        t0 = time.perf_counter()
        state = super().compute_epistemic_state(graph)
        dt = (time.perf_counter() - t0) * 1000.0

        claim_calcs: List[Dict[str, Any]] = []
        for cid, cl in graph.claims.items():
            sup_edges = [
                {"evidence_id": e.source_id, "title": graph.evidence[e.source_id].title if e.source_id in graph.evidence else e.source_id, "weight": float(e.weight)}
                for e in graph.edges
                if e.target_id == cid and e.edge_type == EdgeType.SUPPORTS
            ]
            con_edges = [
                {"evidence_id": e.source_id, "title": graph.evidence[e.source_id].title if e.source_id in graph.evidence else e.source_id, "weight": float(e.weight)}
                for e in graph.edges
                if e.target_id == cid and e.edge_type == EdgeType.CONTRADICTS
            ]
            parent_ids = [
                e.target_id
                for e in graph.edges
                if e.source_id == cid and e.edge_type == EdgeType.DEPENDS_ON and e.target_id in graph.claims
            ]
            parent_effs = [
                {"parent_id": pid, "parent_eff": float(graph.claims[pid].eff)}
                for pid in parent_ids
            ]

            sum_sup = sum(x["weight"] for x in sup_edges)
            sum_con = sum(x["weight"] for x in con_edges)
            p_clipped = min(max(float(cl.c0), 0.05), 0.95)
            logit_c0 = math.log(p_clipped / (1.0 - p_clipped))
            weighted_sup = graph.w_s * sum_sup
            weighted_con = graph.w_c * sum_con
            unclipped_z = logit_c0 + weighted_sup - weighted_con

            claim_calcs.append({
                "claim_id": cid,
                "text": cl.text,
                "claim_type": cl.claim_type,
                "is_answer_bearing": cl.is_answer_bearing,
                "status": cl.status,
                "c0": float(cl.c0),
                "logit_c0": round(logit_c0, 4),
                "w_s": graph.w_s,
                "w_c": graph.w_c,
                "clip": graph.clip,
                "sum_support": round(sum_sup, 4),
                "sum_contradiction": round(sum_con, 4),
                "weighted_support": round(weighted_sup, 4),
                "weighted_contradiction": round(weighted_con, 4),
                "unclipped_z": round(unclipped_z, 4),
                "updated_logit": round(float(cl.raw_logit), 4),
                "sigmoid_conf": round(float(cl.conf), 4),
                "parent_constraints": parent_effs,
                "effective_conf": round(float(cl.eff), 4),
                "supporting_edges": sup_edges,
                "contradicting_edges": con_edges,
            })

        prev = self._ctx.prev_epistemic_snapshot
        conf_delta = (state.answer_confidence - prev["answer_confidence"]) if prev else None
        self._ctx.prev_epistemic_snapshot = {
            "answer_confidence": state.answer_confidence,
            "evidence_sufficiency": state.evidence_sufficiency,
        }

        status = "alert" if state.contradiction_risk >= self.theta_contradiction else "completed"
        self._ctx.send(
            stage="belief_propagation",
            operation="belief_updated",
            status=status,
            duration_ms=dt,
            explanation=(
                f"Updated logit-sigmoid beliefs across {len(graph.claims)} claim(s) and propagated weakest-link minimums: "
                f"Answer Confidence = {(state.answer_confidence*100):.1f}%, "
                f"Evidence Sufficiency = {(state.evidence_sufficiency*100):.0f}%, "
                f"Contradiction Risk = {(state.contradiction_risk*100):.1f}%."
            ),
            input_data={
                "w_s": graph.w_s,
                "w_c": graph.w_c,
                "clip": graph.clip,
                "propagate": graph.propagate,
                "graph_snapshot": graph.to_json(),
            },
            output_data={
                "answer_confidence": state.answer_confidence,
                "answer_confidence_detail": state.answer_confidence_detail,
                "evidence_sufficiency": state.evidence_sufficiency,
                "evidence_sufficiency_detail": state.evidence_sufficiency_detail,
                "dependency_completeness": state.dependency_completeness,
                "dependency_completeness_detail": state.dependency_completeness_detail,
                "contradiction_risk": state.contradiction_risk,
                "contradiction_risk_detail": state.contradiction_risk_detail,
                "unresolved_requirements": state.unresolved_requirements,
                "confidence_improvement": round(conf_delta, 4) if conf_delta is not None else None,
            },
            calculations={
                "equation": "z_i = clip(logit(c0) + 1.8 * sum(Support) - 2.5 * sum(Contradiction), -6, +6); eff_i = min(sigmoid(z_i), min(parent effs))",
                "claims": claim_calcs,
            },
        )
        return state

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
        effective_temp = self._sc_temperature if self._sc_temperature is not None else temperature
        self._ctx.sc_samples_log = []
        self._ctx.send(
            stage="adaptive_control",
            operation="sc_evaluation_started",
            status="active",
            explanation="Evaluating whether Conditional Self-Consistency sampling is needed given current epistemic confidence and sufficiency.",
            input_data={
                "draft": draft,
                "sc_temperature": effective_temp,
                "answer_confidence": epistemic_state.answer_confidence,
                "evidence_sufficiency": epistemic_state.evidence_sufficiency,
                "dependency_completeness": epistemic_state.dependency_completeness,
                "contradiction_risk": epistemic_state.contradiction_risk,
            },
        )
        t0 = time.perf_counter()
        sc_conf, sc_cnt, sc_reason, sc_best = super().conditional_self_consistency(
            llm=llm,
            question=question,
            pool=pool,
            draft=draft,
            epistemic_state=epistemic_state,
            budget_mgr=budget_mgr,
            temperature=effective_temp,
        )
        dt = (time.perf_counter() - t0) * 1000.0
        consensus_shifted = normalize_answer(sc_best) != normalize_answer(draft)

        exp = (
            f"Self-Consistency skipped ({sc_reason})."
            if sc_cnt == 0
            else f"Self-Consistency drew {sc_cnt} sample(s) (stop: {sc_reason}); consensus answer '{sc_best}' ({(sc_conf*100):.0f}% agreement)"
            + (" shifted the draft answer!" if consensus_shifted else " matched the draft answer.")
        )
        self._ctx.send(
            stage="adaptive_control",
            operation="sc_evaluated",
            status="completed",
            duration_ms=dt,
            explanation=exp,
            output_data={
                "triggered": sc_cnt > 0,
                "samples_allocated": sc_cnt,
                "sc_stop_reason": sc_reason,
                "consensus_confidence": sc_conf,
                "selected_answer": sc_best,
                "consensus_shifted_draft": consensus_shifted,
                "samples": list(self._ctx.sc_samples_log),
            },
        )
        return sc_conf, sc_cnt, sc_reason, sc_best


class ObservedAnswerController(AnswerAbstentionController):
    def __init__(self, ctx: ExecutionContextState, **kwargs: Any):
        super().__init__(**kwargs)
        self._ctx = ctx

    def decide(
        self,
        graph: AdaptiveBeliefGraph,
        draft_answer: str,
        ceiling_breached: bool = False,
        breached_dimension: Optional[str] = None,
    ) -> AnswerDecision:
        t0 = time.perf_counter()
        decision = super().decide(
            graph=graph,
            draft_answer=draft_answer,
            ceiling_breached=ceiling_breached,
            breached_dimension=breached_dimension,
        )
        dt = (time.perf_counter() - t0) * 1000.0

        bm = self._ctx.budget_mgr_ref
        status = "alert" if decision.abstained else "completed"
        if decision.has_contradiction_veto:
            exp = f"Abstained as 'Unknown' because contradiction veto triggered ({decision.output_reason})."
        elif decision.abstained:
            exp = f"Abstained as 'Unknown' ({decision.output_reason}) — heuristic confidence {(decision.answer_confidence*100):.1f}% or unverified critical dependency chain."
        else:
            exp = f"Accepted final answer '{decision.final_answer}' with verified critical chain and heuristic confidence {(decision.answer_confidence*100):.1f}%."

        self._ctx.send(
            stage="final_decision",
            operation="answer_decided",
            status=status,
            duration_ms=dt,
            explanation=exp,
            input_data={
                "draft_answer": draft_answer,
                "theta_abs": self.theta_abs,
                "theta_veto_c": self.theta_veto_c,
                "theta_veto_s": self.theta_veto_s,
                "ceiling_breached": ceiling_breached,
                "breached_dimension": breached_dimension,
            },
            output_data={
                "final_answer": "Unknown" if decision.abstained else decision.final_answer,
                "raw_prediction": decision.final_answer,
                "draft_answer": decision.draft_answer,
                "abstained": decision.abstained,
                "output_reason": decision.output_reason,
                "answer_confidence": decision.answer_confidence,
                "is_calibrated_probability": False,
                "critical_chain_verified": decision.critical_chain_verified,
                "has_contradiction_veto": decision.has_contradiction_veto,
                "completed_by_evidence": decision.completed_by_evidence,
                "budget_snapshot": vars(bm.trace).copy() if bm else {},
            },
        )
        return decision


class ObservedRetriever:
    """Proxy around BM25Retriever / dense FAISS Retriever emitting real retrieval metrics."""

    def __init__(self, wrapped: Any, ctx: ExecutionContextState):
        self._wrapped = wrapped
        self._ctx = ctx

    def search(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        self._ctx.send(
            stage="document_retrieval",
            operation="retrieval_started",
            status="active",
            explanation=f"Searching {self._ctx.total_corpus_chunks} indexed chunk(s) using {self._ctx.retriever_method.upper()} for top-{k} passages (query: \"{query}\").",
            input_data={
                "query": query,
                "k_requested": k,
                "retriever_method": self._ctx.retriever_method,
                "total_chunks": self._ctx.total_corpus_chunks,
                "reason": self._ctx.last_retrieval_reason,
            },
        )
        t0 = time.perf_counter()
        results = self._wrapped.search(query, k=k)
        dt = (time.perf_counter() - t0) * 1000.0

        enriched_results: List[Dict[str, Any]] = []
        novel_count = 0
        for rank, p in enumerate(results, start=1):
            pkey = EvidenceEvaluator.passage_key(p)
            is_novel = pkey not in self._ctx.seen_passage_keys
            if is_novel:
                novel_count += 1
                self._ctx.seen_passage_keys.add(pkey)
            enriched_results.append({
                "rank": rank,
                "passage_id": p.get("passage_id"),
                "passage_key": pkey,
                "title": p.get("title", ""),
                "filename": p.get("filename", p.get("title", "")),
                "page": p.get("page"),
                "score": round(float(p.get("score", 0.0)), 4),
                "is_novel": is_novel,
                "text": p.get("text") or " ".join(p.get("sentences") or []),
            })

        self._ctx.send(
            stage="document_retrieval",
            operation="retrieval_completed",
            status="completed",
            duration_ms=dt,
            explanation=f"Retrieved {len(results)} chunk(s) ({novel_count} new) via {self._ctx.retriever_method.upper()} for Hop {self._ctx.current_hop}.",
            input_data={
                "query": query,
                "k_requested": k,
                "retriever_method": self._ctx.retriever_method,
                "total_chunks": self._ctx.total_corpus_chunks,
                "reason": self._ctx.last_retrieval_reason,
            },
            output_data={
                "retrieved_count": len(results),
                "novel_count": novel_count,
                "passages": enriched_results,
            },
        )
        return results

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


class ObservedNLI:
    """Proxy around DeBERTa-v3 NLI capturing sliding-window scoring and single-sentence rescue."""

    def __init__(self, wrapped: Any, ctx: ExecutionContextState):
        self._wrapped = wrapped
        self._ctx = ctx

    def best(self, claim: str, passage: Dict[str, Any]) -> Tuple[float, float]:
        pkey = EvidenceEvaluator.passage_key(passage)
        wins = self._wrapped._windows(passage)
        import hashlib
        memo_key = hashlib.md5((claim + "||" + "||".join(wins)).encode("utf-8")).hexdigest()
        memo_hit = memo_key in self._wrapped.memo
        p_ent, p_con = self._wrapped.best(claim, passage)
        self._ctx.last_nli_windows[(claim, pkey)] = {
            "windows": wins,
            "raw_ent": float(p_ent),
            "raw_con": float(p_con),
            "memo_hit": memo_hit,
        }
        self._ctx._active_rescue_target = (claim, pkey, float(p_ent))
        return p_ent, p_con

    def _probs(self, premises: List[str], hypothesis: str) -> Any:
        probs = self._wrapped._probs(premises, hypothesis)
        target = getattr(self._ctx, "_active_rescue_target", None)
        if target and target[0] == hypothesis and len(probs) > 0:
            max_ent = float(probs[:, self._wrapped.i_ent].max())
            self._ctx.last_single_sentence_rescue[hypothesis] = {
                "passage_key": target[1],
                "sentences": list(premises),
                "p_ent_window2": target[2],
                "p_ent_single_sentence": max_ent,
                "rescued": max_ent > target[2],
            }
        return probs

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


class ObservedLLM:
    """Proxy around Groq LLM tracking self-consistency samples and token deltas safely."""

    def __init__(self, wrapped: Any, ctx: ExecutionContextState):
        self._wrapped = wrapped
        self._ctx = ctx

    def chat(
        self,
        messages: List[Dict[str, str]],
        tracker: Optional[Tracker],
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
        sample_idx: int = 0,
    ) -> str:
        in_before = getattr(tracker, "in_tokens", 0) if tracker else 0
        out_before = getattr(tracker, "out_tokens", 0) if tracker else 0
        hits_before = getattr(tracker, "cache_hits", 0) if tracker else 0
        resp = self._wrapped.chat(
            messages,
            tracker,
            temperature=temperature,
            max_tokens=max_tokens,
            sample_idx=sample_idx,
        )
        if temperature > 0.0:
            self._ctx.sc_samples_log.append({
                "sample_idx": sample_idx,
                "answer": resp,
                "in_tokens": max(0, (getattr(tracker, "in_tokens", 0) if tracker else 0) - in_before),
                "out_tokens": max(0, (getattr(tracker, "out_tokens", 0) if tracker else 0) - out_before),
                "cache_hit": bool(tracker and tracker.cache_hits > hits_before),
            })
        return resp

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


class _ObservedAdaptiveBudgetManager(AdaptiveBudgetManager):
    """Temporary subclass injected only inside `_observed_budget_context` to stream real budget decisions."""

    _current_ctx: Optional[ExecutionContextState] = None

    def allocate_initial_budget(self, profile: Any) -> OperatingBudget:
        op = super().allocate_initial_budget(profile)
        ctx = self._current_ctx
        if ctx is not None:
            ctx.budget_mgr_ref = self
            ctx.send(
                stage="budget_allocation",
                operation="initial_budget_allocated",
                status="completed",
                explanation=(
                    f"Allocated '{op.complexity_tier}' complexity operating budget: "
                    f"{op.soft_llm_calls} soft LLM calls, {op.soft_retrieval_ops} retrieval ops, "
                    f"{op.soft_sc_samples} SC samples, {op.soft_nli_ops} NLI ops."
                ),
                input_data={
                    "reasoning_type": getattr(profile, "reasoning_type", "direct"),
                    "estimated_hops": getattr(profile, "estimated_hops", 1),
                    "bridge_risk": getattr(profile, "bridge_risk", 0.0),
                    "ambiguity_score": getattr(profile, "ambiguity_score", 0.0),
                },
                output_data={
                    "operating_budget": vars(op).copy(),
                    "emergency_ceilings": vars(self.ceilings).copy(),
                },
                calculations={
                    "formula": "initial_uncertainty = min(1.0, 0.45*bridge_risk + 0.35*ambiguity + 0.20*min(1.0, (est_hops-1)/2))",
                    "initial_uncertainty": round(op.initial_uncertainty, 4),
                },
            )
        return op

    def should_continue_operation(
        self,
        operation_type: str,
        epistemic_state: Any,
        prev_state: Optional[Any] = None,
        made_progress: bool = True,
        answer_disagreement: bool = False,
    ) -> Tuple[bool, str]:
        before_log_len = len(self.trace.reallocation_log)
        authorized, reason = super().should_continue_operation(
            operation_type=operation_type,
            epistemic_state=epistemic_state,
            prev_state=prev_state,
            made_progress=made_progress,
            answer_disagreement=answer_disagreement,
        )
        ctx = self._current_ctx
        if ctx is not None and operation_type == "retrieval_hop":
            latest = self.trace.reallocation_log[-1] if len(self.trace.reallocation_log) > before_log_len else {}
            status = "waiting_evidence" if authorized else ("alert" if "ceiling" in reason else "completed")
            ctx.send(
                stage="adaptive_control",
                operation="budget_hop_gate",
                status=status,
                explanation=(
                    f"Adaptive Budget Manager {'authorized' if authorized else 'stopped'} another retrieval hop ({reason})."
                ),
                input_data={
                    "operation_type": operation_type,
                    "evidence_sufficiency": getattr(epistemic_state, "evidence_sufficiency", 0.0),
                    "answer_confidence": getattr(epistemic_state, "answer_confidence", 0.0),
                    "llm_calls": self.trace.llm_calls,
                    "retrieval_ops": self.trace.retrieval_ops,
                    "nli_ops": self.trace.nli_ops,
                    "total_tokens": self.trace.total_tokens,
                    "api_cost_usd": self.trace.api_cost_usd,
                    "operating_budget": vars(self.operating).copy(),
                    "emergency_ceilings": vars(self.ceilings).copy(),
                },
                output_data={
                    "authorized": authorized,
                    "reason": reason,
                    "reallocation_entry": latest,
                },
                calculations=latest if latest else None,
            )
        return authorized, reason


@contextmanager
def _observed_budget_context(ctx: ExecutionContextState) -> Iterator[None]:
    orig_cls = engine_module.AdaptiveBudgetManager
    _ObservedAdaptiveBudgetManager._current_ctx = ctx
    engine_module.AdaptiveBudgetManager = _ObservedAdaptiveBudgetManager
    try:
        yield
    finally:
        engine_module.AdaptiveBudgetManager = orig_cls
        _ObservedAdaptiveBudgetManager._current_ctx = None


class InstrumentedAdaptiveERAGEngine(AdaptiveERAGEngine):
    """Subclass of AdaptiveERAGEngine adding live SSE instrumentation without changing logic."""

    def __init__(self, ctx: ExecutionContextState, answer_temperature: float = 0.0, sc_temperature: float = 0.7, **kwargs: Any):
        self._ctx = ctx
        self._answer_temperature = float(answer_temperature)
        super().__init__(
            query_analyzer=ObservedQueryAnalyzer(ctx),
            retrieval_controller=ObservedRetrievalController(
                ctx,
                theta_gap=kwargs.get("theta_gap", 0.60),
                theta_fast=kwargs.get("theta_fast", 0.80),
                theta_contradiction=kwargs.get("theta_contradiction", 0.80),
            ),
            evidence_evaluator=ObservedEvidenceEvaluator(
                ctx,
                theta_s=kwargs.get("theta_s", 0.50),
                theta_c=kwargs.get("theta_c", 0.50),
                verification_mode=kwargs.get("verification_mode", "safe"),
            ),
            answer_controller=ObservedAnswerController(
                ctx,
                theta_abs=kwargs.get("theta_abs", 0.40),
                theta_veto_c=kwargs.get("theta_contradiction", 0.80),
            ),
            reasoning_controller=ObservedReasoningController(
                ctx,
                sc_temperature=sc_temperature,
                theta_fast=kwargs.get("theta_fast", 0.80),
                theta_gap=kwargs.get("theta_gap", 0.60),
                theta_abs=kwargs.get("theta_abs", 0.40),
                theta_contradiction=kwargs.get("theta_contradiction", 0.80),
            ),
            ceilings=kwargs.get("ceilings"),
            theta_fast=kwargs.get("theta_fast", 0.80),
            theta_gap=kwargs.get("theta_gap", 0.60),
            theta_abs=kwargs.get("theta_abs", 0.40),
            theta_contradiction=kwargs.get("theta_contradiction", 0.80),
        )
        # Rewire reasoning_controller to share our instrumented sub-components
        self.reasoning_controller.query_analyzer = self.query_analyzer
        self.reasoning_controller.retrieval_controller = self.retrieval_controller
        self.reasoning_controller.evidence_evaluator = self.evidence_evaluator
        self.reasoning_controller.answer_controller = self.answer_controller

    def run(
        self,
        item: Dict[str, Any],
        retriever: Any,
        llm: Any,
        nli: Optional[Any] = None,
        cfg: Optional[Dict[str, Any]] = None,
        tracker: Optional[Tracker] = None,
        retriever_name: str = "dense",
    ) -> AdaptiveExecutionTrace:
        obs_retriever = ObservedRetriever(retriever, self._ctx)
        obs_llm = ObservedLLM(llm, self._ctx)
        obs_nli = ObservedNLI(nli, self._ctx) if nli is not None else None
        with _observed_budget_context(self._ctx):
            return super().run(
                item=item,
                retriever=obs_retriever,
                llm=obs_llm,
                nli=obs_nli,
                cfg=cfg,
                tracker=tracker,
                retriever_name=retriever_name,
            )

    def _call_llm_tracked(
        self,
        llm: Any,
        messages: List[Dict[str, str]],
        tracker: Tracker,
        budget_mgr: AdaptiveBudgetManager,
        role: str,
        temperature: float = 0.0,
    ) -> str:
        if role in ("initial_draft", "hop_draft"):
            effective_temp = self._answer_temperature if temperature == 0.0 else temperature
            user_prompt = next((m["content"] for m in messages if m.get("role") == "user"), "")
            self._ctx.send(
                stage="initial_answer",
                operation=f"{role}_started",
                status="active",
                explanation=f"Generating {'preliminary' if role == 'initial_draft' else 'updated'} answer draft from retrieved context using {self._ctx.model_name} (temperature={effective_temp:.2f}).",
                input_data={
                    "role": role,
                    "model_name": self._ctx.model_name,
                    "temperature": effective_temp,
                    "prompt_preview": user_prompt,
                },
            )
            t0 = time.perf_counter()
            in_before = tracker.in_tokens
            out_before = tracker.out_tokens
            hits_before = tracker.cache_hits
            resp = super()._call_llm_tracked(llm, messages, tracker, budget_mgr, role, temperature=effective_temp)
            dt = (time.perf_counter() - t0) * 1000.0
            in_delta = max(0, tracker.in_tokens - in_before)
            out_delta = max(0, tracker.out_tokens - out_before)
            is_unk = normalize_answer(resp) in ("unknown", "")
            self._ctx.send(
                stage="initial_answer",
                operation=f"{role}_generated",
                status="waiting_evidence" if is_unk else "completed",
                duration_ms=dt,
                explanation=(
                    f"LLM returned 'unknown' (context lacked answer)."
                    if is_unk
                    else f"Generated candidate draft answer: \"{resp}\"."
                ),
                input_data={
                    "role": role,
                    "model_name": self._ctx.model_name,
                    "temperature": effective_temp,
                    "prompt_preview": user_prompt,
                },
                output_data={
                    "draft_answer": resp,
                    "is_unknown": is_unk,
                    "in_tokens": in_delta,
                    "out_tokens": out_delta,
                    "total_tokens": in_delta + out_delta,
                    "cache_hit": tracker.cache_hits > hits_before,
                },
            )
            return resp
        return super()._call_llm_tracked(llm, messages, tracker, budget_mgr, role, temperature=temperature)

    def _decompose_claims(
        self,
        llm: Any,
        question: str,
        draft: str,
        pool: List[Dict[str, Any]],
        profile: QueryProfile,
        tracker: Tracker,
        budget_mgr: AdaptiveBudgetManager,
    ) -> List[Dict[str, Any]]:
        self._ctx.send(
            stage="claim_decomposition",
            operation="decomposition_started",
            status="active",
            explanation=f"Decomposing draft answer \"{draft}\" into verifiable atomic and bridge factual claims.",
            input_data={"question": question, "draft": draft, "reasoning_type": profile.reasoning_type},
        )
        t0 = time.perf_counter()
        calls_before = budget_mgr.trace.decomposition_calls
        in_before = tracker.in_tokens
        out_before = tracker.out_tokens
        claims = super()._decompose_claims(llm, question, draft, pool, profile, tracker, budget_mgr)
        dt = (time.perf_counter() - t0) * 1000.0
        used_llm = (budget_mgr.trace.decomposition_calls > calls_before) and (
            not (profile.reasoning_type == "direct" and profile.bridge_risk < 0.30 and self._question_to_declarative(question, draft)[1])
        )
        skipped_reason = None
        if profile.reasoning_type == "direct" and profile.bridge_risk < 0.30 and self._question_to_declarative(question, draft)[1]:
            skipped_reason = "direct_declarative_template_fast_path"
        elif any(c.get("fallback") for c in claims):
            skipped_reason = "fallback_or_budget_ceiling"

        self._ctx.send(
            stage="claim_decomposition",
            operation="claims_decomposed",
            status="completed",
            duration_ms=dt,
            explanation=(
                f"Used deterministic declarative template ({skipped_reason}), producing {len(claims)} claim(s)."
                if skipped_reason
                else f"Decomposed draft into {len(claims)} atomic/bridge claim(s) via {self._ctx.model_name}."
            ),
            input_data={"question": question, "draft": draft},
            output_data={
                "claims": claims,
                "used_llm": used_llm,
                "skipped_reason": skipped_reason,
                "in_tokens": max(0, tracker.in_tokens - in_before),
                "out_tokens": max(0, tracker.out_tokens - out_before),
            },
        )
        return claims

    def _populate_graph(
        self,
        graph: AdaptiveBeliefGraph,
        claims_data: List[Dict[str, Any]],
        prior_c0: float,
        profile: Optional[QueryProfile] = None,
    ) -> None:
        t0 = time.perf_counter()
        super()._populate_graph(graph, claims_data, prior_c0, profile=profile)
        dt = (time.perf_counter() - t0) * 1000.0
        snap = graph.to_json()
        dep_edges = [e for e in snap["edges"] if e["type"] == "DEPENDS_ON"]
        self._ctx.send(
            stage="dag_construction",
            operation="dag_built",
            status="completed",
            duration_ms=dt,
            explanation=f"Built Epistemic Dependency DAG with {len(snap['claims'])} claim node(s) and {len(dep_edges)} dependency edge(s) (prior c0={prior_c0:.2f}).",
            input_data={"prior_c0": prior_c0, "claims_count": len(claims_data)},
            output_data={"graph_snapshot": snap},
        )

    def _verify_evidence_selectively(
        self,
        graph: AdaptiveBeliefGraph,
        passages: List[Dict[str, Any]],
        nli: Optional[Any],
        budget_mgr: AdaptiveBudgetManager,
    ) -> Tuple[int, int]:
        self._ctx.send(
            stage="nli_verification",
            operation="nli_batch_started",
            status="active",
            explanation=f"Running DeBERTa-v3 NLI cross-encoder verification across {len(graph.claims)} claim(s) and {len(passages)} passage(s).",
            input_data={
                "claims": [{"id": cid, "text": c.text} for cid, c in graph.claims.items()],
                "passage_titles": [p.get("title", "") for p in passages],
                "remaining_nli_budget": budget_mgr.remaining_nli_budget(),
            },
        )
        t0 = time.perf_counter()
        ver_cnt, skip_cnt = super()._verify_evidence_selectively(graph, passages, nli, budget_mgr)
        dt = (time.perf_counter() - t0) * 1000.0
        self._ctx.send(
            stage="nli_verification",
            operation="nli_batch_completed",
            status="completed",
            duration_ms=dt,
            explanation=f"Completed NLI verification batch: {ver_cnt} pair(s) evaluated, {skip_cnt} skipped (deduplicated/deferred).",
            output_data={"pairs_verified": ver_cnt, "pairs_skipped": skip_cnt},
        )
        return ver_cnt, skip_cnt

    def _verify_compositional_claims(
        self,
        graph: AdaptiveBeliefGraph,
        nli: Optional[Any],
        budget_mgr: AdaptiveBudgetManager,
    ) -> int:
        before_ev = set(graph.evidence.keys())
        t0 = time.perf_counter()
        comp_cnt = super()._verify_compositional_claims(graph, nli, budget_mgr)
        dt = (time.perf_counter() - t0) * 1000.0
        if comp_cnt > 0:
            new_joint = [
                vars(graph.evidence[eid]).copy()
                for eid in graph.evidence
                if eid not in before_ev
            ]
            self._ctx.send(
                stage="nli_verification",
                operation="nli_compositional_joint",
                status="completed",
                duration_ms=dt,
                explanation=f"Performed {comp_cnt} cross-passage compositional joint NLI check(s) over concatenated parent evidence.",
                output_data={"compositional_checks": comp_cnt, "joint_evidence": new_joint},
            )
        return comp_cnt

    def _evaluate_hop0_stop_reason(
        self,
        state: EpistemicState,
        draft: str,
        budget_mgr: AdaptiveBudgetManager,
        hop: int = 0,
    ) -> Optional[str]:
        reason = super()._evaluate_hop0_stop_reason(state, draft, budget_mgr, hop=hop)
        if reason is not None:
            self._ctx.send(
                stage="adaptive_control",
                operation="hop_stop_evaluated",
                status="alert" if reason == "contradiction_detected" or "ceiling" in reason else "completed",
                explanation=f"Adaptive controller stopped at Hop {hop}: {reason}.",
                output_data={
                    "hop": hop,
                    "stop_reason": reason,
                    "answer_confidence": state.answer_confidence,
                    "evidence_sufficiency": state.evidence_sufficiency,
                    "dependency_completeness": state.dependency_completeness,
                    "contradiction_risk": state.contradiction_risk,
                },
            )
        else:
            self._ctx.current_hop = hop + 1
            self._ctx.send(
                stage="adaptive_control",
                operation="hop_continue_required",
                status="waiting_evidence",
                hop=hop,
                explanation=f"Hop {hop} evidence is insufficient (confidence {(state.answer_confidence*100):.1f}%, sufficiency {(state.evidence_sufficiency*100):.0f}%) — requesting Hop {hop + 1} retrieval.",
                output_data={
                    "hop": hop,
                    "next_hop": hop + 1,
                    "answer_confidence": state.answer_confidence,
                    "evidence_sufficiency": state.evidence_sufficiency,
                    "dependency_completeness": state.dependency_completeness,
                },
            )
        return reason

    def _formulate_bridge_fallback_query(
        self,
        question: str,
        pool: List[Dict[str, Any]],
        seen_titles: Set[str],
        profile: QueryProfile,
        llm: Any,
        tracker: Tracker,
        budget_mgr: AdaptiveBudgetManager,
    ) -> str:
        t0 = time.perf_counter()
        query = super()._formulate_bridge_fallback_query(
            question, pool, seen_titles, profile, llm, tracker, budget_mgr
        )
        dt = (time.perf_counter() - t0) * 1000.0
        self._ctx.last_retrieval_reason = {
            "source": "bridge_fallback_query",
            "target_claim_text": "unresolved_initial_answer",
            "queries": [query],
            "seen_titles": sorted(seen_titles),
        }
        self._ctx.send(
            stage="adaptive_control",
            operation="bridge_query_formulated",
            status="waiting_evidence",
            duration_ms=dt,
            explanation=f"Draft was unknown; extracted bridge entities / reformulated search query for next hop: \"{query}\".",
            output_data=dict(self._ctx.last_retrieval_reason),
        )
        return query
