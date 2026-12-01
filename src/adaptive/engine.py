"""Adaptive E-RAG Engine.

Executes query-conditioned adaptive epistemic reasoning with:
- Evidence-first Hop 0 stopping (1 completion when evidence suffices, 0 mandatory SC calls)
- Conditional self-consistency (incremental 1-at-a-time sampling up to centralized ceiling)
- Dynamic top-k per retrieval operation decoupled from hop depth
- False-negative-safe selective NLI verification with full skip-reason logging
- Centralized emergency safety ceilings in AdaptiveBudgetManager
"""

from typing import Any, Dict, List, Optional, Set, Tuple
from src.adaptive.answer import AnswerAbstentionController
from src.adaptive.budget import AdaptiveBudgetManager, EmergencyCeilings
from src.adaptive.evidence import EvidenceEvaluator
from src.adaptive.graph import AdaptiveBeliefGraph, EdgeType
from src.adaptive.query_analyzer import QueryAnalyzer, QueryProfile
from src.adaptive.reasoning_controller import (
    AdaptiveExecutionTrace,
    AdaptiveReasoningController,
    EpistemicState,
)
from src.adaptive.retrieval_controller import AdaptiveRetrievalController
from src.epistemic.claims import _detect_relational_bridge, _parse
from src.eval.metrics import normalize_answer
from src.llm.client import Tracker
from src.llm.prompts import answer_messages, context_block

ADAPTIVE_CLAIM_SYSTEM = (
    "You list the 1 to 3 core factual claims that must be true for the Candidate Answer to be correct. "
    "Do NOT invent extra dates, biographical trivia, or unasked details. Each claim MUST be a complete, "
    "affirmative declarative sentence naming its entities as written in the context (no pronouns). "
    "Verify the provided Candidate Answer verbatim: NEVER substitute a different entity from context, "
    "NEVER write negated claims (e.g., 'X is not...') for a non-negative answer, and NEVER write bare noun phrases "
    "or 'Answer: X'. Mark exactly one final claim that states the Candidate Answer with \"answer\": true. "
    '"depends_on" lists the 0-based indexes of EARLIER premise claims it relies on. '
    'Return only JSON: {{"claims": [{{"text": "...", "answer": false, "depends_on": []}}]}}'
)


class AdaptiveERAGEngine:
    """Production runner executing Adaptive Epistemic RAG for a single question."""

    def __init__(
        self,
        query_analyzer: Optional[QueryAnalyzer] = None,
        retrieval_controller: Optional[AdaptiveRetrievalController] = None,
        evidence_evaluator: Optional[EvidenceEvaluator] = None,
        answer_controller: Optional[AnswerAbstentionController] = None,
        reasoning_controller: Optional[AdaptiveReasoningController] = None,
        ceilings: Optional[EmergencyCeilings] = None,
        theta_fast: float = 0.80,
        theta_gap: float = 0.60,
        theta_abs: float = 0.40,
        theta_contradiction: float = 0.80,
    ):
        self.ceilings = ceilings or EmergencyCeilings()
        self.theta_fast = theta_fast
        self.theta_gap = theta_gap
        self.theta_abs = theta_abs
        self.theta_contradiction = theta_contradiction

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
        self.reasoning_controller = reasoning_controller or AdaptiveReasoningController(
            query_analyzer=self.query_analyzer,
            retrieval_controller=self.retrieval_controller,
            evidence_evaluator=self.evidence_evaluator,
            answer_controller=self.answer_controller,
            theta_fast=theta_fast,
            theta_gap=theta_gap,
            theta_abs=theta_abs,
            theta_contradiction=theta_contradiction,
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
        """Invoke LLM with accurate per-call token delta accounting."""
        in_before = tracker.in_tokens
        out_before = tracker.out_tokens
        resp = llm.chat(messages, tracker, temperature=temperature)
        in_delta = max(0, tracker.in_tokens - in_before)
        out_delta = max(0, tracker.out_tokens - out_before)
        budget_mgr.record_llm_call(in_tokens=in_delta, out_tokens=out_delta, role=role)
        return resp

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
        """Execute end-to-end adaptive reasoning cycle on one question."""
        q = item.get("question", "")
        q_id = item.get("_id", item.get("id", item.get("question_id", "unknown_id")))
        dataset_name = item.get("dataset", "hotpotqa")
        gold_answer = item.get("answer", "")

        # 1. Initialize centralized Budget Manager and reset NLI session tracker
        if cfg is not None:
            budget_mgr = AdaptiveBudgetManager.from_config(cfg)
            if self.ceilings is not None and "adaptive_budget" not in cfg:
                budget_mgr.ceilings = self.ceilings
        else:
            budget_mgr = AdaptiveBudgetManager(ceilings=self.ceilings)
        t_tracker = tracker or Tracker()
        setattr(budget_mgr, "legacy_tracker", t_tracker)
        self.evidence_evaluator.reset_session()

        # 2. Query Profiling (zero LLM calls) & Dynamic Initial Operating Budget Allocation
        profile = self.query_analyzer.analyze(q)
        budget_mgr.allocate_initial_budget(profile)

        # 3. Adaptive Initial Retrieval (top_k conditioned on profile, bounded by max_pool_size)
        init_k = min(profile.initial_k, budget_mgr.remaining_pool_capacity())
        pool: List[Dict[str, Any]] = retriever.search(q, k=max(1, init_k)) if init_k > 0 else []
        seen_titles: Set[str] = {p.get("title", "") for p in pool if p.get("title")}
        seen_passage_keys: Set[str] = {EvidenceEvaluator.passage_key(p) for p in pool}
        budget_mgr.record_retrieval(candidates_count=len(pool), new_pool_size=len(pool))

        adaptive_decisions: Dict[str, Any] = {
            "initial_k": init_k,
            "dynamic_k_per_retrieval": [init_k],
            "sc_samples_allocated": 0,
            "sc_stop_reason": "not_evaluated",
            "nli_pairs_verified": 0,
            "nli_pairs_skipped": 0,
            "nli_audit_log": [],
            "hop_decisions": [],
        }

        # 4. Generate 1 Preliminary Candidate Answer (greedy T=0.0, NOT double-counted as SC)
        draft = "unknown"
        if budget_mgr.can_afford_llm(estimated_calls=1, estimated_tokens=200):
            draft = self._call_llm_tracked(
                llm, answer_messages(q, pool), t_tracker, budget_mgr, role="initial_draft", temperature=0.0
            )

        # 5. Build initial graph and verify evidence (Hop 0)
        graph = AdaptiveBeliefGraph(w_s=1.8, w_c=2.5, propagate=True)
        claims_data: List[Dict[str, Any]] = []
        prev_draft_norm = normalize_answer(draft)

        if prev_draft_norm not in ("unknown", "") and not budget_mgr.trace.ceiling_breached:
            claims_data = self._decompose_claims(llm, q, draft, pool, profile, t_tracker, budget_mgr)
            self._populate_graph(graph, claims_data, prior_c0=0.50, profile=profile)
            ver_cnt, skip_cnt = self._verify_evidence_selectively(graph, pool, nli, budget_mgr)
            adaptive_decisions["nli_pairs_verified"] += ver_cnt
            adaptive_decisions["nli_pairs_skipped"] += skip_cnt
            graph.update()
            comp_cnt = self._verify_compositional_claims(graph, nli, budget_mgr)
            if comp_cnt > 0:
                adaptive_decisions["nli_pairs_verified"] += comp_cnt
                graph.update()

        epistemic_state = self.reasoning_controller.compute_epistemic_state(graph)

        # 6. Multi-Hop Adaptive Reasoning Loop (executes ONLY if Hop 0 evidence is insufficient)
        hop = 0
        prev_epistemic_state: Optional[EpistemicState] = None
        made_progress = True
        stop_reason = self._evaluate_hop0_stop_reason(epistemic_state, draft, budget_mgr, hop=hop)

        while stop_reason is None:
            authorized, op_reason = budget_mgr.should_continue_operation(
                "retrieval_hop",
                epistemic_state,
                prev_state=prev_epistemic_state,
                made_progress=made_progress,
            )
            if not authorized:
                stop_reason = op_reason
                break
            prev_epistemic_state = epistemic_state

            # Determine next query & dynamic k
            if normalize_answer(draft) in ("unknown", "") or not graph.claims:
                # Draft was unknown: extract unvisited bridge entity from pool or reformulate
                query_to_run = self._formulate_bridge_fallback_query(
                    q, pool, seen_titles, profile, llm, t_tracker, budget_mgr
                )
                dynamic_k = min(3, max(1, budget_mgr.remaining_pool_capacity()))
                target_claim_text = "unresolved_initial_answer"
            else:
                decision = self.retrieval_controller.plan_next_retrieval(
                    graph=graph,
                    profile=profile,
                    current_pool=pool,
                    hop=hop,
                    seen_titles=seen_titles,
                    remaining_pool_capacity=budget_mgr.remaining_pool_capacity(),
                )
                if not decision.should_retrieve:
                    stop_reason = decision.stop_reason or "epistemic_convergence"
                    break
                query_to_run = decision.queries[0] if decision.queries else q
                dynamic_k = decision.dynamic_k
                target_claim_text = decision.target_claim.text if decision.target_claim else None

            if dynamic_k <= 0 or budget_mgr.remaining_pool_capacity() <= 0:
                budget_mgr.can_afford_hop()  # Trigger pool ceiling cleanly
                stop_reason = f"emergency_ceiling:{budget_mgr.trace.breached_dimension or 'max_pool_size'}"
                break

            adaptive_decisions["dynamic_k_per_retrieval"].append(dynamic_k)
            new_candidates = retriever.search(query_to_run, k=dynamic_k)
            novel_passages = [
                p for p in new_candidates
                if EvidenceEvaluator.passage_key(p) not in seen_passage_keys
            ]
            # If top-dynamic_k results were all previously retrieved, probe deeper for unseen passages
            if not novel_passages and len(pool) < budget_mgr.ceilings.max_pool_size:
                deeper_k = len(seen_passage_keys) + dynamic_k
                deeper_candidates = retriever.search(query_to_run, k=deeper_k)
                novel_passages = [
                    p for p in deeper_candidates
                    if EvidenceEvaluator.passage_key(p) not in seen_passage_keys
                ][:dynamic_k]
                if novel_passages:
                    new_candidates = deeper_candidates
            new_pool_size = min(budget_mgr.ceilings.max_pool_size, len(pool) + len(novel_passages))
            budget_mgr.record_retrieval(
                candidates_count=len(novel_passages) if novel_passages else len(new_candidates),
                new_pool_size=new_pool_size,
            )

            if budget_mgr.trace.ceiling_breached:
                stop_reason = f"emergency_ceiling:{budget_mgr.trace.breached_dimension}"
                break

            if not novel_passages:
                stop_reason = "no_novel_evidence"
                break

            if self.retrieval_controller.check_evidence_redundancy(new_candidates, seen_titles):
                # Still absorb any novel passages found, then stop if no substantive gain
                pass

            for p in novel_passages:
                seen_passage_keys.add(EvidenceEvaluator.passage_key(p))
                if p.get("title"):
                    seen_titles.add(p["title"])
            pool = (pool + novel_passages)[: budget_mgr.ceilings.max_pool_size]

            hop += 1
            budget_mgr.record_reasoning_hop()
            adaptive_decisions["hop_decisions"].append({
                "hop": hop,
                "target_claim": target_claim_text,
                "query": query_to_run,
                "dynamic_k": dynamic_k,
                "novel_passages": [p.get("title") for p in novel_passages],
            })

            if budget_mgr.trace.ceiling_breached:
                stop_reason = f"emergency_ceiling:{budget_mgr.trace.breached_dimension}"
                break

            # Regenerate draft answer on expanded pool if affordable
            if budget_mgr.can_afford_llm(estimated_calls=1, estimated_tokens=200):
                new_draft = self._call_llm_tracked(
                    llm, answer_messages(q, pool), t_tracker, budget_mgr, role="hop_draft", temperature=0.0
                )
            else:
                stop_reason = f"emergency_ceiling:{budget_mgr.trace.breached_dimension}"
                break

            new_draft_norm = normalize_answer(new_draft)
            draft_changed = (new_draft_norm != prev_draft_norm)
            draft = new_draft
            prev_draft_norm = new_draft_norm

            if new_draft_norm in ("unknown", ""):
                # Still cannot answer; check if more hops are warranted
                epistemic_state = self.reasoning_controller.compute_epistemic_state(graph)
                continue

            if draft_changed or not graph.claims:
                # Re-decompose and rebuild graph for the new candidate answer
                self.evidence_evaluator.reset_session()
                graph = AdaptiveBeliefGraph(w_s=1.8, w_c=2.5, propagate=True)
                claims_data = self._decompose_claims(llm, q, draft, pool, profile, t_tracker, budget_mgr)
                self._populate_graph(graph, claims_data, prior_c0=0.50, profile=profile)
                ver_cnt, skip_cnt = self._verify_evidence_selectively(graph, pool, nli, budget_mgr)
            else:
                # Same answer: selectively verify only against the newly added passages
                ver_cnt, skip_cnt = self._verify_evidence_selectively(graph, novel_passages, nli, budget_mgr)

            adaptive_decisions["nli_pairs_verified"] += ver_cnt
            adaptive_decisions["nli_pairs_skipped"] += skip_cnt
            graph.update()
            comp_cnt = self._verify_compositional_claims(graph, nli, budget_mgr)
            if comp_cnt > 0:
                adaptive_decisions["nli_pairs_verified"] += comp_cnt
                graph.update()
            epistemic_state = self.reasoning_controller.compute_epistemic_state(graph)

            stop_reason = self._evaluate_hop0_stop_reason(epistemic_state, draft, budget_mgr, hop=hop)

        # 7. Conditional Self-Consistency (skip when already contradiction-vetoed or zero support exists)
        skip_sc = (
            epistemic_state.contradiction_risk >= self.theta_contradiction
            or epistemic_state.evidence_sufficiency == 0.0
        )
        if (
            not budget_mgr.trace.ceiling_breached
            and not skip_sc
            and normalize_answer(draft) not in ("unknown", "")
        ):
            sc_conf, sc_cnt, sc_reason, sc_best = self.reasoning_controller.conditional_self_consistency(
                llm=llm,
                question=q,
                pool=pool,
                draft=draft,
                epistemic_state=epistemic_state,
                budget_mgr=budget_mgr,
            )
            adaptive_decisions["sc_samples_allocated"] = sc_cnt
            adaptive_decisions["sc_stop_reason"] = sc_reason

            if sc_cnt > 0 and normalize_answer(sc_best) != normalize_answer(draft):
                # Consensus shifted the candidate answer; re-verify if budget permits
                draft = sc_best
                if not budget_mgr.trace.ceiling_breached:
                    self.evidence_evaluator.reset_session()
                    graph = AdaptiveBeliefGraph(w_s=1.8, w_c=2.5, propagate=True)
                    claims_data = self._decompose_claims(llm, q, draft, pool, profile, t_tracker, budget_mgr)
                    self._populate_graph(graph, claims_data, prior_c0=sc_conf, profile=profile)
                    ver_cnt, skip_cnt = self._verify_evidence_selectively(graph, pool, nli, budget_mgr)
                    adaptive_decisions["nli_pairs_verified"] += ver_cnt
                    adaptive_decisions["nli_pairs_skipped"] += skip_cnt
                    graph.update()
                    comp_cnt = self._verify_compositional_claims(graph, nli, budget_mgr)
                    if comp_cnt > 0:
                        adaptive_decisions["nli_pairs_verified"] += comp_cnt
                        graph.update()
                    epistemic_state = self.reasoning_controller.compute_epistemic_state(graph)

        # 8. Final Ceiling & Answer Decision Gate
        adaptive_decisions["nli_audit_log"] = list(self.evidence_evaluator.pair_audit_log)
        budget_mgr.attach_unresolved_requirements(epistemic_state.unresolved_requirements)

        if budget_mgr.trace.ceiling_breached:
            stop_reason = f"emergency_ceiling:{budget_mgr.trace.breached_dimension}"

        answer_decision = self.answer_controller.decide(
            graph,
            draft_answer=draft,
            ceiling_breached=budget_mgr.trace.ceiling_breached,
            breached_dimension=budget_mgr.trace.breached_dimension,
        )
        budget_mgr.record_final_outcome(
            abstained=answer_decision.abstained,
            output_reason=answer_decision.output_reason,
            completed_by_evidence=answer_decision.completed_by_evidence,
        )
        final_budget = budget_mgr.finalize()

        return AdaptiveExecutionTrace(
            question_id=q_id,
            dataset=dataset_name,
            system="erag_adaptive",
            retriever=retriever_name,
            question=q,
            gold_answer=gold_answer,
            prediction=answer_decision.final_answer,
            draft_answer=draft,
            abstained=answer_decision.abstained,
            completed_by_evidence=answer_decision.completed_by_evidence,
            output_reason=answer_decision.output_reason,
            stop_reason=stop_reason or "completed",
            total_hops=hop,
            query_profile={
                "reasoning_type": profile.reasoning_type,
                "estimated_hops": profile.estimated_hops,
                "entities": profile.entities,
                "bridge_risk": profile.bridge_risk,
                "ambiguity_score": profile.ambiguity_score,
                "initial_k": profile.initial_k,
            },
            epistemic_state={
                "answer_confidence": epistemic_state.answer_confidence,
                "answer_confidence_detail": epistemic_state.answer_confidence_detail,
                "evidence_sufficiency": epistemic_state.evidence_sufficiency,
                "evidence_sufficiency_detail": epistemic_state.evidence_sufficiency_detail,
                "dependency_completeness": epistemic_state.dependency_completeness,
                "dependency_completeness_detail": epistemic_state.dependency_completeness_detail,
                "contradiction_risk": epistemic_state.contradiction_risk,
                "contradiction_risk_detail": epistemic_state.contradiction_risk_detail,
                "unresolved_requirements": epistemic_state.unresolved_requirements,
                "claim_confidences": epistemic_state.claim_confidences,
                "claim_confidence_details": epistemic_state.claim_confidence_details,
            },
            adaptive_decisions=adaptive_decisions,
            budget_trace={
                "llm_calls": final_budget.llm_calls,
                "initial_draft_calls": final_budget.initial_draft_calls,
                "decomposition_calls": final_budget.decomposition_calls,
                "sc_samples": final_budget.sc_samples,
                "query_reformulation_calls": final_budget.query_reformulation_calls,
                "in_tokens": final_budget.in_tokens,
                "out_tokens": final_budget.out_tokens,
                "total_tokens": final_budget.total_tokens,
                "api_cost_usd": final_budget.api_cost_usd,
                "retrieval_ops": final_budget.retrieval_ops,
                "retrieval_candidates": final_budget.retrieval_candidates,
                "pool_size": final_budget.pool_size,
                "nli_ops": final_budget.nli_ops,
                "reasoning_hops": final_budget.reasoning_hops,
                "wall_clock_ms": final_budget.wall_clock_ms,
                "operating_budget": final_budget.operating_budget,
                "allocation_history": final_budget.allocation_history,
                "reallocation_log": final_budget.reallocation_log,
                "ceiling_breached": final_budget.ceiling_breached,
                "breached_dimension": final_budget.breached_dimension,
                "ceiling_state_snapshot": final_budget.ceiling_state_snapshot,
                "unresolved_at_termination": final_budget.unresolved_at_termination,
                "final_outcome": final_budget.final_outcome,
            },
            pool_titles=[p.get("title", "") for p in pool if p.get("title")],
            pool_passages=[
                {
                    "passage_id": p.get("passage_id"),
                    "paragraph_idx": p.get("paragraph_idx"),
                    "title": p.get("title", ""),
                }
                for p in pool
            ],
            graph_snapshot=graph.to_json(),
        )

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
        """Extract unvisited bridge entity candidates from current pool or reformulate query."""
        import re
        known_lower = {e.lower() for e in profile.entities} | {t.lower() for t in seen_titles}
        candidates: List[str] = []
        ignore = {"The", "A", "An", "In", "On", "At", "It", "He", "She", "They", "This", "That"}

        for p in pool:
            sents = p.get("sentences")
            text = " ".join(sents) if isinstance(sents, list) else str(p.get("text", ""))
            # Extract multi-word capitalized entities (likely bridge people/works/places)
            for m in re.findall(r'\b([A-Z][a-zA-Z0-9\'-]+(?:\s+[A-Z][a-zA-Z0-9\'-]+)+)\b', text):
                cleaned = m.strip()
                if cleaned not in ignore and cleaned.lower() not in known_lower and cleaned not in candidates:
                    candidates.append(cleaned)

        if candidates:
            return f"{question} {' '.join(candidates[:3])}".strip()

        if budget_mgr.can_afford_llm(estimated_calls=1, estimated_tokens=150):
            msgs = [
                {
                    "role": "system",
                    "content": "Write one short search query to find missing bridge facts for the question. Reply with only the query.",
                },
                {"role": "user", "content": f"Question: {question}\nKnown titles: {', '.join(seen_titles)}"},
            ]
            reformulated = self._call_llm_tracked(
                llm, msgs, tracker, budget_mgr, role="query_reformulation", temperature=0.0
            ).strip()
            if reformulated:
                return reformulated

        return f"{question} {' '.join(profile.entities)}".strip()

    def _evaluate_hop0_stop_reason(
        self,
        state: EpistemicState,
        draft: str,
        budget_mgr: AdaptiveBudgetManager,
        hop: int = 0,
    ) -> Optional[str]:
        """Return stop reason if evidence suffices or safety ceiling hit; else None to continue."""
        if budget_mgr.trace.ceiling_breached:
            return f"emergency_ceiling:{budget_mgr.trace.breached_dimension}"

        if normalize_answer(draft) in ("unknown", ""):
            return None

        # Only halt immediately for contradiction if we already ran retrieval or have full support to weigh against
        if state.contradiction_risk >= self.theta_contradiction and (hop >= 1 or state.evidence_sufficiency == 1.0):
            return "contradiction_detected"

        if (
            state.evidence_sufficiency == 1.0
            and state.dependency_completeness
            and state.contradiction_risk < self.theta_contradiction
            and state.answer_confidence >= self.theta_fast
        ):
            return "sufficient_evidence_verified"

        return None

    def _populate_graph(
        self,
        graph: AdaptiveBeliefGraph,
        claims_data: List[Dict[str, Any]],
        prior_c0: float,
        profile: Optional[QueryProfile] = None,
    ) -> None:
        """Populate AdaptiveBeliefGraph nodes and dependency edges from claim specs."""
        # Ensure multi-hop/comparison answer claims link to earlier premise claims instead of orphaning c0
        if len(claims_data) >= 2:
            ans_idx = next((idx for idx, cd in enumerate(claims_data) if cd.get("answer_bearing")), None)
            if ans_idx is not None and ans_idx >= 1 and not claims_data[ans_idx].get("depends_on"):
                claims_data[ans_idx]["depends_on"] = list(range(ans_idx))

        for i, cd in enumerate(claims_data):
            cid = f"c{i}"
            cd["id"] = cid
            parent_ids = [f"c{d}" for d in cd.get("depends_on", []) if f"c{d}" != cid]
            graph.add_claim(
                claim_id=cid,
                text=cd["text"],
                claim_type="bridge" if cd.get("is_bridge") else ("final_answer" if cd.get("answer_bearing") else "atomic"),
                is_answer_bearing=bool(cd.get("answer_bearing")),
                c0=prior_c0,
                depends_on=parent_ids,
            )

    @staticmethod
    def _question_to_declarative(question: str, answer: str) -> Tuple[str, bool]:
        """Convert simple Wh-questions into clean declarative sentences; returns (text, matched)."""
        import re
        q = question.strip().rstrip("?")
        ans = answer.strip().rstrip(".")
        m = re.match(r'^Where\s+(was|were|is)\s+(.+?)\s+born$', q, re.IGNORECASE)
        if m:
            return f"{m.group(2)} {m.group(1).lower()} born in {ans}.", True
        m = re.match(r'^When\s+(was|were)\s+(.+?)\s+born$', q, re.IGNORECASE)
        if m:
            return f"{m.group(2)} {m.group(1).lower()} born in {ans}.", True
        m = re.match(r'^When\s+did\s+(.+?)\s+([a-zA-Z]+)$', q, re.IGNORECASE)
        if m:
            return f"{m.group(1)} did {m.group(2)} in {ans}.", True
        m = re.match(r'^Who\s+(directed|wrote|created|founded|invented|composed|produced)\s+(.+)$', q, re.IGNORECASE)
        if m:
            return f"{ans} {m.group(1).lower()} {m.group(2)}.", True
        return f'The answer to "{question}" is {answer}.', False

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
        """Extract subclaims when justified; skip LLM call only when crisp declarative template matches."""
        decl_text, decl_matched = self._question_to_declarative(question, draft)
        if profile.reasoning_type == "direct" and profile.bridge_risk < 0.30 and decl_matched:
            return [{
                "text": decl_text,
                "answer_bearing": True,
                "depends_on": [],
                "is_bridge": False,
                "fallback": False,
            }]

        if not budget_mgr.can_afford_llm(estimated_calls=1, estimated_tokens=250):
            return [{
                "text": decl_text,
                "answer_bearing": True,
                "depends_on": [],
                "is_bridge": False,
                "fallback": True,
            }]

        in_before = tracker.in_tokens
        out_before = tracker.out_tokens
        max_claims = budget_mgr.ceilings.max_claims
        msgs = [
            {"role": "system", "content": ADAPTIVE_CLAIM_SYSTEM.format(n=max_claims)},
            {
                "role": "user",
                "content": f"Question: {question}\nAnswer: {draft}\nContext:\n{context_block(pool)}\n\nJSON:",
            },
        ]
        raw_response = llm.chat(msgs, tracker, temperature=0.0)
        claims = _parse(raw_response, max_claims)

        import re
        bridge_info = _detect_relational_bridge(question, draft, pool)
        if bridge_info and len(claims) <= 1:
            b_text = bridge_info.get("bridge_text", "")
            is_clean_bridge = bool(b_text) and not re.search(
                r'\b(what|which|who|whom|whose|where|when|why|how)\b|\?',
                b_text,
                re.IGNORECASE,
            )
            q_ent_lower = bridge_info["q_entity"].lower()
            has_bridge = any(q_ent_lower in c["text"].lower() for c in claims)
            if is_clean_bridge and not has_bridge:
                bridge_claim = {
                    "text": b_text,
                    "answer_bearing": False,
                    "depends_on": [],
                    "missing_deps": False,
                    "fallback": False,
                }
                if not claims:
                    claims = [
                        bridge_claim,
                        {
                            "text": bridge_info["ans_text"],
                            "answer_bearing": True,
                            "depends_on": [0],
                            "missing_deps": False,
                            "fallback": False,
                        },
                    ]
                else:
                    new_claims = [bridge_claim]
                    for c in claims:
                        shifted_deps = [d + 1 for d in c["depends_on"]]
                        if c["answer_bearing"] and 0 not in shifted_deps:
                            shifted_deps.append(0)
                        c["depends_on"] = sorted(shifted_deps)
                        new_claims.append(c)
                    claims = new_claims[:max_claims]

        if not claims:
            claims = [{
                "text": decl_text,
                "answer_bearing": True,
                "depends_on": [],
                "missing_deps": False,
                "fallback": True,
            }]
        elif len(claims) >= 2:
            # Remove ANY bare meta-answer wrapper ('Answer: X' / 'The answer is X.') regardless
            # of position when substantive factual claims exist, remapping depends_on indexes.
            import re
            meta_re = re.compile(
                r'^(?:the\s+)?(?:correct\s+)?answer(?:\s+to\s+(?:the\s+)?question)?\s*(?:is|:)\s*.+$',
                re.IGNORECASE,
            )
            substantive_indices = [
                idx for idx, cl in enumerate(claims)
                if not (meta_re.match(cl["text"].strip()) and len(cl["text"].split()) <= 12)
            ]
            if substantive_indices and len(substantive_indices) < len(claims):
                old_to_new = {old_i: new_i for new_i, old_i in enumerate(substantive_indices)}
                rebuilt = []
                had_ans = False
                for old_i in substantive_indices:
                    cl = dict(claims[old_i])
                    cl["depends_on"] = [old_to_new[d] for d in cl.get("depends_on", []) if d in old_to_new]
                    if cl.get("answer_bearing"):
                        had_ans = True
                    rebuilt.append(cl)
                if not had_ans:
                    rebuilt[-1]["answer_bearing"] = True
                claims = rebuilt

        # Enforce integrity on answer-bearing claim & ensure terminal punctuation on all claims
        # (DeBERTa-v3 NLI drops entailment sharply on unpunctuated declarative hypotheses).
        norm_draft = normalize_answer(draft)
        generic_entity_words = {
            "the", "a", "an", "of", "in", "on", "at", "and", "or", "is", "was",
            "county", "city", "state", "country", "university", "college", "school",
            "award", "prize", "film", "movie", "song", "album", "season", "band",
            "river", "lake", "park", "station", "building", "street", "road", "series",
            "company", "king", "queen", "president", "actor", "director", "writer",
        }
        all_draft_words = [w for w in norm_draft.split() if w and w not in {"the", "a", "an", "of", "in", "on", "at", "and", "or", "is", "was"}]
        distinctive_tokens = [w for w in all_draft_words if w not in generic_entity_words] or all_draft_words
        is_negative_draft = norm_draft in {"no", "none", "never", "neither", "false", "not"}
        for c in claims:
            if c.get("answer_bearing"):
                c_low = c["text"].lower()
                c_norm_words = set(normalize_answer(c["text"]).split())
                is_fragment = len(c["text"].split()) < 4
                has_unintended_neg = (not is_negative_draft) and bool(EvidenceEvaluator.EXPLICIT_NEG_PATTERN.search(c_low))
                swapped_entity = (
                    bool(distinctive_tokens)
                    and norm_draft not in {"yes", "no", "unknown"}
                    and not all(tok in c_norm_words for tok in distinctive_tokens[:2])
                )
                if is_fragment or has_unintended_neg or swapped_entity:
                    c["text"] = decl_text
            txt = c["text"].strip()
            if txt and txt[-1] not in ".!?":
                c["text"] = txt + "."

        in_delta = max(0, tracker.in_tokens - in_before)
        out_delta = max(0, tracker.out_tokens - out_before)
        budget_mgr.record_llm_call(in_tokens=in_delta, out_tokens=out_delta, role="decomposition")
        return claims

    def _verify_evidence_selectively(
        self,
        graph: AdaptiveBeliefGraph,
        passages: List[Dict[str, Any]],
        nli: Optional[Any],
        budget_mgr: AdaptiveBudgetManager,
    ) -> Tuple[int, int]:
        """Run false-negative-safe selective NLI within centralized budget."""
        if nli is None or not graph.claims or not passages:
            return 0, 0

        remaining_nli = budget_mgr.remaining_nli_budget()
        before_log_len = len(self.evidence_evaluator.pair_audit_log)

        pairs = self.evidence_evaluator.select_pairs_for_verification(
            graph,
            passages,
            only_critical=True,
            max_pairs_budget=remaining_nli,
        )

        # Count skipped entries logged during this selection call
        skipped = sum(
            1 for entry in self.evidence_evaluator.pair_audit_log[before_log_len:]
            if entry["action"] == "skipped"
        )

        if not pairs:
            return 0, skipped

        scored_tuples = []
        theta_s = self.evidence_evaluator.theta_s
        theta_c = self.evidence_evaluator.theta_c
        for claim, passage in pairs:
            p_ent, p_con = nli.best(claim.text, passage)
            # Single-sentence entailment rescue: when window=2 returns neutral (not contradicting)
            # on multi-sentence passages, check individual sentences to prevent attention dilution
            # (keeps p_con strictly from window=2 so contradiction sensitivity is untouched).
            if p_ent < theta_s and p_con < theta_c:
                sents = passage.get("sentences") or []
                if len(sents) > 1 and hasattr(nli, "_probs") and hasattr(nli, "i_ent"):
                    title = str(passage.get("title", "")).strip()
                    prefix = f"{title}: " if title else ""
                    single_wins = [prefix + str(s).strip() for s in sents if str(s).strip()]
                    if single_wins:
                        probs = nli._probs(single_wins, claim.text)
                        if len(probs) > 0:
                            p_ent = max(p_ent, float(probs[:, nli.i_ent].max()))
            scored_tuples.append((claim, passage, p_ent, p_con))

        self.evidence_evaluator.apply_verifications(graph, scored_tuples)
        budget_mgr.record_nli_batch(len(pairs))
        return len(pairs), skipped

    def _verify_compositional_claims(
        self,
        graph: AdaptiveBeliefGraph,
        nli: Optional[Any],
        budget_mgr: AdaptiveBudgetManager,
    ) -> int:
        """Verify answer-bearing synthesis claims against concatenated parent evidence passages."""
        if nli is None or budget_mgr.remaining_nli_budget() <= 0:
            return 0

        verified_count = 0
        for cid, claim in list(graph.claims.items()):
            has_strong_con = any(
                e.target_id == cid and e.edge_type == EdgeType.CONTRADICTS and e.weight >= 0.80
                for e in graph.edges
            )
            if not claim.is_answer_bearing or claim.status not in ("unverified", "refuted") or has_strong_con:
                continue

            parent_ids = [
                e.target_id for e in graph.edges
                if e.source_id == cid and e.edge_type == EdgeType.DEPENDS_ON and e.target_id in graph.claims
            ]
            if not parent_ids or not all(graph.claims[pid].status == "supported" for pid in parent_ids):
                continue

            # Gather distinct supporting evidence passages from all verified parents (and ancestors)
            ancestor_ids = set(parent_ids)
            queue = list(parent_ids)
            while queue:
                curr = queue.pop(0)
                for e in graph.edges:
                    if e.source_id == curr and e.edge_type == EdgeType.DEPENDS_ON and e.target_id not in ancestor_ids:
                        ancestor_ids.add(e.target_id)
                        queue.append(e.target_id)

            sup_ev_ids: List[str] = []
            for e in graph.edges:
                if e.target_id in ancestor_ids and e.edge_type == EdgeType.SUPPORTS and e.source_id in graph.evidence:
                    if e.source_id not in sup_ev_ids:
                        sup_ev_ids.append(e.source_id)

            if len(sup_ev_ids) < 2:
                continue

            if budget_mgr.remaining_nli_budget() <= 0:
                break

            import re
            joint_titles = [graph.evidence[eid].title for eid in sup_ev_ids[:4]]
            # Select sentences from each supporting passage overlapping the claim/ancestors
            target_tokens = set(re.findall(r'[a-z0-9]{3,}', claim.text.lower()))
            for aid in ancestor_ids:
                target_tokens.update(re.findall(r'[a-z0-9]{3,}', graph.claims[aid].text.lower()))

            joint_snippets = []
            for eid in sup_ev_ids[:4]:
                ev_text = graph.evidence[eid].text.strip()
                sents = re.split(r'(?<=[.!?])\s+', ev_text)
                if len(sents) <= 2:
                    joint_snippets.append(ev_text[:450])
                else:
                    # Pick top 2 sentences by token overlap
                    scored = sorted(
                        sents,
                        key=lambda s: len(set(re.findall(r'[a-z0-9]{3,}', s.lower())) & target_tokens),
                        reverse=True,
                    )
                    joint_snippets.append(" ".join(scored[:2])[:450])

            combined_snippet = " ".join(joint_snippets)
            joint_passage = {
                "title": " + ".join(joint_titles),
                "sentences": [combined_snippet],
                "text": combined_snippet,
            }
            p_ent, _p_con = nli.best(claim.text, joint_passage)
            budget_mgr.record_nli_batch(1)
            verified_count += 1

            if p_ent >= self.evidence_evaluator.theta_s:
                joint_id = f"joint_{cid}"
                graph.add_evidence(
                    evidence_id=joint_id,
                    title=joint_passage["title"],
                    text=joint_passage["text"],
                    source_retriever="compositional_joint",
                )
                graph.add_nli_verification(
                    evidence_id=joint_id,
                    claim_id=cid,
                    p_ent=p_ent,
                    p_con=0.0,
                    theta_s=self.evidence_evaluator.theta_s,
                    theta_c=self.evidence_evaluator.theta_c,
                )

        return verified_count
