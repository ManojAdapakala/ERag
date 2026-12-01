# Phase 3 Implementation Report (Corrected): Genuine Adaptive Reasoning

**Phase:** Phase 3 Adaptive Reasoning Implementation (Post-Correction)  
**Date:** 2026-11-10  
**Anchor Commit:** `d34002812dc95b634e211f24f412c9e623693b03`  
**Status:** Corrected, Hardened, and Verified  

---

## 1. Summary of Part A Corrections Applied

All six architectural corrections required before proceeding to Phase 4/5 have been implemented and verified:

### 1.1 Conditional Self-Consistency & Sample-Accounting Policy
- **Removed mandatory minimum `2 <= k <= 5` sampling.**
- **Explicit Classification of Initial Draft:**
  - The initial candidate answer is generated greedily at `temperature=0.0` (`role="initial_draft"`).
  - Because `T=0.0` is deterministic decoding rather than an i.i.d. stochastic sample (`T=0.7`), it is **a separate preliminary deterministic candidate** and is **NOT double-counted** in `sc_samples`.
  - When independent NLI evidence verification already satisfies `evidence_sufficiency == 1.0`, `dependency_completeness == True`, `contradiction_risk < theta_contradiction`, and `answer_confidence >= theta_fast`, the system accepts the 1 deterministic candidate and terminates with **`sc_samples = 0` (1 total LLM completion)**.
- **Conditional Resampling:**
  - Stochastic self-consistency (`T=0.7`) is invoked **only if epistemic uncertainty remains**, drawing 1 sample at a time up to `ceilings.max_sc_samples` (default `5`), stopping early upon agreement with the draft, unanimous consensus across $\ge 2$ stochastic samples, or strict majority.
  - Budget accounting logs `initial_draft_calls`, `decomposition_calls`, `sc_samples`, and `query_reformulation_calls` separately so `llm_calls` equals their exact sum without double-counting.

### 1.2 Hop 0 Evidence-First Stopping Behavior
- **Definition of Hop 0:** The initial retrieval + candidate generation + claim decomposition (when needed) + NLI verification stage, completed without an additional iterative retrieval/reasoning cycle.
- **Evidence-First Order:** Initial retrieval $\to$ 1 initial candidate answer $\to$ decomposition (skipped for trivial 1-hop direct queries) $\to$ NLI evidence verification $\to$ evaluate epistemic state.
- **Outcome:**
  - A sufficiently verified direct question exits at Hop 0 (`stop_reason="sufficient_evidence_verified"`) with **1 LLM call**.
  - An uncertain direct question (weak or missing Hop 0 evidence) is **not** forced to stop at Hop 0; it proceeds to Hop 1 retrieval or conditional SC.

### 1.3 Decoupled Dynamic Top-$k$, Retrieval Ops, and Hops
- Strictly separated parameters:
  - `top_k`: Candidates requested per search (`1` for crisp single-entity direct lookup, `2` for ordinary direct lookup, `3` for bridge, `4` for comparison/compositional; dynamically adjusted per hop).
  - `retrieval_ops`: Total search executions against the retriever index.
  - `reasoning_hops`: Iterative expansion cycles after Hop 0.
- Removed any mandatory minimum of 2 documents or 2 retrieval rounds. Stops immediately after any retrieval operation if evidence sufficiency and completeness are met.

### 1.4 False-Negative Safety Review of Selective NLI Verification
- **Deficits Identified in Previous Design:**
  1. Skipping claims with `eff >= 0.85` allowed newly retrieved passages containing contradictions to go unchecked on high-prior claims.
  2. Skipping topic-disjoint passages via surface keyword overlap risked missing useful bridge passages (via aliases/pronouns), negations, temporal mismatches, and entity mismatches.
- **Corrected Policy (`src/adaptive/evidence.py`, `verification_mode="safe"`):**
  - Cross-hop deduplication tracks exact `(claim_id, passage_key)` pairs already scored (`skip_reason="already_verified_pair"`), preventing redundant CPU work across hops while **never skipping unverified passages on critical claims** due to high `eff` or surface lexical mismatch.
  - Every considered `(claim, passage)` pair is recorded in `pair_audit_log` with explicit `action` (`verified` vs `skipped`) and `skip_reason` (`already_verified_pair`, `non_critical_claim_deferred`, `nli_budget_ceiling_reached`, `topic_disjoint_filtered`).

### 1.5 Six Distinct Epistemic Variables & Formal Semantics
1. **`claim_confidence` (`claim_confidences`, `claim_confidence_details`):**
   - Explicitly documented as a **bounded logit-sigmoid heuristic score**: $\sigma(\text{clip}(\text{logit}(c_0) + w_s \sum p_{\text{sup}} - w_c \sum p_{\text{con}}, -6, 6))$, initialized from neutral prior $c_0 = 0.50$ (`logit=0.0`) so evidence drives belief. `is_calibrated = False` (not a calibrated probability).
2. **`answer_confidence` (`answer_confidence_detail`):**
   - Weakest-link minimum along critical dependency paths: $\min_{c \in \text{Critical}} \text{eff}_c$, recording `limiting_claim_id`.
3. **`evidence_sufficiency` (`evidence_sufficiency_detail`):**
   - Explicit numerator/denominator (`supported_critical_claims / total_critical_claims`); fixed empty-graph edge case to return `0.0` (previously erroneously returned `1.0`).
4. **`dependency_completeness` (`dependency_completeness_detail`):**
   - Boolean plus structured dictionary: `is_complete`, `individual_status`, `missing_dependency_ids`, and `unverified_critical_paths`.
5. **`contradiction_risk` (`contradiction_risk_detail`):**
   - Peak NLI contradiction probability (`softmax(logits)[i_con]`) across critical-path `CONTRADICTS` edges, plus `per_claim_max_contradiction` and `contradicting_evidence`.
6. **`unresolved_requirements`:**
   - Structured list preserving exact `claim_id`, `text`, `claim_type`, `status`, `effective_conf`, `missing_dependency_ids`, and `reason`.

### 1.6 Centralized Emergency Safety Ceilings
- `AdaptiveBudgetManager` (`src/adaptive/budget.py`) is now the **single authority** for all limits (`max_llm_calls`, `max_total_tokens`, `max_reasoning_hops`, `max_pool_size`, `max_nli_ops`, `max_sc_samples`, `max_claims`, `max_wall_clock_s`). Conflicting hardcoded constants in `QueryAnalyzer`, `AdaptiveRetrievalController`, and `AdaptiveERAGEngine` were removed.
- Ceiling triggers use strict exceedance / pre-operation checks (`can_afford_*`), capture `ceiling_state_snapshot`, preserve `unresolved_at_termination`, record `stop_reason = "emergency_ceiling:<dim>"`, and set `completed_by_evidence = False` with forced abstention if critical evidence is unverified.

---

## 2. Verification Summary

- `tests/test_adaptive_architecture.py` + `tests/test_adaptive_reasoning.py`: **32 passed** (including all 7 adversarial NLI scenarios, independent tests for all 6 epistemic variables, 1-completion Hop 0 verified execution, uncertain direct continuation, conditional SC sample accounting, and ceiling-breach safety).
