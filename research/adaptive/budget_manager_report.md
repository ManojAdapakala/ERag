# Phase 4 Implementation Report: Dynamic Budget Manager & Safety Ceilings

**Phase:** Phase 4 Dynamic Budget Manager  
**Date:** 2026-11-10  
**Anchor Commit:** `d34002812dc95b634e211f24f412c9e623693b03`  
**Central Config:** [`configs/adaptive.yaml`](file:///d:/erag/configs/adaptive.yaml)  

---

## 1. Architecture: Operating Budgets vs Emergency Safety Ceilings

[`AdaptiveBudgetManager`](file:///d:/erag/src/adaptive/budget.py) strictly separates **normal dynamic operating policy** (`OperatingBudget`) from **configurable emergency safety ceilings** (`EmergencyCeilings`):

1. **Dynamic Operating Budgets (`allocate_initial_budget`):**
   - At query start, `QueryProfile` complexity (`reasoning_type`, `estimated_hops`, `bridge_risk`, `ambiguity_score`, `expected_evidence_count`) determines an initial complexity tier (`low`, `medium`, `high`) and initial soft allocations (`soft_llm_calls`, `soft_retrieval_ops`, `soft_sc_samples`, `soft_nli_ops`).
   - Direct low-risk queries receive minimal initial allocations (`soft_llm_calls=2`, `soft_sc_samples=1`); multi-hop bridge and compositional queries receive progressively larger allocations (`5–8` calls).

2. **Post-Operation Marginal Cost-Benefit Reallocation (`evaluate_operation_utility` & `should_continue_operation`):**
   - After major operations, the manager evaluates expected epistemic benefit $\mathbb{E}[\Delta \text{Benefit}]$ from `EpistemicState` (`evidence_sufficiency`, `dependency_completeness`, `answer_confidence`, `contradiction_risk`) against normalized marginal API and CPU compute cost $\Delta\text{Cost}$.
   - **Upward Reallocation:** When an unresolved epistemic gap persists with high expected utility ($\mathbb{E}[\Delta \text{Benefit}] \ge 0.45$, $\text{utility\_ratio} \ge \text{min\_utility\_ratio}$) and emergency ceilings still have headroom, soft allocations expand dynamically (`reallocated_for_epistemic_gap`).
   - **Operating Stops:** When expected benefit no longer justifies marginal cost (`operating_budget:marginal_cost_exceeds_benefit`) or consecutive hops yield no epistemic gain (`operating_budget:diminishing_epistemic_returns`), execution halts cleanly without hitting emergency ceilings.
   - **Zero-Evidence Sampling Guard:** Conditional self-consistency is assigned `expected_benefit = 0.0` when `evidence_sufficiency == 0.0`, preventing wasteful LLM resampling when evidence itself is missing.

---

## 2. All 12 Budget Dimensions Tracked

1. `llm_calls` (disaggregated into `initial_draft_calls`, `decomposition_calls`, `sc_samples`, `query_reformulation_calls`)
2. `in_tokens`
3. `out_tokens`
4. `total_tokens`
5. `api_cost_usd` (Groq `openai/gpt-oss-20b`: \$0.15/1M prompt, \$0.60/1M completion)
6. `retrieval_ops`
7. `retrieval_candidates`
8. `pool_size`
9. `nli_ops`
10. `reasoning_hops`
11. `sc_samples`
12. `wall_clock_ms`

---

## 3. Centralized Emergency Safety Ceilings

Configured exclusively in [`configs/adaptive.yaml`](file:///d:/erag/configs/adaptive.yaml) and enforced by [`EmergencyCeilings`](file:///d:/erag/src/adaptive/budget.py):
- `max_llm_calls`: 12
- `max_total_tokens`: 16,384
- `max_api_cost_usd`: \$0.05
- `max_retrieval_ops`: 6
- `max_reasoning_hops`: 4
- `max_pool_size`: 15
- `max_nli_ops`: 40
- `max_sc_samples`: 5
- `max_claims`: 5
- `max_wall_clock_s`: 45.0s

When any ceiling triggers:
- Halts safely and records `ceiling_breached = True` and `breached_dimension`.
- Captures `ceiling_state_snapshot` across all 12 metrics.
- Preserves `unresolved_at_termination` and records `final_outcome` (`answer_returned`, `abstained`, `output_reason`, `completed_by_evidence`).

