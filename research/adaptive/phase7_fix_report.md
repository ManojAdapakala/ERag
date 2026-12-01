# Phase 7 Fix Report — Gate 7 Re-Evaluation

**Date:** 2026-11-11  
**Baseline Preserved:** `dev_phase7_v1` / `dev_phase7_v6` / `dev_phase7_cross` / `dev_phase7_cross_v3` untouched  
**Post-Fix Runs:** `dev_phase7_v7` (HotpotQA dev, $N=30$ × 3 retrievers) and `dev_phase7_cross_v4` (2Wiki & MuSiQue dev, $N=15$ × `bge`)  
**Test Suite (`.\.venv\Scripts\pytest.exe -q`):** **`193 passed`**, `0` failed, `0` skipped (`60.62s`).

---

## 1. Summary of Implemented Fixes

1. **IRCoT Abstention Confidence Bug ([run_adaptive_benchmark.py](file:///d:/erag/scripts/run_adaptive_benchmark.py)):**
   - Replaced hardcoded `"confidence_for_calibration": 1.0` with `0.0 if abstained else 1.0`; added `raw_epistemic_confidence` (pre-abstention `min(eff)`) and `selective_auroc` / `selective_ece_10bin` / `selective_brier` / `selective_f1` strictly over answered items.
2. **Sentence-Local Negation & Numeric Entity Grounding ([evidence.py](file:///d:/erag/src/adaptive/evidence.py)):**
   - Added `_entity_appears_in_text` preserving numeric tokens (`"10"` in `"10 Hudson Yards"`) and requiring all significant tokens rather than first/last truncation (`"500 West 30th Street ... Hudson Yards"` false contradiction resolved).
   - Added `_has_relevant_negation` requiring `EXPLICIT_NEG_PATTERN` to co-occur in sentences mentioning the claim's entity/subject rather than unrelated background prose (`"Alma the Younger"`, `"1977 New York Jets"`, `"Havisham"`).
3. **Orphan-Premise Linking & Claim Integrity ([engine.py](file:///d:/erag/src/adaptive/engine.py), [reasoning_controller.py](file:///d:/erag/src/adaptive/reasoning_controller.py)):**
   - Linked preceding premise claims automatically when `answer_bearing` claims omit `"depends_on"`; aligned `answer_confidence` in `compute_epistemic_state` to `min(eff)` across all critical claims.
   - Blocked bare fragments (`< 4` words), unintended negative answer claims (`"X is not..."`), and silent draft-entity swaps (`"Baltimore County"` vs `"Anne Arundel County"`) in `_decompose_claims`.
   - Restricted SC to skip already contradiction-vetoed or `evidence_sufficiency == 0.0` states.
4. **Regression Tests Added ([test_adaptive_reasoning.py](file:///d:/erag/tests/test_adaptive_reasoning.py)):**
   - `test_evidence_evaluator_numeric_entity_and_sentence_local_negation`
   - `test_engine_blocks_negated_answer_claim_and_entity_swap`
   - `test_engine_links_orphaned_bridge_premise_and_computes_weakest_link`

---

## 2. Before vs. After & Paired Comparisons (with 95% Wilson CIs & McNemar Exact Tests)

All comparisons evaluate identical dev subsets and identical configurations (`configs/adaptive.yaml`). Paired EM significance is tested via exact two-sided McNemar binomial tests.

### 2.1 `erag_adaptive` Before (`v6`/`v3`) vs. After (`v7`/`v4`)

| Cell (N) | EM (`Before -> After`) | +Gained / -Lost (McNemar $p$) | F1 (`Before -> After`) | Coverage (`Before -> After`) | Evid Rec (`Before -> After`) | ECE-10 (`Before -> After`) | Full AUROC (`Before -> After`) | Calls (`Before -> After`) |
|---|---|---|---|---|---|---|---|---|
| HotpotQA `bge` (30) | 0.500 -> 0.467 | +2 / -3 ($p=1.000$) | 0.633 -> 0.585 | 0.833 -> 0.700 | 0.883 -> 0.883 | 0.227 -> **0.141** | 0.696 -> **0.763** | 2.97 -> 2.93 |
| HotpotQA `bm25` (30) | 0.467 -> **0.533** | +3 / -1 ($p=0.625$) | 0.547 -> **0.656** | 0.733 -> **0.800** | 0.867 -> 0.867 | 0.231 -> **0.226** | 0.768 -> 0.641 | 3.00 -> 3.43 |
| HotpotQA `minilm` (30) | 0.400 -> **0.500** | +4 / -1 ($p=0.375$) | 0.533 -> **0.601** | 0.733 -> **0.767** | 0.933 -> 0.900 | 0.338 -> **0.125** | 0.694 -> **0.796** | 3.63 -> **3.20** |
| 2Wiki `bge` (15) | 0.333 -> 0.333 | +1 / -1 ($p=1.000$) | 0.429 -> 0.384 | 0.533 -> 0.467 | 1.000 -> 1.000 | 0.198 -> **0.042** | 0.760 -> **0.890** | 3.40 -> 4.07 |
| MuSiQue `bge` (15) | 0.333 -> **0.400** | +2 / -1 ($p=1.000$) | 0.490 -> **0.589** | 0.667 -> **0.733** | 0.806 -> **0.850** | 0.350 -> **0.078** | 0.590 -> **0.750** | 3.60 -> 4.07 |

*Regression Note on HotpotQA `bge` (`-0.033` EM) & `minilm` (`-0.033` EvRec):*
- On HotpotQA `bge`, fixing orphaned bridge premises (`_populate_graph`) intentionally caught two unverified `c0` claims (`5ae07b01`, `5ae113de`), lowering coverage (`0.833 -> 0.700`), reducing `ECE-10` (`0.227 -> 0.141`), and lifting `Selective EM` (`0.600 -> 0.667`). `only_IRCoT` remained `5` vs `0` (`p=0.062`).
- On `bm25` (`AUROC 0.768 -> 0.641`), answering more borderline items (`cov 0.733 -> 0.800`) added one `conf=0.86` formatting mismatch (`EM=0`) to the answered pool while increasing both overall EM (`+6.7` pts) and F1 (`+10.9` pts).

### 2.2 `erag_adaptive` (`v7`/`v4`) vs. `ircot_controlled` (`v7`/`v4`) with Uncertainty Intervals

| Cell (N) | `ERAG` EM [95% Wilson CI] | `IRCoT` EM [95% Wilson CI] | Paired Disc. (`ERAG` / `IRCoT`, McNemar $p$) | `ERAG` vs `IRCoT` F1 | `ERAG` vs `IRCoT` EvRec | `ERAG` vs `IRCoT` ECE-10 | `ERAG` vs `IRCoT` Full AUROC |
|---|---|---|---|---|---|---|---|
| HotpotQA `bge` (30) | 0.467 [0.302, 0.639] | 0.633 [0.455, 0.781] | 0 / 5 ($p=0.062$) | 0.585 vs 0.741 | **0.883** vs 0.817 | **0.141** vs 0.267 | **0.763** vs 0.636 |
| HotpotQA `bm25` (30) | 0.533 [0.361, 0.698] | 0.633 [0.455, 0.781] | 1 / 4 ($p=0.375$) | 0.656 vs 0.703 | **0.867** vs 0.733 | **0.226** vs 0.233 | 0.641 vs 0.682 |
| HotpotQA `minilm` (30) | **0.500** [0.332, 0.668] | 0.467 [0.302, 0.639] | 4 / 3 ($p=1.000$) | **0.601** vs 0.579 | **0.900** vs 0.683 | **0.125** vs 0.333 | **0.796** vs 0.688 |
| 2Wiki `bge` (15) | **0.333** [0.152, 0.583] | **0.333** [0.152, 0.583] | 1 / 1 ($p=1.000$) | 0.384 vs 0.440 | **1.000** vs 0.817 | **0.042** vs 0.200 | **0.890** vs 0.850 |
| MuSiQue `bge` (15) | **0.400** [0.198, 0.643] | **0.400** [0.198, 0.643] | 1 / 1 ($p=1.000$) | **0.589** vs 0.550 | **0.850** vs 0.650 | **0.078** vs 0.333 | **0.750** vs 0.722 |

*Statistical Reliability Statement:* At $N=30$ (`95% CI` width `±0.16–0.17`) and $N=15$ (`±0.22–0.24`), none of the paired EM differences reach $p < 0.05$ (`p = 0.062–1.000`). **Exploratory dev trends are positive** (`erag_adaptive` now leads or ties EM on 3/5 cells—HotpotQA MiniLM, 2Wiki BGE, MuSiQue BGE—and dominates Evidence Recall and `ECE-10` on 5/5 cells), while **definitive statistical conclusions require the $N=400$ benchmark**.

---

## 3. Remaining Limitations & Trade-Offs

1. **Primary Benchmark (`HotpotQA BGE` & `BM25`) Raw EM Deficit:** `-16.7` pts on BGE (`0.467 vs 0.633`) and `-10.0` pts on BM25 (`0.533 vs 0.633`), driven by `format_or_granularity_mismatch` (`12/30` non-EM items) and residual NLI over-abstention (`8/30` items).
2. **Flat Intra-Answer Discrimination (`Selective AUROC = 0.371–0.617`):** Because verified heuristic confidence saturates near `0.855–0.988` without post-hoc calibration, ranking among answered predictions remains weak even though overall abstention calibration (`ECE-10 = 0.042–0.226`) is strong.
3. **API Cost & Latency:** `erag_adaptive` requires `1.37x–2.66x` higher API cost (`\$0.487–\$0.783` vs `\$0.246–\$0.418` per 1k) and `~3–6x` higher CPU wall-clock time due to DeBERTa-v3 NLI.

---

## 4. Approval Recommendation

**FIXES PARTIALLY VERIFIED — MORE WORK REQUIRED**

Core implementation bugs (`IRCoT` AUROC=0.500 abstention handling, silent entity-swapping, negated answer claims, orphaned bridge premises, numbered-entity/background-negation NLI noise, and wasted SC) are genuinely resolved and verified (`193 passed`; gains on HotpotQA BM25/MiniLM and MuSiQue). However, on the **primary HotpotQA BGE cell**, `erag_adaptive` still trails `ircot_controlled` in raw EM (`0.467 vs 0.633`, `p=0.062`) and matched-coverage `SelEM` (`0.667 vs 0.704`), and answered-only `Selective AUROC` (`0.371–0.617`) remains near chance. Do not proceed automatically to Phase 8 Freeze / Phase 9 Test-400 without explicit PI sign-off on whether these diagnosed trade-offs are acceptable as-is or warrant one further dev-only calibration/precision iteration.

