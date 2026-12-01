# Phase 7 Final Focused Diagnostic Report (Gate 7 Iteration)

**Date:** 2026-11-11  
**Scope:** Isolated single-mechanism experiments (`Exp A`, `Exp B`, `Exp C`, and analytical `Exp D`) on development splits only (`hotpotqa/dev` $N=30$ × 3 retrievers; `2wikimultihopqa/dev` & `musique/dev` $N=15$ × `bge`), preserving `configs/adaptive.yaml`, historical files, and all prior dev baselines (`dev_phase7_v7` / `dev_phase7_cross_v4` / `ircot_controlled`) intact.  
**Test Suite Verification (`.\.venv\Scripts\pytest.exe -q`):** **`196 passed`**, `0` failed, `0` skipped (`53.46s`).

---

## 1. Root-Cause Investigation of HotpotQA `BGE` EM Gap (`0.467` vs `0.633`)

Comparing `erag_adaptive` (`v7`: `EM=0.467`) against `ircot_controlled` (`v7`: `EM=0.633`) on identical HotpotQA `BGE` dev queries ($N=30$) showed `0` ERAG-only wins vs `5` IRCoT-only wins (`McNemar p = 0.062`). Per-question audit isolated all 5 disagreements:

| Question ID | Gold Answer | `IRCoT` Pred | `ERAG v7` Draft -> Pred | Origin | Fixability Without Overconfidence |
|---|---|---|---|---|---|
| `5ae113de` | `'110'` | `'110'` | `'110'` -> `'unknown'` | NLI verification (`Berthold Ullman` unpunctuated `c0` scored `0.402` vs `0.990` with `.`) | Fixable via terminal punctuation normalization + format note |
| `5a8f9792` | `'Central Park'` | `'Central Park'` | `'Central Park'` -> `'unknown'` | NLI negation bleed (`1977 New York Jets` `"did not play in Sept"` + `matched=2/3`) | Fixable via strict same-sentence negation check |
| `5adde99b` | `'45th Infantry Division'` | `'45th Infantry Division'` | `'45th Infantry Division'` -> `'unknown'` | Claim decomposition (`c0` literally `"Answer: 45th Infantry Division"`, `CON=0.995`) | Fixable via position-invariant meta-claim stripping |
| `5add2dae` | `'W. R. Grace Building'` | `'W. R. Grace Building'` | `'W. R. Grace Building.'` -> `'unknown'` | NLI attention dilution (`window=2` on `10 Hudson Yards` gave `0.402` vs `0.992` single-sent) | Fixable via single-sentence entailment rescue |
| `5abbb425` | `'George Bernard Shaw'` | `'George Bernard Shaw'` | `'Shaw'` -> `'Shaw'` | Extraction granularity (`F1=0.50`) + NLI neutral on implicit synthesis `c2` | Partially LLM variance under shared prompt |

Critically, **4 of 5 disagreements stemmed from NLI/claim-decomposition defects (`5ae113de`, `5a8f9792`, `5adde99b`, `5add2dae`), NOT retrieval or answering inability**.

---

## 2. All 18 NLI Over-Abstention Cases (`v7` / `cross_v4`) & Verification Precision

Auditing all 18 cases labeled `over_abstention_false_contradiction` (10) or `over_abstention_unverified_premise` (8) across the 5 `v7`/`cross_v4` dev cells separates them into five distinct causes, and shows **13 of 18 (`72.2%`) resolve cleanly in `expABC` without weakening genuine contradiction protection**:

1. **Attention-Dilution / Punctuation NLI False Neutrals (`5 / 18`) — 5/5 Resolved:**
   - `hotpotqa/bge` & `bm25` `5ae113de` (`Berthold Ullman`: unpunctuated hypothesis `p_ent = 0.402` -> punctuated `0.990`): resolved -> `'110 acres'` (`answered, F1=0.67`).
   - `hotpotqa/bge`, `bm25`, `minilm` `5add2dae` (`10 Hudson Yards` diluted by 2-sentence `window=2` from `0.992` -> `0.402`): all 3 resolved -> **`EM = 1.0`** (`'W. R. Grace Building'`).
   - *(Also rescued `2wiki/bge cb9d5ad4` `Hugo Carvana` single-sent `0.0005 -> 0.515`: **`EM = 1.0`**!)*
2. **Incorrect Meta-Claim / Self-Contradiction / Alias Artifacts (`5 / 18`) — 3/5 Resolved:**
   - `hotpotqa/bge` & `minilm` `5adde99b` (`c0 = "Answer: 45th Infantry Division"` refuted at `0.995`): both resolved -> **`EM = 1.0`**.
   - `2wiki/bge 86b79d2c` (`Philip III of France` self-contradiction at `p_ent = 0.515 < 0.75` without negation): resolved -> **`EM = 1.0`** (`'Perpignan'`).
   - Residual (`2 / 5` preserved abstentions): `hotpotqa/bge 5ab70139` (decomposer `c1` entity mismatch vs `Oasis Valley`) and `musique/bge 4hop1__512` (`John Cabot`: missing 4th hop `rec=0.75` + `"Venetian"` vs `"Italian"` lexical alias).
3. **Negation Detection Errors (`4 / 18`) — 3/4 Resolved:**
   - `2wiki/bge 415c96a2` (`Miss Lovely` adjacent `idx+1` sentence `"I'd never seen"` bleed onto `Fassbinder`): resolved -> **`EM = 1.0`**.
   - `hotpotqa/bge 5a8f9792` (`Central Park`): resolved -> **`EM = 1.0`**. (`hotpotqa/minilm 5a8f9792` stayed abstained on direct same-sentence Jets+Shea negation).
   - `2wiki/bge 86b79d2c` (`Louis, Grand Dauphin` `"never became king"`): resolved -> **`EM = 1.0`**.
4. **Implicit Bridge Reasoning (`2 / 18`) — 2/2 Resolved via Hop / Single-Sentence Support:**
   - `hotpotqa/minilm 5abd44d9` (`Jefferson Memorial`) and `2wiki/bge 48f484da` (`S for Sex, S for Secret`): both resolved -> **`EM = 1.0`**.
5. **Genuine Unsupported / False-Presupposition Contradictions (`2 / 18`) — 2/2 Preserved:**
   - `hotpotqa/bm25` & `minilm` `5adffb46` (`China in Your Hand` refutes HotpotQA's false presupposition that George Harrison's `"Got My Mind Set on You"` topped the UK chart): **contradiction veto preserved** (`abstained_contradiction_veto`), proving contradiction safety was not weakened.

---

## 3. E-RAG Confidence Ranking Audit (`Selective AUROC`)

*(Note: `conf` and `eff` are bounded heuristic belief scores (`is_calibrated: False`), NOT calibrated probabilities.)*

1. **Distribution & Saturation Cause:**
   - On answered items in `v7` HotpotQA `BGE` ($n=21$), `right_conf` clusters tightly at `[0.500, 0.855–0.858, 0.972]`, while `wrong_conf` falls in `[0.500, 0.846–0.858, 0.952, 0.969]`.
   - Two mechanisms compress `Selective AUROC(EM)` (`0.327–0.588` in `expABC`, `0.111` with $n_{\text{neg}}=1$ in 2Wiki):
     a) **Additive evidence boosting (`sum(sup_weights)` in [graph.py](file:///d:/erag/src/adaptive/graph.py)):** Multiple secondary passage matches push wrong/partial items (e.g., `5a829306 '1979'` at `0.969`) above single-gold verified truths (`sigmoid(1.8 * 0.99) = 0.856–0.858`).
     b) **Strict binary EM vs semantic correctness (`F1 >= 0.5`):** In `expABC`, evaluating `Selective AUROC` against semantic correctness (`F1 >= 0.5`) yields **`0.621`** (`HotpotQA BGE`), **`0.830`** (`MiniLM`), and **`0.875`** (`MuSiQue BGE`; `1 / (1 + hops) = 0.906`). Thus, heuristic epistemic scores rank genuine factual correctness well on MiniLM and MuSiQue, but cannot distinguish `'110 acres'`/`'Thomas Mann'` (`EM=0, F1=0.67–0.80`) from exact gold strings at `conf ≈ 0.86`.
2. **Experiment D — Non-Additive Evidence Ranking Test (`expABC` Answered Subsets):**
   Testing non-additive `min_max_sup` (`min_c max_e p_ent(e -> c)`) and `mean_max_sup` (removing `sum(sup_weights)` multi-passage inflation without changing thresholds) improved `Selective AUROC(EM)` on all 3 HotpotQA cells (`BGE: 0.397 -> 0.507`, `BM25: 0.327 -> 0.415`, `MiniLM: 0.588 -> 0.647`), while `mean_max_sup` stayed flat/noisy on small `n=10` 2Wiki/MuSiQue subsets (`0.000` with `n_neg=1` on 2Wiki; `0.360` on MuSiQue, `F1>=0.5: 0.812`). Therefore, switching `graph.py` scoring before $N=400$ calibration fitting is unnecessary (`Full ECE-10bin` already dominates IRCoT on 5/5 cells), and additive saturation is documented as a methodological property of unweighted logit summation.

---

## 4. Controlled Experiments (Isolated Progression & Cross-Cell Validation)

### 4.1 Isolated Mechanism Progression on Primary Cell (`hotpotqa/dev/bge`, $N=30$)

| Run | Isolated Mechanism Changed | EM | F1 | Evid Rec | Cov | Sel EM | Sel F1 | ECE-10 | AUROC | Sel AUROC | Calls | Cost / 1k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `v7` Baseline | — | 0.4667 | 0.5846 | 0.8833 | 0.7000 | 0.6667 | 0.8351 | **0.1408** | **0.7634** | 0.4592 | 2.93 | \$0.4871 |
| `+ Exp A` (`dev_p7_expA`) | Terminal `.` on claims + position-invariant meta-claim stripping ([engine.py](file:///d:/erag/src/adaptive/engine.py)) | 0.5000 | 0.6402 | 0.8833 | 0.7667 | 0.6522 | 0.8350 | 0.2038 | 0.7289 | **0.4917** | 2.93 | \$0.4796 |
| `+ Exp B` (`dev_p7_expAB`) | Neutral-only single-sentence entailment rescue keeping `p_con` from `win=2` ([engine.py](file:///d:/erag/src/adaptive/engine.py)) | **0.5667** | **0.6902** | 0.8833 | 0.8000 | **0.7083** | **0.8627** | 0.1892 | 0.6471 | 0.3445 | 2.83 | \$0.4667 |
| `+ Exp C` (`dev_p7_expABC`) | Same-sentence negation boundary + non-negated coherence at `p_ent >= theta_s` ([evidence.py](file:///d:/erag/src/adaptive/evidence.py)) | **0.5667** | **0.6902** | 0.8833 | **0.8333** | 0.6800 | 0.8282 | 0.1940 | 0.6290 | 0.3971 | **2.73** | **\$0.4450** |
| `IRCoT` (`v7`) | Comparator baseline | 0.6333 | 0.7405 | 0.8167 | 0.9000 | 0.7037 | 0.8228 | 0.2667 | 0.6364 | 0.5000 | 2.50 | \$0.3183 |

### 4.2 Full 5-Cell Validation (`expABC` vs `v7`/`cross_v4` and `ircot_controlled`)

| Cell (N) | `ERAG v7 -> expABC` EM (+G/-L, $p$) [95% CI] | `IRCoT` EM | `ERAG vs IRCoT` Disc ($p$) | `ERAG` F1 | `IRCoT` F1 | `ERAG` EvRec | `IRCoT` EvRec | `ERAG` ECE-10 | `IRCoT` ECE-10 | `ERAG` Cost/1k |
|---|---|---|---|---|---|---|---|---|---|---|
| HotpotQA `bge` (30) | 0.467 -> **0.567** (+4/-1, $p=0.375$) [0.392, 0.726] | 0.633 | 0 / 2 ($p=0.500$) | 0.690 | 0.741 | **0.883** | 0.817 | **0.194** | 0.267 | \$0.4450 |
| HotpotQA `bm25` (30) | 0.533 -> 0.533 (+1/-1, $p=1.000$) [0.361, 0.698] | 0.633 | 1 / 4 ($p=0.375$) | 0.691 | 0.703 | **0.850** | 0.733 | **0.225** | 0.233 | \$0.5524 |
| HotpotQA `minilm` (30) | 0.500 -> **0.567** (+3/-1, $p=0.625$) [0.392, 0.726] | 0.467 | 4 / 1 ($p=0.375$) | **0.690** | 0.579 | **0.900** | 0.683 | **0.151** | 0.333 | \$0.4869 |
| 2Wiki `bge` (15) | 0.333 -> **0.600** (+4/-0, $p=0.125$) [0.357, 0.802] | 0.333 | 4 / 0 ($p=0.125$) | **0.618** | 0.440 | **1.000** | 0.817 | **0.101** | 0.200 | \$0.5677 |
| MuSiQue `bge` (15) | 0.400 -> 0.333 (+0/-1, $p=1.000$) [0.152, 0.583] | 0.400 | 1 / 2 ($p=1.000$) | 0.496 | 0.550 | **0.806** | 0.650 | **0.134** | 0.333 | \$0.8142 |

### 4.3 Regression & Remaining Disagreement Analysis
- **HotpotQA `bge` Remaining IRCoT Wins (`2` items only):** `5ae113de` (`'110 acres'` vs `'110'`, F1=0.67) and `5adffb46` (epistemically faithful abstention on false-presupposition George Harrison #1 song).
- **HotpotQA `bm25` Calibration Shift (`ECE 0.225`, `Full AUROC 0.471`):** Coverage rose `0.800 -> 0.900`; 3 formatting/Unicode variants (`5ae113de '110 acres'`, `5abbb425 'Shaw.'`, `5a7c6b66 'Town‑meeting legislative body.'` with `U+2011` non-breaking hyphen) moved into the high-confidence answered set while scoring `EM=0` (`F1` improved `0.656 -> 0.691`).
- **MuSiQue `bge` (`-1` net item):** `3hop1__1` (`'Oriole Records'`) hit an indirect contradiction (`New York City` on `c1`) yielding `0` vs `1` change (`p=1.000`), while `expABC` simultaneously solved 4-hop `4hop1__6` (`'Saxony‑Anhalt'`, `all_gold=True`) which failed EM solely due to `U+2011` non-breaking hyphen.
- **No Unacceptable Regressions:** Across all 5 cells, `erag_adaptive` retains **+6.7 to +21.7 pts higher Evidence Recall**, **lower `ECE-10` on 5/5 cells**, ties or beats IRCoT on HotpotQA `MiniLM` (+10.0 pts EM) and `2Wiki BGE` (+26.7 pts EM, `90.0%` Selective EM), and lowers HotpotQA `BGE` API cost to **`$0.4450 / 1k`**.

---

## 5. Remaining Limitations & Iteration Assessment

1. **Statistical Power on Dev (`N=15..30`):** Wide 95% Wilson CIs (`±0.16–0.24`) leave all paired McNemar EM comparisons non-significant (`p = 0.125–1.000`); resolving statistical significance requires the powered Phase 9 $N=400$ benchmark.
2. **Shared Prompt Granularity & LLM Unicode Hyphens (`U+2011`):** Cannot be patched asymmetrically in E-RAG without breaking controlled parity with IRCoT (`src/llm/prompts.py` and `src/eval/metrics.py` are shared/frozen).
3. **Uncalibrated Heuristic Intra-Answer Compression (`Selective AUROC(EM)`):** Driven by `sum(sup_weights)` saturation and formatting penalties (`F1>=0.5` AUROC reaches `0.62–0.88`), suitable for Phase 9 evaluation with post-hoc calibration analysis reserved for paper reporting rather than test-set tuning.

Another micro-iteration on $N=15..30$ dev items risks overfitting isolated prompt/Unicode quirks without yielding generalizable gains. The adaptive policy in [adaptive.yaml](file:///d:/erag/configs/adaptive.yaml) and `src/adaptive/` is ready for Phase 8 freeze upon explicit approval.

---

## Final Recommendation

**READY FOR PHASE 8/9**

