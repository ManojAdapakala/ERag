# Phase 7 Critical Error Analysis & Root Causes

**Date:** 2026-11-11  
**Evaluation Basis:** Development splits only (`hotpotqa/dev` $N=30$ × 3 retrievers; `2wikimultihopqa/dev` $N=15$ × `bge`; `musique/dev` $N=15$ × `bge`) comparing `erag_adaptive` (`dev_phase7_v7` / `dev_phase7_cross_v4`) against `ircot_controlled` and baseline (`dev_phase7_v6` / `dev_phase7_cross_v3`). Case-by-case table: [phase7_error_analysis.csv](file:///d:/erag/research/adaptive/phase7_error_analysis.csv).

---

## 1. The Evidence-to-Answer Gap: Quantifying the Disconnect

Across all 5 development cells ($120$ `erag_adaptive` evaluations total), `erag_adaptive` consistently achieves higher **Evidence Recall** (`0.850–1.000` vs `0.650–0.817` for `ircot_controlled`) and higher **All-Gold Recall** (`0.667–1.000` vs `0.400–0.667`). Yet before Phase 7 remediation (`v6` / `cross_v3`), raw EM trailed `ircot_controlled` on HotpotQA and MuSiQue because **pre-verification `draft_answer` EM (`0.533–0.633`) was systematically degraded by `10.0` to `26.7` percentage points** during NLI verification and abstention gating:

| Cell | N | `IRCoT` EM | `ERAG Draft` EM (100% cov) | `ERAG Final` EM (`v6/v3`) | `ERAG Final` EM (`v7/v4`) | Net Draft-to-Final EM Loss (`v7/v4`) |
|---|---|---|---|---|---|---|
| HotpotQA `bge` | 30 | 0.6333 | 0.6333 (`v7`) | 0.5000 | 0.4667 | `-0.1667` (`-5` items) |
| HotpotQA `bm25` | 30 | 0.6333 | 0.6333 (`v7`) | 0.4667 | 0.5333 | `-0.1000` (`-3` items) |
| HotpotQA `minilm` | 30 | 0.4667 | 0.6667 (`v7`) | 0.4000 | **0.5000** | `-0.1667` (`-5` items) |
| 2WikiMultiHopQA `bge` | 15 | 0.3333 | 0.6000 (`v7`) | 0.3333 | **0.3333** | `-0.2667` (`-4` items) |
| MuSiQue `bge` | 15 | 0.4000 | 0.4667 (`v7`) | 0.3333 | **0.4000** | `-0.0667` (`-1` item) |

Key insight: E-RAG's retrieval + LLM answering layer (`draft_answer`) **matches or outperforms `ircot_controlled` on every single cell** (`0.467–0.667` vs `0.333–0.633`). The evidence-to-answer gap originates inside the **post-draft verification, NLI premise matching, and answer-formatting stages**.

---

## 2. Failure Taxonomy Across 64 Non-EM Cases (`v7` / `cross_v4`)

All 64 non-EM instances out of 120 post-fix evaluations are cataloged in [phase7_error_analysis.csv](file:///d:/erag/research/adaptive/phase7_error_analysis.csv):

| Failure Category | HotpotQA BGE (16) | HotpotQA BM25 (14) | HotpotQA MiniLM (15) | 2Wiki BGE (10) | MuSiQue BGE (9) | Total (64) | Share |
|---|---|---|---|---|---|---|---|
| `format_or_granularity_mismatch` | 6 | 6 | 5 | 1 | 5 | **23** | **35.9%** |
| `over_abstention_false_contradiction` | 3 | 1 | 3 | 2 | 1 | **10** | **15.6%** |
| `over_abstention_unverified_premise` | 2 | 2 | 2 | 2 | 0 | **8** | **12.5%** |
| `abstention_partial_or_wrong_draft` | 2 | 2 | 2 | 2 | 1 | **9** | **14.1%** |
| `retrieval_gap_wrong_answer` | 1 | 1 | 2 | 0 | 0 | **4** | **6.3%** |
| `synthesis_or_claim_mismatch` | 0 | 1 | 1 | 1 | 0 | **3** | **4.7%** |
| `retrieval_and_draft_unknown` | 2 | 0 | 0 | 0 | 1 | **3** | **4.7%** |
| `gold_retrieved_llm_draft_unknown` | 0 | 1 | 0 | 2 | 0 | **3** | **4.7%** |
| `justified_abstention_incomplete_evidence` | 0 | 0 | 0 | 0 | 1 | **1** | **1.6%** |

---

## 3. Root-Cause Findings with Representative Evidence

### 3.1 Answer Granularity & Unicode Formatting (`35.9%` of all non-EM cases)
Many verified, high-confidence predictions are penalized `EM = 0.0` despite `F1 = 0.40–0.80` because shared `answer_messages` produces slightly longer or normalized-variant forms:
- HotpotQA `5ae113de`: predicted `'110 acres'` vs gold `'110'` (`F1 = 0.67`).
- HotpotQA `5ae07b01`: predicted `'Thomas Mann'` vs gold `'Paul Thomas Mann'` (`F1 = 0.80`).
- HotpotQA `5a734acf`: predicted `'Shirley Manson is younger.'` vs gold `'Shirley Ann Manson'` (`F1 = 0.57`).
- HotpotQA `5a865bbf`: predicted `'Ghostbusters (2016)'` vs gold `'Ghostbusters: Answer the Call'` (`F1 = 0.40`).
- 2Wiki `6402ff7a`: `openai/gpt-oss-20b` emitted Unicode non-breaking hyphen `U+2011` (`'Kuei‑Mei, a Woman'` vs ASCII `'Kuei-Mei, A Woman'`, `F1 = 0.50`).
- MuSiQue `5/9` failures (`[1], [2], [7], [8]`): `'Mississippi River'` vs `'the Mississippi River Delta'` (`F1=0.80`), `'Season 3.'` vs `'season three'`, `'1941'` vs `'June 1941'` (`F1=0.67`).
Note: Historical `normalize_answer` and shared `answer_messages` must remain invariant across both `erag_adaptive` and `ircot_controlled` to preserve strict experimental parity.

### 3.2 Structural Claim-Decomposition Failures (Diagnosed & Fixed in `v7/cross_v4`)
Inspection of `v6`/`cross_v3` traces uncovered three major decomposition bugs that distorted belief graphs:
1. **Silent Entity-Swapping (`HotpotQA 5abbd12b`):** For draft `'Baltimore County'`, the decomposer emitted `c2 = "Cromwell station is located in Anne Arundel County, Maryland."`, verified `Anne Arundel County` against retrieved passages (`conf=0.971`), and returned the contradicting wrong draft `'Baltimore County'`. Fixed via `ADAPTIVE_CLAIM_SYSTEM` and programmatic `swapped_entity` detection in [engine.py](file:///d:/erag/src/adaptive/engine.py).
2. **Negated Answer Claims (`MuSiQue 2hop` Grace/Sam Elliott):** With hallucinated draft `'Sue Lyon'`, the decomposer generated `c0 = "Sue Lyon is not the wife..."`, which irrelevant passages trivially entailed (`conf=0.935`), passing as `"sufficient_evidence_verified"`. Fixed by `has_unintended_neg` enforcement in `_decompose_claims`.
3. **Orphaned Ancestor Premises (`HotpotQA 5ae113de`, `MuSiQue [2],[7]`):** Multi-claim decompositions with `"depends_on": []` left `c0` (`unverified`) outside `answer_critical_claims()`, masking missing bridge support (`conf = 0.86`). Fixed by universal ancestor linking in `_populate_graph`.

### 3.3 NLI Negation Leakage & Multi-Token Entity Conflation (Partially Resolved)
In `v6`/`cross_v3`, global passage regex `EXPLICIT_NEG_PATTERN` matched unrelated background sentences (e.g., `"These appellations are not used in the Book of Mormon"` in `Alma the Younger`, `"1977 New York Jets did not make playoffs"`), and `count_matched_entities` stripped 2-character numbers (`"10"` in `"10 Hudson Yards"`), causing `"500 West 30th Street ... Hudson Yards"` to refute `"10 Hudson Yards was completed in 2016"`. Sentence-local negation checking and numeric-token preservation resolved these in `v7`/`cross_v4`, lifting HotpotQA `bm25` (+6.7 pts EM), HotpotQA `minilm` (+10.0 pts EM), and MuSiQue `bge` (+6.7 pts EM).

Residual over-abstention (`18/120 = 15.0%`) stems from genuine NLI/entity-alias limits on Wikipedia prose:
- Entity aliasing: `When You Were Mine` (`"written by Prince"`) vs claim `"Prince Rogers Nelson"` (`2Wiki d68e71f8`, NLI `CON=1.000`).
- Implicit encyclopedic bridge gaps: MuSiQue `Jokshan` (`2hop__84`) states Abraham settled his sons without literally containing `"father"` or `"son"`, leaving `c0` (`"Jokshan's father is Abraham"`) unverified under literal NLI (`F1` recovered in `v7` only when lexical overlap / hop expansion provided context, while implicit world-knowledge omissions remain a structural NLI boundary).

---

## 4. MuSiQue Compositional Reasoning Analysis ($N=15$, `BGE`)

Comparing `cross_v4` (`v7` fixes) to `cross_v3` on MuSiQue (`N=15`, `bge`):
- **Evidence Recall & Completeness:** `0.8056 -> 0.8500` (`IRCoT`: `0.6500`), `All-Gold Recall = 0.6667` (`IRCoT`: `0.4000`). Novel-passage probing across `13/15` multi-hop expansions recovered missing intermediate passages in `6/13` cases (`29.2%` of hops added gold titles).
- **EM & F1 Recovery:** `EM` rose `0.3333 -> 0.4000` (tying `IRCoT` `0.4000`) and `F1` rose `0.4898 -> 0.5892` (exceeding `IRCoT` `0.5495`).
- **Remaining MuSiQue Bottlenecks ($9$ non-EM cases):**
  - `5 / 9` (`55.6%`) are `format_or_granularity_mismatch` (`F1 >= 0.40`: `'Mississippi River'` vs `'the Mississippi River Delta'`, `'1941'` vs `'June 1941'`, `'Season 3.'` vs `'season three'`, verbose sentence `'They were expelled by the Soviet Union after the war...'` vs `'expelled by the Soviet Union'`).
  - `2 / 9` are incomplete 3–4-hop evidence (`[4]` `Tucson Raceway Park`, `[13]` `Saxony-Anhalt`) where abstention was epistemically justified.
  - `1 / 9` (`2hop__73` `Lucy Mack Smith`) was residual `over_abstention_false_contradiction`.
  - `1 / 9` (`4hop1__5` `Sebastian Cabot`) had incomplete 4-hop evidence (`rec=0.75`) plus `John Cabot` (`Venetian` vs `Italian`) ambiguity.

