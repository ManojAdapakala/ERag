# Phase 8 — Code & Configuration Freeze Declaration

**Date:** 2026-11-13  
**Status:** FROZEN — ZERO MODIFICATIONS PERMITTED  
**Manifest:** `research/freeze/freeze_manifest.json`  
**Git Base Commit:** `d34002812dc95b634e211f24f412c9e623693b03`  
**Total Frozen Files:** 46 files (all `src/adaptive/*.py`, `tests/test_*.py`, `data/manifests/`, `configs/adaptive.yaml`, and benchmark drivers)

---

## 1. Scope and Authority of the Freeze

Following user authorization to proceed to Phase 8 and Phase 9 (`proceed'`), this document establishes the binding **Code & Configuration Freeze** for all subsequent test-set evaluations across:
1. **HotpotQA Distractor** ($N=400$ Test Split)
2. **2WikiMultiHopQA** ($N=400$ Disjoint Test Split)
3. **MuSiQue** ($N=400$ Disjoint Test Split)

Across both systems:
- **`erag_adaptive`** (Adaptive Epistemic Retrieval-Augmented Generation)
- **`ircot_controlled`** (Controlled Interleaved Retrieval CoT baseline with $F\text{-}07$ remediation)

Across all three retrievers:
- **`bm25`** (BM25Plus lexical baseline)
- **`minilm`** (`all-MiniLM-L6-v2` dense retriever)
- **`bge`** (`bge-base-en-v1.5` dense retriever)

**STRICT RULE:**  
No code modifications in `src/adaptive/`, no prompt modifications, no scoring modifications, and no hyperparameter alterations in `configs/adaptive.yaml` are permitted during Phase 9. Any unintended modification invalidates the test run and must be caught by pre-flight checksum verification.

---

## 2. Frozen Hyperparameter Specification

The exact configuration frozen from `configs/adaptive.yaml` is as follows:

```yaml
model:
  provider: groq
  name: openai/gpt-oss-20b
  reasoning_effort: low
  max_tokens: 1024
  prompt_price_per_m_usd: 0.15
  completion_price_per_m_usd: 0.60

retrieval:
  method: bm25        # independently parameterized per benchmark cell (bm25, minilm, bge)
  setting: distractor # distractor setting with full per-question corpus isolation

nli:
  model: cross-encoder/nli-deberta-v3-base
  window: 2
  batch: 16
  theta_s: 0.50
  theta_c: 0.50
  verification_mode: safe

epistemic:
  w_s: 1.8
  w_c: 2.5
  clip: 6.0
  propagate: true
  theta_fast: 0.80
  theta_gap: 0.60
  theta_abs: 0.40
  theta_contradiction: 0.80

adaptive_budget:
  min_utility_ratio: 0.15
  min_epistemic_gain: 0.03
  reallocation_confidence_band_low: 0.35
  reallocation_confidence_band_high: 0.80
  cpu_nli_pair_cost_weight: 0.02

  emergency_ceilings:
    max_llm_calls: 12
    max_total_tokens: 16384
    max_api_cost_usd: 0.05
    max_retrieval_ops: 6
    max_reasoning_hops: 4
    max_pool_size: 15
    max_nli_ops: 40
    max_sc_samples: 5
    max_claims: 5
    max_wall_clock_s: 45.0

ircot:
  label: ircot_controlled
  k: 3
  max_steps: 4
  pool_cap: 12
  step_max_tokens: 768     # F-07 remediation against gpt-oss-20b reasoning truncation
  answer_max_tokens: 1024
  empty_step_retries: 1
  temperature: 0.0
```

---

## 3. Prior-Development Disclosure

In adherence to strict research integrity standards:
- **HotpotQA Test-400 (`data/manifests/test.jsonl`):** Explicitly disclosed as having been evaluated in historical Phases 1–5 before this adaptive refactoring. It serves as an established continuity baseline.
- **2WikiMultiHopQA Test-400 (`data/manifests/2wikimultihopqa/test.jsonl`):** Generated from raw dev data via seed 13 stratified splitting into 100 dev / 400 test. The test split has never been evaluated or inspected.
- **MuSiQue Test-400 (`data/manifests/musique/test.jsonl`):** Generated from raw dev data via seed 13 stratified splitting into 100 dev / 400 test. The test split has never been evaluated or inspected.

---

## 4. Verification Checksum Command

To verify that the working tree remains 100% compliant with the freeze manifest at any time:
```powershell
.\.venv\Scripts\python.exe scripts/verify_freeze.py
```

Signed and frozen:  
*Antigravity AI / E-RAG Lead Research Team*

