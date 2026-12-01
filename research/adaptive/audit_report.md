# Phase 0 & Phase 1 Comprehensive Audit Report: E-RAG Adaptive Transition

**Date:** 2026-11-09  
**Repository:** `d:\erag`  
**Git Branch:** `master`  
**Git HEAD Commit:** `d34002812dc95b634e211f24f412c9e623693b03` (`test(epistemic): add pre-adaptive development smoke tests and harden bridge extraction`)  
**Audit Scope:** Read-only inspection of source code, configurations, test suites, hardware environment, and historical experiment artifacts.  

---

## 1. Executive Summary

This audit establishes the baseline technical and environmental reality of the repository prior to undertaking the Adaptive E-RAG redesign.

The investigation confirms that while the codebase contains a functional, well-tested experimental pipeline (141 unit and regression tests passing in 80 seconds), the historical architecture relies on **static heuristics and hard operating ceilings** (top-k=3, max_hops=2, pool_cap=12, fixed self-consistency sample counts, and lexical title novelty ranking) rather than query-conditioned dynamic allocation.

Furthermore, critical hardware and dataset realities diverge from earlier assumptions:
1. **Physical Hardware:** The machine has **8.0 GB RAM** (7.69 GB visible, ~1.44 GB free before execution), not 16 GB. Execution is strictly CPU-bound on an Intel i5-1035G1 (4 cores, 8 threads, no discrete GPU).
2. **LLM Provider:** Groq API is active and `openai/gpt-oss-20b` is verified available. However, its internal reasoning tokens count directly against `max_tokens`.
3. **Dataset Scope:** Only **HotpotQA** (Test-400, Dev-100, Debug-50) is currently integrated into the repository. **2WikiMultiHopQA** and **MuSiQue** are entirely absent from `data/` and lack adapters.
4. **Terminology Retractions:** Prior characterizations of "Sequential Probability Ratio Test (SPRT)" and "Expected Information Gain (EIG)" are formal misnomers; the actual implementations are a sample-agreement scalar heuristic and a document title novelty probe.

---

## 2. 20-Component Implementation Audit & Status Classification

Every core component has been inspected in source code and classified according to the audit rubric:

| # | Component | Primary Source Location | Status Classification | Audited Reality & Architectural Role |
|:---|:---|:---|:---|:---|
| 1 | **E-RAG Implementation** | `src/systems/erag.py` | Implemented and tested | 12-step iterative loop with Fast Path, belief graph updates, and contradiction veto. Governed by static ceilings (`max_hops=2`, `pool_cap=12`). |
| 2 | **IRCoT Implementation** | `src/systems/ircot.py` | Implemented and tested | Interleaved reasoning and retrieval comparator. Suffers from a 4.0% premature truncation defect at `max_tokens=256`. |
| 3 | **BM25Plus Retriever** | `src/retrieval/index.py:132-163` | Implemented and tested | Implemented via `rank_bm25.BM25Plus` with lowercase alphanumeric tokenization. Extremely fast (0.45 ms index build, 0.15 ms query). |
| 4 | **MiniLM Retriever** | `src/retrieval/index.py:28-130` | Implemented and tested | `sentence-transformers/all-MiniLM-L6-v2` (384d, L2 normalized) with FAISS `IndexFlatIP`. Fast and low memory footprint (111.5 MB RAM). |
| 5 | **BGE Retriever** | `src/retrieval/index.py:39-43` | Implemented and tested | `BAAI/bge-base-en-v1.5` (768d, L2 normalized). Implements the official query instruction prefix: `"Represent this sentence for searching relevant passages: "`. (426.4 MB RAM). |
| 6 | **FAISS & Embedding Config** | `src/retrieval/index.py` | Implemented and tested | Exact inner product (`faiss.IndexFlatIP`) over normalized vectors (cosine similarity equivalent). Batch size 64. |
| 7 | **NLI Cross-Encoder** | `src/epistemic/nli.py` | Implemented and tested | `cross-encoder/nli-deberta-v3-base` on CPU. Implements sliding window ($w=2$), dynamic label mapping, disk memoization (`results/nli_memo.pkl`), and subject pre-filtering. CPU inference latency is ~1.2s per unmemoized pair. |
| 8 | **Claim Decomposition** | `src/epistemic/claims.py` | Partially implemented | Prompts LLM for JSON claims with DAG dependencies. Recently augmented with a hardcoded regex bridge heuristic (`_detect_relational_bridge`). Lacks general semantic bridge premise discovery. |
| 9 | **Claim Dependency Graph** | `src/epistemic/belief_graph.py` | Implemented and tested | `BeliefGraph` enforcing acyclicity via backward-only edges ($0 \le d < \text{idx}$). Tracks `Claim` nodes with answer-critical dependency traversal. Edge types are not explicitly typed classes. |
| 10 | **Evidence Scoring & Updates** | `src/epistemic/belief_graph.py:86-105` | Implemented and tested | Logit belief update: $z = \text{logit}(c_0) + w_s \sum p_{\text{sup}} - w_c \sum p_{\text{con}}$, clamped to $[-6, +6]$, mapped via sigmoid. Weakest-link propagation in topological order. |
| 11 | **Confidence & Calibration** | `src/epistemic/confidence.py` | Implemented and tested | Majority consensus ratio and draft agreement ratio from self-consistency samples. Evaluated via ECE, Brier score, and AUROC in `src/eval/metrics.py`. |
| 12 | **Retrieval Controller** | `src/systems/erag.py:67-98` | Implemented and tested | Heuristic ranking multiplying claim gap $(1 - c.\text{eff})$ by unseen title ratio. Not an information-theoretic EIG formulation. |
| 13 | **LLM Prompts & API Wrapper** | `src/llm/client.py`, `src/llm/prompts.py` | Implemented and tested | Groq API wrapper with deterministic SQLite cache (`results/cache.sqlite`), 6-attempt exponential backoff, and per-question `Tracker`. |
| 14 | **Dataset Loaders & Preprocessing** | `scripts/make_manifests.py` | Partially implemented | Robust stratification and manifest validation for HotpotQA. Completely missing loaders and adapters for 2WikiMultiHopQA and MuSiQue. |
| 15 | **Evaluation Scripts & Metrics** | `src/eval/metrics.py`, `src/eval/stats.py` | Implemented and tested | Official HotpotQA EM, token F1, recall, ECE, Brier score, paired bootstrap CIs, McNemar exact test, and Holm-Bonferroni correction. Assumes HotpotQA supporting facts schema. |
| 16 | **Configuration Files** | `configs/*.yaml` | Implemented and tested | `base.yaml`, `final.yaml`, `erag_balanced.yaml`, `erag_cost.yaml`. Cleanly parsed and validated. |
| 17 | **Experiment Logs & Results** | `results/` | Implemented and tested | Rich historical archive covering Phase 1, Phase 2, Phase 3, Phase 4 (BM25), and Phase 5 (Four retrievers). Complete provenance sidecars in newer runs. |
| 18 | **Caching Implementation** | `src/llm/client.py`, `src/epistemic/nli.py` | Implemented and tested | Deterministic SHA-256 SQLite cache (11,766 entries) and pickle NLI cache. Verified thread-safe and namespace-isolated. |
| 19 | **Tests** | `tests/` | Implemented and tested | 19 test suites, 141 tests covering caching, metrics, graphs, NLI, fast path safety, conflict policy, and cryptographic provenance. All 141 tests pass. |
| 20 | **Manuscript & Bibliography** | `paper/` | Missing | `paper/` directory exists but contains no files. `manuscript_springer.tex` has not yet been authored. |

---

## 3. Retraction and Terminology Ledger

To ensure scientific integrity in accordance with Section 4 of the Master Plan, the following formal retractions and corrections are permanently registered:

1. **Retraction: "Expected Information Gain (EIG)"**
   - *Previous Description:* Retrieval queries are selected by calculating Expected Information Gain across epistemic graph states.
   - *Code Reality:* The scoring routine in `src/systems/erag.py:91` computes `score = (1.0 - claim.eff) * novelty`, where `novelty` is the fraction of retrieved document titles not currently in the pool.
   - *Formal Classification:* **Lexical Title-Novelty Probe Heuristic**.
2. **Retraction: "Wald's Sequential Probability Ratio Test (SPRT)"**
   - *Previous Description:* Multi-sample confidence estimation and early stopping use Wald's SPRT.
   - *Code Reality:* `src/epistemic/confidence.py` calculates sample agreement ratio $k_{\text{agree}} / k_{\text{total}}$ against a static scalar threshold. No log-likelihood ratio or Wald boundary is computed.
   - *Formal Classification:* **Static Consensus Agreement Heuristic**.
3. **Retraction: "41% Fast Path Execution Rate"**
   - *Previous Description:* 41% of questions exit at Hop 0 via Fast Path.
   - *Historical Reality:* The reported 41.0% was the **Abstention Rate (`Unknown %`)** in Table 1, not the Fast Path frequency. The actual Fast Path execution rate was 22.0% on Dev-100 and 27.75% on Test-400.
4. **Correction: "IRCoT Baseline Parity"**
   - *Previous Description:* IRCoT was executed with full fidelity matching original literature.
   - *Code Reality:* Groq `max_tokens=256` caused empty responses on 4.0% of Test-400 questions, triggering an early loop break that artificially suppressed IRCoT retrieval recall.
   - *Formal Classification:* **IRCoT-Controlled with Truncation Deficit**. Must be addressed in Phase 5.

---

## 4. Hardware, Environment, and Runtime Audit (Phase 1)

### 4.1 System Profile
- **CPU:** Intel(R) Core(TM) i5-1035G1 CPU @ 1.00GHz (4 physical cores, 8 logical processors).
- **Physical RAM:** **8.0 GB** (1x 8GB Kingston DDR4 2667 SODIMM). Visible OS memory: 7.69 GB; Free RAM: ~1.44 GB.
- **GPU:** Intel UHD Graphics (Integrated). No CUDA / discrete GPU available.
- **Storage:** D: Drive has 290.99 GB free space; C: Drive has 143.17 GB free space.
- **Operating System:** Windows 11 Home Single Language (64-bit, Build 22621).
- **Python Environment:** Python 3.14.6 in `.venv` with PyTorch 2.15.0 (CPU), Transformers 5.22.1, Sentence-Transformers 6.2.0, FAISS-CPU 1.15.1.

### 4.2 Local Model Benchmarks (Measured on Actual Hardware)

| Model | Role | Dimensions / Params | Memory Delta (WorkingSet) | Cold Load Time | Index Build (10 paras) | Query / Inference Latency |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| **BM25Plus** | Lexical Retriever | Sparse / Lucene IDF | +1.2 MB | 0.01 s | 0.45 ms | 0.15 ms |
| **MiniLM-L6-v2** | Dense Retriever | 384d / 22.7M | +111.5 MB | 2.04 s | 266.15 ms | 11.94 ms |
| **BGE-base-en-v1.5** | Dense Retriever | 768d / 109M | +426.4 MB | 2.67 s | 1,488.59 ms | 81.28 ms |
| **DeBERTa-v3-base** | NLI Cross-Encoder | 3 labels / 86M | +825.5 MB | 4.54 s | N/A | 1,190.22 ms / pair |

- **Peak Memory:** Loading all three neural models simultaneously consumes **1,866.1 MB** WorkingSet (~1.82 GB). On an 8 GB machine with 1.44 GB free physical memory, this causes minor paging. During experimental runs, only one retriever model plus the NLI model should reside in memory at any given time (peak WorkingSet: ~1.4 GB with MiniLM, ~1.7 GB with BGE).

### 4.3 LLM API Performance & Constraints
- **Provider:** Groq API.
- **Model:** `openai/gpt-oss-20b` (available and responsive).
- **Observed Round-Trip Latency:** 1,106.37 ms.
- **Reasoning Token Behavior:** Reasoning tokens count directly against `max_tokens`. Under small limits (e.g. `max_tokens <= 50`), completions are frequently truncated or return empty text.

---

## 5. Dataset Audit & Manifest Status

### 5.1 HotpotQA (Primary Benchmark)
- **Source File:** `data/raw/hotpot_dev_distractor_v1.json` (61.06 MB, SHA-256: `e3da074df24e8369009918aa5cdbdd254dadcde4c63f7569d36afd6f2268caa8`).
- **Test-400 Subset:** `data/manifests/test.jsonl` (400 items, all hard, 320 bridge, 80 comparison). SHA-256: `891fd4c16d4b9c5f2023a8f0839f5ae9025a6d6170e1a4c2d25a7ee76e692f2e`.
- **Dev-100 Subset:** `data/manifests/dev.jsonl` (100 items, all hard, 80 bridge, 20 comparison). SHA-256: `f3b64102ab02c74af51304f078232dc0886943e3e998d59cb2a54dac97217c78`.
- **Debug-50 Subset:** `data/manifests/debug.jsonl` (50 items, all hard, 36 bridge, 14 comparison). SHA-256: `e5d9a28cac7a76a8bc902da34ee77daf8db1a6ae8c2e57f1de07e977f4ade2e9`.
- **Integrity Status:** Complete disjointness verified ($\text{IDs}(\text{debug}) \cap \text{IDs}(\text{dev}) \cap \text{IDs}(\text{test}) = \emptyset$). Development and test splits are strictly separated.

### 5.2 2WikiMultiHopQA (Secondary Benchmark)
- **Status:** **Missing**. No raw data, splits, or adapter code currently exist in the repository. Must be acquired and integrated in Phase 6.

### 5.3 MuSiQue (Third Benchmark)
- **Status:** **Missing**. No raw data, splits, or adapter code currently exist in the repository. Must be acquired and integrated in Phase 6.

---

## 6. Historical Experiment Artifacts & Result Inventory

The existing experimental results are preserved in `results/` and must remain untouched:
- `results/standard_*.jsonl`, `results/ircot_*.jsonl`, `results/erag_active_*.jsonl`, `results/erag_observe_*.jsonl`: Baseline evaluations on HotpotQA.
- `results/cost_opt/`: Phase 2 parameter exploration (E-RAG-Balanced, E-RAG-Cost).
- `results/bm25/`: Phase 4 sparse retrieval benchmark.
- `results/phase5/`: Phase 5 four-retriever matrix (BGE, E5, MiniLM, BM25).
- `results/cache.sqlite`: 11,766 cached Groq completions (critical asset for reproducible latency and cost baselines).
- `results/nli_memo.pkl`: DeBERTa-v3 cross-encoder memoization table (1.38 MB).

---

## 7. Configuration Hashes & Provenance

Current configuration hashes computed via deterministic SHA-256 (`src/provenance.py`):
- `configs/base.yaml`: `3abf733a670ae691e76bff6711d9093e5bb89f566c5141956441696f6ad4edc3`
- `configs/final.yaml`: `86deaf82c0a94b2ead844567edaf7e1d04c569aa0ce30384204174553306c6d6`
- `configs/erag_balanced.yaml`: `ac3c6bcd523480d7fe9fa4cf1a0b81850ff33edb9cb8dcd01d93506bb39661bb`
- `configs/erag_cost.yaml`: `875200a344f7863769a2e0c2618ce7c36dca36826161731b17292acb87217aff`

---

## 8. Critical Risks and Unresolved Questions

1. **Memory Ceiling on 8 GB RAM:**
   - Loading dense retrievers and DeBERTa simultaneously leaves limited RAM headroom (~1.4 GB free). If batch sizes or pool sizes grow excessively, Windows memory thrashing will severely degrade CPU performance.
   - *Mitigation:* Ensure single-retriever loading, keep embedding batch size at 32-64, and maintain strict memory garbage collection between evaluation batches.
2. **NLI Cross-Encoder CPU Latency:**
   - Measuring unmemoized DeBERTa-v3 on CPU shows ~1.2s per claim-passage pair. For new datasets (2WikiMultiHopQA and MuSiQue) where memoization does not exist, running 400 questions with 5 claims across 10 passages could take 50+ hours of continuous CPU compute if unconstrained.
   - *Mitigation:* The adaptive policy must selectively verify only answer-critical and high-uncertainty claims, skipping low-value pairs.
3. **Groq Reasoning Token Truncation:**
   - `openai/gpt-oss-20b` generates variable-length internal reasoning chains that consume generation token limits. In IRCoT, `max_tokens=256` resulted in empty step text.
   - *Mitigation:* Increase IRCoT per-step `max_tokens` (e.g. to 512 or 768) and implement robust retry/fallback handling for empty step outputs.
4. **Generalization Beyond HotpotQA:**
   - HotpotQA distractors are provided per question (10 paragraphs). In 2WikiMultiHopQA and MuSiQue, the corpus structure and evidence formats differ substantially. Adapters must normalize these without leaking gold supporting facts.

---

## 9. Recommended Implementation Sequence

Following approval of Gates 0 & 1, execution will proceed as specified in the Master Plan:

1. **Phase 2 (Architecture Design):** Specify modular designs for `QueryAnalyzer`, dynamic `BeliefGraph` with typed edges, `AdaptiveRetrievalController`, and centralized `BudgetManager`.
2. **Phase 3 (Adaptive Reasoning):** Implement dynamic top-k, uncertainty-driven retrieval depth, adaptive self-consistency stop rules, and selective NLI verification.
3. **Phase 4 (Adaptive Budget Manager):** Implement the resource accounting and dynamic cost-benefit stopping engine with configurable emergency safety ceilings.
4. **Phase 5 (IRCoT Baseline Audit & Remediation):** Rectify the token truncation bug and benchmark IRCoT under identical corpus and retriever conditions.
5. **Phase 6 (Dataset Integration):** Ingest 2WikiMultiHopQA and MuSiQue, create `research/datasets/manifest.json`, and build format-preserving dataset adapters.
6. **Phase 7 (Development Validation):** Validate all six primary configurations (E-RAG Adaptive & IRCoT across BM25, MiniLM, BGE) on development subsets.
7. **Phase 8-10 (Freeze, Final Benchmarks & Reproducibility):** Execute the final frozen benchmarks across all three datasets and generate metrics, bootstrap statistics, and reproducibility packages.

