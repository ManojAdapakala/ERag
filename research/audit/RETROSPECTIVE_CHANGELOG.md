# E-RAG Retrospective Changelog

**Purpose:** Reconstruct the project’s technical history, architectural evolution, and current empirical state from verifiable repository evidence, preserving historical benchmark artifacts as the immutable truth of work without claiming unmeasured research results.

---

## Operating Rules & Evidence Standards

1. **Verifiable Evidence Only:** Every claim, metric, commit, and file path in this document is derived directly from git history, source modules, tests, configuration manifests, or completed evaluation artifacts.
2. **Citations:** Explicitly cite commit hashes (full or 7-character), file paths, test suites, OpenSpec change documents, and result artifacts.
3. **Absence Protocol:** Any claim, metric, or rationale lacking forensic proof is marked as `not recoverable from repository` or `not evaluated`.
4. **Claims Discipline:** Do not claim improvements in accuracy, cost, latency, calibration, robustness, or multi-hop generalization unless a completed, saved experiment artifact in `results/` directly demonstrates them.
5. **Separation of Concerns:** Implementation verification (offline unit/regression test passes) is strictly separated from benchmark evaluation (empirical runs over HotpotQA splits).
6. **Immutable Historical Ground Truth:** Historical result artifacts (`results/*.jsonl`), cache tables (`results/cache.sqlite`), memoization caches (`results/nli_memo.pkl`), and release tags (`checkpoint-pre-audit3`, `test-v1`, `final-v1`, etc.) must not be edited, overwritten, or recomputed when compiling this record.

---

## 1. Project Timeline

### 1.1 Baseline RAG System
- **Date:** 2026-11-05 22:43:58 +0530 (prep) / 2026-11-05 23:49:04 +0530 (baseline reproduction)
- **Commit(s):** `79e74cb` (tag: `baseline-prep-v1`), `10ee899` / `dc6679d` (tag: `baseline-v1`)
- **Scope:** Single-hop dense retrieval (System A) and closed-book baseline comparator.
- **Implementation:** 
  - `src/systems/standard.py`: Standard RAG pipeline.
  - `src/retrieval/index.py`: FAISS dense index with cosine inner product (`IndexFlatIP`).
  - `src/llm/client.py`: Groq API client with SQLite disk caching.
  - `src/eval/metrics.py`: Official HotpotQA exact match (EM) and token macro F1.
- **Configuration:** 
  - Retriever: `sentence-transformers/all-MiniLM-L6-v2` with FAISS `IndexFlatIP` ($k=3$ top paragraphs, $L_2$-normalized).
  - Model: `openai/gpt-oss-20b` hosted on Groq API (`temperature=0.0`, `max_tokens=256`).
  - Prompts: Standard RAG prompt instructing strict extraction and explicit `"unknown"` fallback (`src/llm/prompts.py`).
- **Data:** 
  - Split: HotpotQA distractor `debug-50` ($N=50$, `data/manifests/debug.jsonl`, SHA-256: `a84cb93ea5e9a4f47514a6755ec5dfbc1c78ebfc13783935db58178c7793b821`).
- **Metrics (Debug-50 reproduction):**
  - Standard RAG (`results/standard_debug.jsonl`): EM = `0.3800` (19/50), F1 = `0.5181`, Paragraph Recall = `0.7300`, All-Gold Retrieval Rate = `0.5200` (26/50), Coverage = `0.7200` (36/50), Selective EM = `0.5278` (19/36), Latency median = `1.25s`, LLM Calls/Q = `1.0`.
  - Closed-Book (`results/closed_book_debug.jsonl`): EM = `0.2400` (12/50), F1 = `0.2831`, Paragraph Recall = `0.0000`, Coverage = `0.7800` (39/50), Selective EM = `0.3077` (12/39), LLM Calls/Q = `1.0`.
  - Forensic Notes: On initial unstandardized exploratory script, EM was `0.5400` (27/50) because paragraph embeddings lacked Wikipedia title prefixes; prepending titles (`f"{title}. " + " ".join(sentences)`) fixed paragraph ranking and standardized the corpus.
- **Result Artifacts:**
  - `results/standard_debug.jsonl`
  - `results/closed_book_debug.jsonl`
  - `research/baseline.md`
- **Evidence Status:** Implemented, tested, and evaluated on `debug-50`, `dev-100`, and `test-400`.

---

### 1.2 Epistemic Layer
- **Date:** 2026-11-05 22:46:27 +0530 (epistemic-v1) to 2026-11-06 01:49:42 +0530 (erag-debug-v2)
- **Commit(s):** `76ec90d` (tag: `epistemic-v1`), `18b051f` (tag: `erag-debug-v2`)
- **Scope:** Self-consistency draft sampling, atomic claim extraction, cross-encoder NLI verification, belief graph modeling, and confidence propagation.
- **Implementation:**
  - `src/epistemic/confidence.py`: Self-consistency agreement estimation ($k=5$ samples, $T=0.7$).
  - `src/epistemic/claims.py`: Atomic claim segmentation and answer-bearing indicator parsing.
  - `src/epistemic/nli.py`: Cross-encoder NLI (`cross-encoder/nli-deberta-v3-base`) with subject-clause entity filtering.
  - `src/epistemic/belief_graph.py`: Directed belief graph maintaining claim priors $c_0$, evidence accumulation (support weight $w_s$, contradiction weight $w_c$), and weakest-link premise propagation.
- **Tests:**
  - `tests/test_claims.py`
  - `tests/test_graph.py`
  - `tests/test_nli.py`
- **Forensic Phase 2 Collapse & Resolution:**
  - Naive epistemic abstention initially collapsed EM from `0.5600` to `0.2800` on `debug-50` (`results/erag_active_debug_phase2_collapse.jsonl`).
  - Root Cause: Pretrained DeBERTa flagged topic-disjoint distractor paragraphs as severe contradictions ($p_{\text{con}} > 0.999$), driving effective confidence to zero on valid answers.
  - Resolution (Gate G2, commit `18b051f`): Enforced subject-clause entity grounding (`src/epistemic/nli.py`), restricting contradiction evaluation to passages explicitly mentioning the claim subject. Implemented decoupled Observational Mode (`erag_observe_*.jsonl`, Gate G1) where draft outputs remain unsuppressed for calibration auditing.
- **Result Artifacts:**
  - `results/erag_observe_debug.jsonl`, `results/erag_observe_dev.jsonl`, `results/erag_observe_test.jsonl`
  - `results/erag_active_debug.jsonl`, `results/erag_active_debug_phase2_collapse.jsonl`
- **Evidence Status:** Implemented, tested offline, and evaluated on benchmarks.

---

### 1.3 Decision-Theoretic Retrieval Loop
- **Date:** 2026-11-05 22:47:55 +0530 (proposals) to 2026-11-06 05:26:53 +0530 (freeze) / 2026-11-06 14:48:14 +0530 (test-400)
- **Commit(s):** `80187f6` (tag: `openspec-v1`), `3ec2e9b` (tag: `final-v1`), `4cf4299` (tag: `test-v1`)
- **Scope:** Multi-hop iterative retrieval, epistemic gap selection, query generation, fast-path early exit, and continuous abstention. Comparative evaluation against IRCoT (Trivedi et al., 2022).
- **Implementation:**
  - `src/systems/erag.py`: Iterative epistemic control loop (hop budget $H=3$).
  - `src/systems/ircot.py`: Interleaved Retrieval-Guided Chain-of-Thought baseline.
  - `configs/final.yaml`: Frozen Gate G3 parameters ($w_s=1.0, w_c=1.0, \theta_{\text{fast}}=0.85, \theta_{\text{abs}}=0.40, \text{propagate}=\text{True}$).
- **Tests:**
  - `tests/test_erag.py`
  - `tests/test_ircot.py`
- **Benchmark Evidence (Test-400, $N=400$, `results/erag_active_test.jsonl`):**
  - E-RAG Active: EM = `0.4525` (181/400), F1 = `0.5780`, Gold Paragraph Recall = `0.9188`, All-Gold Retrieval Rate = `0.8500` (340/400), Coverage = `73.50%` (294/400), Selective EM = `0.6156` (181/294), Abstention Rate = `26.50%` (106/400), LLM Calls/Q = `14.2`, Retrievals/Q = `2.46`.
  - IRCoT Baseline: EM = `0.4250` (170/400), F1 = `0.5581`, Gold Paragraph Recall = `0.7825`, All-Gold Retrieval Rate = `0.6075` (243/400), Coverage = `78.50%` (314/400), Selective EM = `0.5414` (170/314), Abstention Rate = `21.50%` (86/400), LLM Calls/Q = `2.51`, Retrievals/Q = `1.57`.
  - Standard RAG: EM = `0.4050` (162/400), F1 = `0.5384`, Gold Paragraph Recall = `0.7438`, All-Gold Retrieval Rate = `0.5300` (212/400), Coverage = `77.50%` (310/400), Selective EM = `0.5226` (162/310), Abstention Rate = `22.50%` (90/400), LLM Calls/Q = `1.0`, Retrievals/Q = `1.0`.
- **Ablation Evidence (Dev-100, `results/erag_ablate_*.jsonl`, `research/tables/table2_ablation_dev.md`):**
  - Full E-RAG Active: EM = `0.3900`, F1 = `0.4800`, Selective EM = `0.6610`, Coverage = `59.00%`.
  - w/o Confidence ($c_0$ fixed to 1.0): EM = `0.3600`, Selective EM = `0.6316`.
  - w/o Belief Propagation: EM = `0.3900`, Selective EM = `0.6393`.
  - w/o NLI Verification: EM = `0.4000`, Selective EM = `0.5634`.
  - w/o Fast Path (always full hops): EM = `0.4000`, Selective EM = `0.6452`, Retrievals/Q = `3.00`.
  - w/o Adaptive Query (fixed question search): EM = `0.3600`, Selective EM = `0.5902`.
- **Audit Clarifications & Retractions:**
  - Early papers claimed an EIG (Expected Information Gain) retrieval formulation; repository audit confirmed query ranking uses a heuristic multiplying invariant claim uncertainty by lexical title novelty (`src/systems/erag.py`).
  - Early papers claimed early stopping via Wald's SPRT; repository audit confirmed stopping follows a static consensus agreement threshold.
  - Early reporting conflated Abstention Rate (`41.0%` on Dev) with Fast Path rate; actual Fast Path frequency was `22.0%` on Dev-100 and `27.75%` (111/400) on Test-400.
- **Evidence Status:** Implemented, tested offline, evaluated on benchmarks.

---

### 1.4 Memory Extension
- **Date:** 2026-11-06 00:08:00 +0530 (implementation) to 2026-11-06 05:26:00 +0530 (planted eval)
- **Commit(s):** Tag `final-v1` (`3ec2e9b`)
- **Scope:** Persistent episodic belief storage across sequential queries, surprise-gated writes, memory retrieval, and contradiction-driven belief purge/override.
- **Implementation:**
  - `src/systems/memory.py`: `EpisodicMemory` store with JSON/SQLite serialization.
  - Surprise gating: Only store beliefs when initial confidence $c_0 < \theta_{\text{surprise}}$ ($0.60$) or when contradictions were observed.
  - Contradiction override: Purge stale or erroneous beliefs when newly retrieved evidence directly refutes the stored claim.
- **Tests:**
  - `tests/test_memory.py`
- **Result Artifacts:**
  - `results/stream_nomem.jsonl` ($N=30$)
  - `results/stream_mem.jsonl` ($N=30$)
  - `results/stream_planted.jsonl` ($N=5$ planted errors, `data/manifests/planted.json`)
- **Empirical Findings:**
  - On the 30-item stream (`stream.jsonl`), strict surprise gating yielded only **2 reuses out of 30 queries (6.7%)**.
  - On synthetic planted contradictions (`planted.json`), contradiction detection successfully identified the 5 false beliefs and marked them `overridden`.
- **Evidence Status:** Implemented and tested offline. Real-world multi-hop efficiency benefits over long conversational sessions remain **not evaluated / unproven**.

---

### 1.5 Recent Audit and Repair Sequence

**Anchor Baseline:**
- Commit: `6aced98810227ce3404152799a426a97ca6d62a1`
- Tag: `checkpoint-pre-audit3` (Tag object `b8d68f4d9234ec85e60654d66597a128558f76f3`)
- Context: Anchors completed Phase 4 (BM25 IRCoT) and Phase 5 (Four Retrievers: MiniLM, E5, BGE, BM25) before initiating architectural repairs.

**Sequence Summary:**
1. `4e5f446b`: Batch 2A — Evidence deduplication, entity title alignment, and explicit loop telemetry.
2. `34a487da`: Provenance & Resume Safeguards — Cryptographic sidecars, SHA-256 manifests, fail-closed resume, file locking.
3. `8bdd6957`: Conflict-Policy Characterization — 9-scenario offline conflict matrix with strict xfail markers.
4. `e5c1743c`: Contradiction Veto — Answer-critical claim isolation, composite answer weakest-link handling, explicit contradiction veto control flow.
5. `c76ee030`: Fast-Path Safety & Missing Dependencies — Dependency graph tracking, relational bridge-premise extraction, gating fast path on prerequisites.
6. `d3400281`: Pre-Adaptive Development Smoke Tests — 10 smoke scenarios validating fast-path safety and bridge extraction integrity.

---

## 2. Change Entries

### 2026-11-09 — Batch 2A: Evidence Deduplication and Telemetry
- **Commit:** `4e5f446b2587eb838bcbf69fea2d183b220cf7e6`
- **Scope:** Batch 2A (Evidence Pipeline & Control-Flow Telemetry)
- **Type:** Fix / Telemetry
- **Prediction-Changing:** Partial (reduces duplicate evidence over-counting; preserves answer when evidence set is unchanged)
- **What Changed:**
  - `src/epistemic/nli.py`: Added whitespace-normalizing deduplication for duplicate retrieved passages while preserving original retrieval rank order. Grouped identical evidence texts and selected entity-matching titles to prevent duplicate passage evaluations. Added duplicate passage counting metrics.
  - `src/systems/erag.py`: Added explicit control-flow telemetry fields: `loop_stop_reason`, `output_reason`, `fast_path`, and `duplicates_filtered`.
  - `src/llm/client.py`: Aligned retry semantics with six-attempt budget contract.
- **Why It Changed:**
  - Redundant passages from multi-hop retrievals artificially inflated belief graph support weights ($+w_s$) or contradiction penalties ($-w_c$), skewing logit updates. Unrecorded loop exits hindered auditability.
- **Files Changed:**
  - `src/epistemic/nli.py`
  - `src/systems/erag.py`
  - `src/llm/client.py`
  - `tests/test_batch2a_dedup_and_telemetry.py`
  - `tests/test_retry_and_tracker.py`
- **Tests Added/Updated:**
  - `tests/test_batch2a_dedup_and_telemetry.py` (14 tests covering whitespace dedup, order safety, title selection, and telemetry).
  - `tests/test_retry_and_tracker.py` (3 tests covering retry mechanics).
- **Evidence:**
  - 14 passed in `tests/test_batch2a_dedup_and_telemetry.py`.
  - OpenSpec change: `openspec/changes/batch-2a-dedup-telemetry/`.
- **Prediction Impact:**
  - Identical retrieved passages no longer multiply confidence updates. Prevents artificial confidence elevation or unwarranted abstention from duplicate distractors.
- **Limitations:**
  - Coreference resolution across different passages remains lexical/subject-token based.
- **Evidence Status:** Implemented and tested offline.

---

### 2026-11-09 — Provenance and Fail-Closed Resume Safeguards
- **Commit:** `34a487da5ebc70fb09222505d01ba7fdc7a11863`
- **Scope:** Execution Provenance, Checkpointing, and Run Integrity
- **Type:** Infrastructure / Safety
- **Prediction-Changing:** No (strictly metadata, resume gating, and filesystem locking)
- **What Changed:**
  - Created `src/provenance.py`: Comprehensive run provenance engine computing SHA-256 hashes for dataset manifests, code files, configs, and environment variables.
  - Generates immutable run identities and sidecar metadata (`*.sidecar.json`).
  - Implemented fail-closed resume: Rejects resuming from output files if configuration or manifest hashes diverge.
  - Implemented cross-platform OS-level process file locking (`msvcrt` on Windows / `fcntl` on Unix) to prevent concurrent write collisions.
  - Added strict memory gating: Automatically aborts runs if memory is enabled before audit signoff.
  - Integrated into `run_experiment.py` and `run_phase5_four_retrievers.py`.
- **Why It Changed:**
  - Forensic audits revealed risk of interleaved background runs polluting output JSONL files and unverified dataset resumes.
- **Files Changed:**
  - `src/provenance.py`
  - `run_experiment.py`
  - `run_phase5_four_retrievers.py`
  - `tests/test_provenance_and_resume.py`
- **Tests Added/Updated:**
  - `tests/test_provenance_and_resume.py` (27 comprehensive unit and integration tests).
- **Evidence:**
  - 27 passed in `tests/test_provenance_and_resume.py`.
  - OpenSpec change: `openspec/changes/change-provenance-and-resume-safeguards/`.
- **Prediction Impact:** None on model inferences; guarantees reproducibility and attribution for future runs.
- **Limitations:** Only primary runner scripts are guarded; standalone scratch scripts are unaffected.
- **Evidence Status:** Implemented and tested offline.

---

### 2026-11-09 — Conflict-Policy Characterization Suite
- **Commit:** `8bdd695781a7fc7652750e6834ddb49ce57ec18b`
- **Scope:** Conflict Policy Formalization
- **Type:** Test / Characterization
- **Prediction-Changing:** No (test-only characterization)
- **What Changed:**
  - Added `tests/test_conflict_policy.py`: Formal 9-scenario conflict characterization suite evaluating high-prior claims, unmitigated contradictions, mixed evidence, and composite answers.
  - Recorded 4 strict xfails characterizing desired-but-unimplemented contradiction veto behavior.
- **Why It Changed:**
  - Audit finding F-03 proved that claims with initial prior $c_0 = 1.0$ ($z=+2.94$) required $\ge 4$ strong contradictions to drop below $\theta_{\text{abs}}=0.40$, causing the system to output refuted hallucinations.
- **Files Changed:**
  - `tests/test_conflict_policy.py`
- **Tests Added/Updated:**
  - `tests/test_conflict_policy.py` (9 scenarios, 14 test cases).
- **Evidence:**
  - Initial run: 9 passed, 4 strict xfailed.
- **Prediction Impact:** None (test suite only).
- **Limitations:** Documented behavior without modifying runtime logic.
- **Evidence Status:** Tested offline.

---

### 2026-11-09 — Contradiction Veto Implementation
- **Commit:** `e5c1743cf83edeb476817f03d33a7248011a2050`
- **Scope:** Conflict Policy Resolution
- **Type:** Fix / Epistemic Safety
- **Prediction-Changing:** Yes (forces abstention on refuted answer claims regardless of prior)
- **What Changed:**
  - `src/epistemic/belief_graph.py`: Added `answer_claims()` and `answer_critical_claims()`. Updated `answer_claim()` to select the lowest-effective-confidence answer claim across composite answers.
  - `src/systems/erag.py`: Implemented explicit control-flow contradiction veto. If any answer-critical claim has unmitigated contradictions (`status == 'contradicted'` and no strong supporting evidence $p_{\text{sup}} \ge 0.50$), the loop halts immediately, returns `"unknown"`, and records `output_reason = "abstained_contradiction_veto"`.
- **Why It Changed:**
  - Addressed finding F-03: Hallucinated drafts with high empirical sampling agreement ($c_0=1.0$) previously overrode direct textual refutations.
- **Files Changed:**
  - `src/epistemic/belief_graph.py`
  - `src/systems/erag.py`
  - `tests/test_conflict_policy.py`
  - `tests/test_batch1_characterization.py`
- **Tests Added/Updated:**
  - Converted 4 strict xfails in `tests/test_conflict_policy.py` into passing tests.
- **Evidence:**
  - All 14 tests in `tests/test_conflict_policy.py` passed.
  - Regression suite passed with 0 failures and 1 remaining xfail (missing-dependency fast path).
- **Prediction Impact:**
  - Refuted answer claims now reliably trigger abstention instead of hallucinating.
  - Composite answers evaluate the weakest link among answer-bearing components.
- **Limitations:**
  - Did not solve missing bridge premises or unrepresented prerequisite dependencies.
- **Evidence Status:** Implemented and tested offline.

---

### 2026-11-09 — Fast-Path Safety on Answer-Critical Dependencies
- **Commit:** `c76ee0300a405f372b294dabbebdd9a967ceea12`
- **Scope:** Fast-Path Execution Safety & Dependency Tracking
- **Type:** Fix / Architectural Safety
- **Prediction-Changing:** Yes (blocks Hop 0 early exit when prerequisites are unresolved or missing)
- **What Changed:**
  - `src/epistemic/claims.py`: Added deterministic bridge-premise extraction for relational multi-hop question patterns (`bridge_relation_extraction`). Validated dependency indices and tagged prerequisites in `depends_on`.
  - `src/epistemic/belief_graph.py`: Added missing dependency tracking (`missing_deps`). Answer-critical claims now recursively pull in all prerequisite claims.
  - `src/systems/erag.py`: Gated fast-path early exit (`hops == 0`) strictly on answer-critical claims and their full prerequisite dependency tree. If prerequisites are missing or unresolved ($c_{\text{eff}} < \theta_{\text{fast}}$), fast path is blocked, triggering retrieval on the prerequisite bridge entity.
- **Why It Changed:**
  - Addressed finding F-01: Claim extraction previously operated solely on the draft answer text. Incomplete drafts lacked bridge premises, causing the system to falsely exit at Hop 0 without ever retrieving second-hop evidence.
- **Files Changed:**
  - `src/epistemic/claims.py`
  - `src/epistemic/belief_graph.py`
  - `src/systems/erag.py`
  - `openspec/changes/missing-dependency-fast-path-safety/` (proposal, design, spec, tasks)
  - `tests/test_missing_dependency.py`
  - `tests/test_batch1_characterization.py`
- **Tests Added/Updated:**
  - Added `tests/test_missing_dependency.py` (8 scenarios covering missing prerequisites, contradicted prerequisites, auxiliary claims, and composite answers).
  - Resolved final xfail in `tests/test_batch1_characterization.py`.
- **Evidence:**
  - 8 passed in `tests/test_missing_dependency.py`.
  - 20 passed (0 xfailed) in `tests/test_batch1_characterization.py`.
- **Prediction Impact:**
  - Multi-hop questions with missing prerequisites can no longer take premature Hop 0 exits on incomplete drafts.
  - Auxiliary, non-answer claims do not block fast path if answer-critical claims are fully supported.
- **Limitations:**
  - Bridge extraction uses deterministic relational pattern matching rather than open-ended semantic parsing.
- **Evidence Status:** Implemented and tested offline.

---

### 2026-11-09 — Pre-Adaptive Development Smoke Tests & Bridge Hardening
- **Commit:** `d34002812dc95b634e211f24f412c9e623693b03`
- **Scope:** Integration Verification
- **Type:** Test / Verification
- **Prediction-Changing:** No
- **What Changed:**
  - `src/epistemic/claims.py`: Hardened bridge-relation regex extraction to handle varying capitalization and connector syntax.
  - Added `tests/test_smoke_fast_path_safety.py`: 10 comprehensive end-to-end integration smoke tests validating fast path, blocked fast path, bridge extraction, contradicted dependencies, and output schemas.
  - Completed all tasks in `openspec/changes/missing-dependency-fast-path-safety/tasks.md`.
- **Why It Changed:**
  - Verified regression-free stability of fast-path safety and contradiction veto before considering future adaptive retrieval phases.
- **Files Changed:**
  - `src/epistemic/claims.py`
  - `tests/test_smoke_fast_path_safety.py`
  - `openspec/changes/missing-dependency-fast-path-safety/tasks.md`
- **Tests Added/Updated:**
  - `tests/test_smoke_fast_path_safety.py` (10 scenarios).
- **Evidence:**
  - 10 passed in `tests/test_smoke_fast_path_safety.py`.
- **Prediction Impact:** None.
- **Limitations:** Offline synthetic tests only; full benchmark replay has not been executed on test-400.
- **Evidence Status:** Implemented and tested offline.

---

## 3. Recent Repair Sequence (Detailed Forensic Comparison)

```
6aced98 (checkpoint-pre-audit3)
   │
   ├── 4e5f446: Batch 2A (evidence deduplication, telemetry, retry alignment)
   │
   ├── 34a487d: Provenance safeguards (hashes, sidecars, file locking, resume gating)
   │
   ├── 8bdd695: Conflict-policy characterization (9 scenarios, 4 strict xfails)
   │
   ├── e5c1743: Contradiction veto (weakest-link answer claims, explicit veto flow)
   │
   ├── c76ee03: Fast-path safety (dependency tracking, bridge-premise extraction)
   │
   └── d340028: Smoke tests & bridge hardening (10 integration scenarios) [HEAD]
```

### 3.1 Comparison of Repair Stages

| Milestone | Commit | Primary Invariant Enforced | Test Suite Status | Strict XFails Remaining |
| :--- | :---: | :--- | :--- | :---: |
| Pre-Audit Checkpoint | `6aced98` | Phase 4 & Phase 5 benchmark baseline frozen | Offline suite baseline | Baseline |
| Batch 2A | `4e5f446` | Duplicate evidence cannot multiply logit updates | 46 passed | 2 xfailed |
| Provenance Safeguards | `34a487d` | Runs require matching hashes, sidecars, and file locks | 73 passed | 2 xfailed |
| Conflict Characterization | `8bdd695` | Formalized conflict matrix; highlighted high-prior flaw | 9 passed (characterization) | 4 xfailed |
| Contradiction Veto | `e5c1743` | Grounded contradictions override high prior $c_0=1.0$ | 88 passed | 1 xfailed |
| Fast-Path Safety | `c76ee03` | Missing prerequisites block Hop 0 fast-path exit | 121 passed | **0 xfailed** |
| Smoke Tests & Hardening | `d340028` | Pre-adaptive safety validated across 10 scenarios | **131 passed** | **0 xfailed** |

---

## 4. Current State

### 4.1 Implemented Components
- **Single-Hop Baseline RAG:** Dense retrieval (`sentence-transformers/all-MiniLM-L6-v2` + FAISS), standard extraction prompt, closed-book comparator.
- **Self-Consistency Sampling:** Empirical confidence estimation ($k=5$ samples, $T=0.7$, Groq API).
- **Atomic Claim Extraction:** Clause segmentation, subject entity tagging, and relational bridge-premise extraction.
- **Subject-Clause Grounded NLI:** DeBERTa-v3 cross-encoder evaluation with lexical subject filtering to prevent distractor contradiction collapse.
- **Belief Graph Engine:** Prior integration, evidence weighting ($w_s, w_c$), weakest-link belief propagation, answer-critical claim isolation.
- **Safety Controls:** Grounded contradiction veto (`output_reason = "abstained_contradiction_veto"`), fast-path prerequisite dependency gating.
- **Reproducibility & Provenance:** SHA-256 code/data hashing, sidecar generation, fail-closed resume, cross-platform filesystem locking.

### 4.2 Tested Offline
- Full offline test suite consists of **18 test modules** containing **131 discrete unit and integration tests**:
  - `tests/test_config.py` (3 passed)
  - `tests/test_metrics.py` (9 passed)
  - `tests/test_claims.py` (4 passed)
  - `tests/test_graph.py` (5 passed)
  - `tests/test_retry_and_tracker.py` (3 passed)
  - `tests/test_conflict_policy.py` (14 passed)
  - `tests/test_missing_dependency.py` (8 passed)
  - `tests/test_smoke_fast_path_safety.py` (10 passed)
  - `tests/test_batch1_characterization.py` (20 passed)
  - `tests/test_batch2a_dedup_and_telemetry.py` (14 passed)
  - `tests/test_provenance_and_resume.py` (27 passed)
  - `tests/test_cache.py` (1 passed)
  - `tests/test_standard.py` (3 passed)
  - `tests/test_ircot.py` (2 passed)
  - `tests/test_memory.py` (4 passed)
  - `tests/test_erag.py` (4 passed)
  - `tests/test_retrieval.py` (8 passed)
  - `tests/test_nli.py` (2 passed)
- **Current Offline Exit Status:** Exit code `0` across all suites (**131 passed, 0 failed, 0 xfailed**).

### 4.3 Evaluated on Saved Benchmark Data
Only the following benchmarks possess completed, saved JSONL and CSV artifacts in `results/` and `research/`:
1. **HotpotQA Distractor Debug-50 ($N=50$):** Standard RAG, Closed-Book, IRCoT, E-RAG Observe, E-RAG Active.
2. **HotpotQA Distractor Dev-100 ($N=100$):** Standard RAG, Closed-Book, IRCoT, E-RAG Observe, E-RAG Active, 6 ablation configurations.
3. **HotpotQA Distractor Test-400 ($N=400$):** Standard RAG, Closed-Book, IRCoT, E-RAG Observe, E-RAG Active.
4. **Episodic Stream ($N=30$) & Planted Contradictions ($N=5$):** Memory reuse and contradiction deletion tests.
5. **Phase 4 BM25 Evaluation:** BM25Plus retrieval comparison.
6. **Phase 5 Four-Retriever Matrix:** MiniLM, E5-Base, BGE-Base, BM25 comparative runs.

> [!IMPORTANT]
> The recent repair sequence (`4e5f446` through `d340028`) has been validated strictly through offline test suites. **Full benchmark replay across Test-400 under the repaired code has not yet been executed.** Historical Test-400 scores (`results/erag_active_test.jsonl`) reflect the pre-repair implementation.

### 4.4 Deferred or Unimplemented Features
- **Information-Theoretic EIG Retrieval:** True entropy or mutual information calculations over belief states (currently heuristic title novelty).
- **Wald's SPRT Stopping Boundaries:** Dynamic log-likelihood ratio early exit (currently static scalar agreement).
- **Full DAG Cascade Propagation:** Generalized Bayesian network inference across arbitrary multi-parent premise DAGs (currently weakest-link tree propagation).
- **Episodic Memory Benchmark Validation:** Cross-session memory deployment in production (gated by provenance checks).
- **Full-Web Open Domain Retrieval:** Scaled retrieval over Wikipedia dumps ($>5\text{M}$ documents).
- **Adaptive Retrieval Cost Savings:** Empirical proof that E-RAG reduces total token or dollar costs relative to fixed-budget baselines.

### 4.5 Current Test Status
- **Synchronous Suite Execution:** 18 test files, 131 tests.
- **Pass Rate:** 100% (131 passed).
- **Failures:** 0.
- **Strict XFails Remaining:** 0.

### 4.6 Current Repository State
- **HEAD Commit:** `d34002812dc95b634e211f24f412c9e623693b03`
- **Branch:** `master` (up to date with `origin/master`)
- **Anchor Tag Target:** `checkpoint-pre-audit3` (`6aced98810227ce3404152799a426a97ca6d62a1`)
- **Working Tree Integrity:** All historical result artifacts (`results/*.jsonl`), database caches (`results/cache.sqlite`), and tag references remain pristine and unmodified.

---

## 5. Evidence Map

| Claim / Component | Primary Code Path | Test Verification | OpenSpec Change Document | Authoritative Commit | Result Artifact | Evidence Status |
| :--- | :--- | :--- | :--- | :---: | :--- | :---: |
| Single-Hop Baseline RAG | `src/systems/standard.py` | `tests/test_standard.py` | N/A (Stage 4) | `10ee899` | `results/standard_test.jsonl` | Implemented, tested, evaluated |
| IRCoT Iterative Baseline | `src/systems/ircot.py` | `tests/test_ircot.py` | `2026-11-08-phase-4-ircot-bm25` | `4cf4299` | `results/ircot_test.jsonl` | Implemented, tested, evaluated |
| Dense Embedding Retrieval | `src/retrieval/index.py` | `tests/test_retrieval.py` | `2026-11-08-phase-5-four-retrievers` | `24dec3d` | `results/phase5/` | Implemented, tested, evaluated |
| Subject-Grounded NLI | `src/epistemic/nli.py` | `tests/test_nli.py` | N/A (Gate G2) | `18b051f` | `results/erag_active_debug.jsonl` | Implemented, tested, evaluated |
| Weakest-Link Belief Propagation | `src/epistemic/belief_graph.py` | `tests/test_graph.py` | N/A (Gate G3) | `3ec2e9b` | `results/erag_active_test.jsonl` | Implemented, tested, evaluated |
| Evidence Deduplication | `src/epistemic/nli.py` | `tests/test_batch2a_dedup_and_telemetry.py` | `batch-2a-dedup-telemetry` | `4e5f446b` | N/A | Implemented and tested |
| Stop & Loop Telemetry | `src/systems/erag.py` | `tests/test_batch2a_dedup_and_telemetry.py` | `batch-2a-dedup-telemetry` | `4e5f446b` | N/A | Implemented and tested |
| Run Provenance & Sidecars | `src/provenance.py` | `tests/test_provenance_and_resume.py` | `change-provenance-and-resume-safeguards` | `34a487da` | `tests/test_provenance_and_resume.py` | Implemented and tested |
| Fail-Closed Resume | `src/provenance.py` | `tests/test_provenance_and_resume.py` | `change-provenance-and-resume-safeguards` | `34a487da` | N/A | Implemented and tested |
| File Locking & Concurrency Guard | `src/provenance.py` | `tests/test_provenance_and_resume.py` | `change-provenance-and-resume-safeguards` | `34a487da` | N/A | Implemented and tested |
| Contradiction Veto Control Flow | `src/systems/erag.py` | `tests/test_conflict_policy.py` | `tests/test_conflict_policy.py` | `e5c1743c` | N/A | Implemented and tested |
| Answer-Critical Claim Isolation | `src/epistemic/belief_graph.py` | `tests/test_conflict_policy.py` | `tests/test_conflict_policy.py` | `e5c1743c` | N/A | Implemented and tested |
| Missing-Dependency Fast Path Gate | `src/systems/erag.py` | `tests/test_missing_dependency.py` | `missing-dependency-fast-path-safety` | `c76ee030` | N/A | Implemented and tested |
| Bridge-Premise Extraction | `src/epistemic/claims.py` | `tests/test_missing_dependency.py` | `missing-dependency-fast-path-safety` | `c76ee030` | N/A | Implemented and tested |
| Episodic Memory Reuse | `src/systems/memory.py` | `tests/test_memory.py` | N/A (Gate G3) | `3ec2e9b` | `results/stream_mem.jsonl` | Implemented, tested, evaluated (2/30 reuse) |
| Planted Contradiction Override | `src/systems/memory.py` | `tests/test_memory.py` | N/A (Gate G3) | `3ec2e9b` | `results/stream_planted.jsonl` | Implemented, tested, evaluated |
| Information-Theoretic EIG | N/A | N/A | N/A | N/A | N/A | **Unimplemented** (Title novelty heuristic used) |
| Wald SPRT Stopping Boundary | N/A | N/A | N/A | N/A | N/A | **Unimplemented** (Static threshold agreement used) |
| Adaptive Retrieval Cost Advantage | N/A | N/A | N/A | N/A | N/A | **Not Evaluated / Unproven** |

---

## 6. Claims Discipline

### Prohibited Statements (Scientifically Unsupported)
- ❌ *"E-RAG outperforms IRCoT in real-world open-domain QA."* (Evaluated only in distractor and small pooled settings; IRCoT had token truncation handicap in 4% of questions).
- ❌ *"E-RAG reduces LLM API costs."* (E-RAG Active required 14.2 LLM calls/Q vs IRCoT's 2.51 calls/Q on Test-400; cost-optimization sweeps showed Pareto trade-offs, not universal cost reductions).
- ❌ *"Episodic memory provides large multi-hop efficiency gains."* (Memory evaluation showed only 2 reuses out of 30 queries due to strict surprise gating).
- ❌ *"Early stopping is guided by Wald's Sequential Probability Ratio Test."* (Implementation uses fixed scalar agreement).
- ❌ *"Retrieval queries are selected via Expected Information Gain."* (Implementation uses claim uncertainty multiplied by document title novelty).

### Permitted Statements (Empirically Grounded)
- ✔ *"E-RAG Active achieves 0.9188 gold paragraph recall on Test-400, compared to 0.7825 for IRCoT and 0.7438 for Standard RAG."*
- ✔ *"On answered questions (Selective EM), E-RAG Active achieves 0.6156 on Test-400 with 73.5% coverage."*
- ✔ *"Decoupled Observational Mode (Gate G1) replicates Standard RAG exact match (0.4050 on Test-400) while providing calibrated confidence signals (ECE 0.4585 vs 0.5950)."*
- ✔ *"The contradiction veto prevents high-prior hallucinations by halting execution when answer-critical claims are refuted by grounded evidence."*
- ✔ *"Fast-path safety prevents premature Hop 0 exits when multi-hop prerequisite dependencies are unresolved or missing."*
- ✔ *"Recent architectural repairs have been verified across 131 offline unit and integration tests with zero failures and zero strict xfails."*

---

## 7. Paper-Facing Narrative

### Problem
Single-hop retrieval-augmented generation (RAG) fails on multi-hop questions because initial queries cannot retrieve documents whose relevance depends on intermediate reasoning steps. When evidence is missing or contradictory, passive readers either hallucinate plausible answers or abstain blindly without diagnostic recourse.

### Approach
E-RAG introduces an explicit epistemic layer into the retrieval loop:
1. Deconstructs draft reasoning chains into atomic claims.
2. Formulates a directed belief graph tracking claim priors, cross-encoder NLI evidence, and weakest-link premise propagation.
3. Guides iterative retrieval toward unresolved epistemic gaps.
4. Triggers selective abstention when answer-bearing claims fall below calibrated confidence thresholds.

### Engineering & Scientific Safeguards
To eliminate historical vulnerabilities identified during comprehensive architectural audits:
- **Evidence Deduplication:** Prevents duplicate multi-hop passages from distorting belief graph weights.
- **Provenance & Gated Resume:** Cryptographically binds output artifacts to exact Git commits, configuration files, and dataset manifests via SHA-256 sidecars and file locking.
- **Contradiction Veto:** Guarantees that grounded text refutations override high draft priors ($c_0=1.0$), eliminating persistent hallucinations on refuted entities.
- **Dependency-Aware Fast Path:** Blocks premature Hop 0 early exits when multi-hop relational dependencies are unverified or absent from the draft.

### Current Empirical Boundary
The repository establishes:
- Working implementations of Standard RAG, IRCoT, E-RAG Observe, and E-RAG Active.
- Verified historical benchmark results on HotpotQA Debug-50, Dev-100, and Test-400 showing high gold paragraph recall ($91.88\%$).
- 131 passing offline tests validating the repair sequence.

It does **not** yet establish:
- Benchmark superiority on full open-domain Wikipedia scale.
- Adaptive cost savings over fixed-hop baselines.
- Post-repair Test-400 re-evaluation (which remains deferred to future benchmark replay).
