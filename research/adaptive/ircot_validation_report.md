# Phase 5 Validation Report: IRCoT-Controlled Baseline

**Phase:** Phase 5 IRCoT Validation  
**Date:** 2026-11-10  
**Implementation:** [`src/adaptive/ircot_controlled.py`](file:///d:/erag/src/adaptive/ircot_controlled.py) (`IRCoTControlledRunner`)  
**Formal Designation:** **IRCoT-Controlled** (Trivedi et al., ACL 2023 adaptation; not claimed as an exact reproduction)  

---

## 1. Purpose & Historical Remediation

In Phase 0/Audit 3 (Finding **F-07**), inspection of the legacy baseline [`src/systems/ircot.py`](file:///d:/erag/src/systems/ircot.py) revealed that:
1. Per-step `max_tokens=256` caused `openai/gpt-oss-20b` internal reasoning tokens to exhaust the budget on **16 / 400 (4.0%)** Test-400 questions, emitting empty strings and prematurely terminating retrieval at step 1.
2. Passage deduplication relied solely on `p["title"]`, which risks conflating distinct evidence paragraphs sharing a title in multi-dataset benchmarks (e.g., 2WikiMultiHopQA, MuSiQue).
3. Legacy `deviation_register.csv` misrecorded the sparse retriever as `BM25Okapi` when `src/retrieval/index.py` actually uses `BM25Plus`.

To preserve full backward compatibility with historical artifacts and characterization tests (`tests/test_batch1_characterization.py`), `src/systems/ircot.py` was left untouched and the validated comparator is implemented cleanly in [`src/adaptive/ircot_controlled.py`](file:///d:/erag/src/adaptive/ircot_controlled.py).

---

## 2. Verification Against Original IRCoT (Trivedi et al., ACL 2023)

| Dimension | Trivedi et al. (2023) | IRCoT-Controlled (Phase 5) | Status & Justification |
|:---|:---|:---|:---|
| **Interleaving Loop** | Alternates CoT sentence generation and retrieval | Identical (`max_steps=4`) | Exact algorithmic match |
| **Query Formulation** | Latest CoT sentence used as next search query | Identical (`retriever.search(s, k=k)`) | Exact algorithmic match |
| **Stopping Condition** | `"So the answer is:"` prefix, `max_steps`, or empty output | `"so the answer is"` (case-insensitive), `max_steps`, or persistent empty after retry | Controlled safeguard against API token truncation |
| **Step Token Limit** | N/A (`code-davinci-002` completion) | `step_max_tokens=768` + 1 retry at `1024` | Remediates `gpt-oss-20b` reasoning-token truncation (F-07) |
| **Final Reader** | Separate QA reader prompt over accumulated pool | Shared `answer_messages(q, pool)` (`max_tokens=1024`, `T=0.0`) | Ensures identical reader prompt with E-RAG Adaptive |
| **Passage Deduplication** | Passage-level | MD5 over `(title, normalized_text)` | Prevents cross-paragraph collision on shared titles |
| **LLM Generator** | `code-davinci-002` (175B, deprecated) | Groq `openai/gpt-oss-20b` (`T=0.0`) | Controlled adaptation matching E-RAG Adaptive |
| **Prompting** | 6–8 shot in-context CoT exemplars | Zero-shot structured instruction (`STEP_SYSTEM`) | Controlled adaptation preventing exemplar leakage across datasets |
| **Retrievers** | Contriever / Elasticsearch BM25 | `BM25Plus`, `MiniLM-L6-v2`, `BGE-base-en-v1.5` | Exact 3-retriever experimental design |

---

## 3. Parity Guarantees Between Primary Systems

`E-RAG Adaptive` and `IRCoT-Controlled` share:
1. Identical dataset splits and adapters (Phase 6).
2. Identical permitted retrieval corpus and `RetrieverFactory` instances (`BM25Plus`, `MiniLM-L6-v2`, `BGE-base-en-v1.5`).
3. Identical LLM wrapper (`openai/gpt-oss-20b`, Groq API) and shared QA reader prompt (`answer_messages`).
4. Identical evaluation metrics (`EM`, `F1`, evidence recall) and comparable resource telemetry (`llm_calls`, `in_tokens`, `out_tokens`, `total_tokens`, `api_cost_usd`, `retrieval_ops`, `pool_size`, `wall_clock_ms`).

