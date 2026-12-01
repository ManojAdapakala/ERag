# Current Architecture & Epistemic Execution Audit

**Audit Date:** 2026-11-09  
**Repository:** Epistemic E-RAG (`d:\erag`)  
**Commit:** `d34002812dc95b634e211f24f412c9e623693b03`  
**Anchor Tag:** `checkpoint-pre-audit3`  

---

## 1. Architectural Overview & System Topology

The existing repository implements a multi-hop question-answering evaluation harness comprising three distinct pipeline architectures:

1. **System A — Standard RAG Baseline (`src/systems/standard.py`):** Single-step retrieval ($k=3$) feeding an LLM generator. Also supports closed-book parametric QA (`run_closed_book`).
2. **System B — IRCoT Baseline (`src/systems/ircot.py`):** Interleaved step-by-step Chain-of-Thought reasoning and retrieval (up to 4 steps, pool cap 12).
3. **System C — E-RAG (`src/systems/erag.py`):** Multi-hop retrieval system guided by claim decomposition, NLI verification, logit belief graph updates, and confidence-based stopping/abstention.

```mermaid
flowchart TD
    subgraph Input_Stage["1. Input & Initial Retrieval"]
        Q["User Question (q)"] --> RET0["Retriever.search(q, k=3)"]
        RET0 --> POOL0["Initial Evidence Pool (P0, |P0| <= 3)"]
    end

    subgraph Generation_Stage["2. Draft Generation & Self-Consistency"]
        POOL0 --> DRAFT["LLM.chat(answer_messages(q, P0)) -> Draft Answer (y0)"]
        DRAFT --> SC["Self-Consistency Consensus (k=3 or 5 samples at T=0.7)<br/>c0 = top_count / k"]
    end

    subgraph Epistemic_Stage["3. Epistemic Decomposition & Verification"]
        DRAFT --> CLAIMS["extract_claims(q, y0, P0) -> Atomic Claims [c_i]<br/>(Regex bridge fallback)"]
        CLAIMS --> NLI["NLI.verify(c_i, P0) -> max(ent), max(con)<br/>(DeBERTa-v3 sliding window)"]
        NLI --> BG["BeliefGraph.update()<br/>z_i = logit(c0) + w_s*sup - w_c*con<br/>conf_i = sigmoid(z_i)<br/>eff_i = min(conf_i, parents_eff)"]
    end

    subgraph Decision_Stage["4. Stopping & Adaptive Selection"]
        BG --> CHECK_FAST{"Critical Claims >= theta_fast (0.80)<br/>& No Missing Deps?"}
        CHECK_FAST -- Yes --> EXIT_FAST["Fast Path Exit (Hop 0)"]
        CHECK_FAST -- No --> CHECK_HOPS{"Hop >= max_hops (2)<br/>or Pool >= pool_cap (12)?"}
        CHECK_HOPS -- Yes --> EXIT_MAX["Halt (Budget Exhausted)"]
        CHECK_HOPS -- No --> GAP_SELECT["Target Claim = Weakest Critical Gap<br/>target = argmin(c.eff)"]
        GAP_SELECT --> PROBE["targeted_retrieve(target)<br/>Score = (1 - target.eff) * TitleNovelty"]
        PROBE --> NEW_P["Retrieve k Passages -> Expand Pool P"]
        NEW_P --> NEXT_HOP["Hop = Hop + 1 -> Loop to Step 2"]
    end

    subgraph Output_Stage["5. Final Verification & Abstention Gate"]
        EXIT_FAST --> VETO{"Contradiction Veto or<br/>eff_ans < theta_abs (0.40)?"}
        EXIT_MAX --> VETO
        VETO -- Yes --> ABSTAIN["Output: 'unknown' (Abstention)"]
        VETO -- No --> EMIT["Output: Draft Answer (y)"]
    end
```

---

## 2. In-Depth Component Analysis & Empirical Mechanics

### 2.1 Query Analyzer (Status: Missing)
- **Current Reality:** There is no dedicated `QueryAnalyzer` module. Incoming queries are directly passed into `retriever.search(q, k=3)` without assessing complexity, entity count, bridge requirements, or retrieval difficulty.
- **Limitation:** The system treats a simple 1-hop question and an intricate 4-hop compositional query identically at initialization.

### 2.2 Claim Extraction & Bridge Premises (`src/epistemic/claims.py`)
- **Status:** Partially implemented with recent heuristic patches.
- **Prompt:** Requests up to $N$ atomic claims, requiring one claim marked `"answer": true` and `"depends_on": [int]`.
- **DAG Enforcement:** Restricts `depends_on` to strictly smaller indices (`0 <= d < idx`), ensuring acyclicity.
- **Relational Bridge Heuristic (`_detect_relational_bridge`):** Added in recent commits (`c76ee03`, `d340028`) to catch missed bridge premises. It uses a hardcoded regex pattern (e.g. `director|author|writer of <Entity>`). If the entity is not in the pool, it synthesizes a bridge proposition.
- **Limitation:** The bridge detection is a narrow lexical regex heuristic, not an epistemic or semantic reasoning mechanism. It does not generalize beyond a few English patterns and fails on multi-entity compositional relations.

### 2.3 Belief Graph & Epistemic Uncertainty (`src/epistemic/belief_graph.py`)
- **Status:** Implemented and tested.
- **Mathematical Update:**
  $$z_i = \text{logit}(c_0) + w_s \sum p_{\text{sup}} - w_c \sum p_{\text{con}}$$
  $$\text{conf}_i = \sigma(\text{clip}(z_i, -6.0, +6.0))$$
- **Propagation:** Weakest-link propagation in topological order:
  $$\text{eff}_i = \min\left(\text{conf}_i, \min_{p \in \text{parents}(i)} \text{eff}_p\right)$$
  If declared dependencies are missing, $\text{eff}_i \le 0.20$.
- **Answer-Critical Claims:** Computed by backwards traversal from answer-bearing nodes along dependency edges (`answer_critical_claims`).
- **Limitation:** All claims initially inherit the single global self-consistency scalar $c_0$. Individual claims do not possess prior epistemic uncertainty distinct from the final draft agreement.

### 2.4 Evidence Verification (`src/epistemic/nli.py`)
- **Status:** Implemented and tested.
- **Model:** `cross-encoder/nli-deberta-v3-base` on CPU.
- **Sliding Window:** Size $w=2$ sentences with prepended document title.
- **Label Mapping:** Dynamically extracted from model config (`id2label`).
- **Entity Pre-Filter (`_extract_subject_entities`):** Skips windows that do not share token overlap with claim subject phrases, reducing CPU load.
- **Limitation:** CPU inference is computationally intensive (~1.2s per unmemoized pair). In cold runs without `results/nli_memo.pkl`, verifying 12 passages across 5 claims requires dozens of forward passes.

### 2.5 Retrieval & "EIG" Query Selection (`src/systems/erag.py:86-93`)
- **Status:** Implemented as a heuristic (retracted from formal EIG).
- **Mechanism:** Proposes 3 follow-up search queries using the LLM:
  $$\text{Score}(q, c) = (1.0 - c.\text{eff}) \times \text{Novelty}(q)$$
  Where:
  $$\text{Novelty}(q) = \frac{|\{r \in \text{results}(q) \mid r.\text{title} \notin \text{VisitedTitles}\}|}{\max(|\text{results}(q)|, 1)}$$
- **Limitation:** Uncertainty $(1 - c.\text{eff})$ is identical across all candidate queries for the same claim. Thus, ranking is determined purely by the fraction of unseen document titles. No mutual information, entropy reduction, or Bayesian information gain is computed.

### 2.6 Stopping Criteria & Fast Path
- **Fast Path:** Triggers at Hop 0 if all critical claims satisfy `c.status == "supported" and c.eff >= theta_fast (0.80) and not c.missing_deps`.
- **Loop Ceilings:** Forced termination if `hop >= max_hops (2)` or `len(pool) >= pool_cap (12)`.
- **Limitation:** The operating limits are hardcoded constants (top-k=3, max_hops=2, pool_cap=12) rather than dynamically allocated budgets based on remaining epistemic uncertainty.

### 2.7 Abstention & Contradiction Veto (`src/systems/erag.py:257-276`)
- **Status:** Implemented and tested.
- **Contradiction Veto:** If any critical claim has unmitigated contradiction ($p_{\text{con}} \ge 0.80$ and no $p_{\text{sup}} \ge 0.70$), the answer is vetoed.
- **Confidence Abstention:** If $\text{eff}_{\text{ans}} < \theta_{\text{abs}} (0.40)$ or any critical claim is not `"supported"`, the system outputs `"unknown"`.
- **Limitation:** Binary all-or-nothing abstention without uncertainty-calibrated selective answering curves.

### 2.8 Budget Management (Status: Missing)
- **Status:** Missing.
- **Current Reality:** Resource usage is passively recorded by `Tracker` in `src/llm/client.py`. No centralized manager tracks cumulative token expenditure, marginal value of another step, or dynamic budget ceilings.

---

## 3. IRCoT Baseline Fidelity Audit (`src/systems/ircot.py`)

- **Method:** Iteratively calls LLM to generate the next reasoning sentence (`max_tokens=256`), then uses that sentence as a retrieval query (`k=3`), repeating up to `max_steps=4`.
- **Identified Deficit (F-07):** In 16 of 400 test questions (4.0%), `openai/gpt-oss-20b` reasoning tokens consumed the 256-token budget, resulting in an empty completion string. The code executed:
  ```python
  if "so the answer is" in s.lower() or not s:
      break
  ```
  This caused premature loop termination at step 1, preventing subsequent retrieval and penalizing baseline recall.
- **Parity Status:** IRCoT is currently "IRCoT-Inspired / Controlled", not an exact reproduction of Trivedi et al. (2022).

---

## 4. Retraction and Terminology Ledger

| Historical Claim | Code Reality | Verified Formal Classification |
|:---|:---|:---|
| "Expected Information Gain (EIG)" | $(1 - c.\text{eff}) \times \text{Novelty}(\text{titles})$ | Lexical Title-Novelty Probe Heuristic |
| "Sequential Probability Ratio Test (SPRT)" | $k_{\text{agree}} / k_{\text{total}}$ | Static Consensus Agreement Heuristic |
| "41% Fast Path Execution" | 41% was Abstention rate; actual Fast Path is 22-28% | Abstention Rate Confused with Fast Path |
| "IRCoT Exact Parity" | Truncation at `max_tokens=256` aborted 4% of queries | IRCoT-Controlled with Truncation Deficit |
| "16 GB Available RAM" | Physical hardware has 1x 8GB Kingston SODIMM (7.69 GB visible) | Resource-Constrained 8 GB Hardware |

---

## 5. Architectural Gap Analysis for Adaptive E-RAG

To meet the Master Implementation Plan requirements, the following components must be designed and implemented in subsequent phases:

1. **Query Analyzer (Phase 2):** Explicit multi-dimensional profiling (steps, entities, ambiguity, bridge risk, retrieval difficulty).
2. **Epistemically-Grounded Claim Dependency Graph (Phase 2):** Dynamic graph with typed edges (`SUPPORTS`, `CONTRADICTS`, `DEPENDS_ON`, `DERIVED_FROM`, `RETRIEVED_FROM`) and bridge entity discovery.
3. **Genuine Adaptive Reasoning Engine (Phase 3):** Dynamic top-k, query-conditioned retrieval depth, adaptive self-consistency stop rules, and selective NLI verification.
4. **Adaptive Budget Manager (Phase 4):** Centralized dynamic resource allocation with marginal value stopping and configurable emergency safety ceilings.
5. **Multi-Dataset Adapters (Phase 6):** Common representation preserving native evidence for HotpotQA, 2WikiMultiHopQA, and MuSiQue.

