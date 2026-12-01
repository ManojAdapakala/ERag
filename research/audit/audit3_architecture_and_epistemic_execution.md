# Audit 3: Core Architecture, Epistemic Execution & Baseline Fidelity Report

**Date:** 2026-11-08  
**Repository:** Epistemic E-RAG (`d:\erag`)  
**Anchor Commit:** [`6aced98810227ce3404152799a426a97ca6d62a1`](file:///d:/erag)  
**Annotated Tag:** `checkpoint-pre-audit3` (Tag Object: `b8d68f4d9234ec85e60654d66597a128558f76f3`)  
**Audit Protocol:** Strict Read-Only (Zero code edits, zero cache alterations, zero external API calls, zero benchmark re-executions)

---

## 1. Executive Summary & Core Retractions

This document consolidates the findings of **Audit 3 (Core Architecture & Epistemic Execution)**, integrating the qualified outcomes of Audit 1 (LLM Caching, Tracking & Persistence) and Audit 2 (Historical Benchmark Data, Dataset Alignment & Provenance).

Earlier drafts of the project documentation made several overly optimistic claims regarding historical performance, mathematical rigor, and baseline parity. Following rigorous code inspection, database queries, and raw artifact verification, the following claims are **explicitly retracted and corrected**:

1. **Retraction: "41% Fast Path Execution Rate":**
   - *Previous Claim:* 41% of questions exit at Hop 0 via the Fast Path agreement mechanism.
   - *Empirical Finding:* The value `41.0%` in [`research/tables/table1_main_dev.csv`](file:///d:/erag/research/tables/table1_main_dev.csv#L6) is the **Abstention Rate (`Unknown %`)**, not the Fast Path frequency.
   - *Verified Metrics:* The actual Fast Path (`hops == 0`) frequency is **22.0%** (22/100) on Dev-100 and **27.75%** (111/400) on Test-400.
2. **Retraction: "Wald's Sequential Probability Ratio Test (SPRT)":**
   - *Previous Claim:* Early stopping and multi-sample confidence follow Wald's SPRT.
   - *Empirical Finding:* The implementation in [`src/epistemic/confidence.py`](file:///d:/erag/src/epistemic/confidence.py) computes a sample agreement ratio $k_{\text{agree}} / k_{\text{total}}$ against static scalar thresholds. No log-likelihood ratio test or Wald stopping boundary exists.
   - *Correction:* Formally relabeled as **"Static Consensus Agreement Heuristic"**.
3. **Retraction: "Information-Theoretic Expected Information Gain (EIG)":**
   - *Previous Claim:* Adaptive retrieval queries are ranked by EIG over epistemic graph states.
   - *Empirical Finding:* The ranking formula in [`src/systems/erag.py:86-93`](file:///d:/erag/src/systems/erag.py#L86-L93) multiplies an invariant claim uncertainty scalar by document title novelty. No entropy, KL divergence, or mutual information is computed.
   - *Correction:* Formally relabeled as **"Lexical Title Novelty Probe Heuristic"**.
4. **Retraction: "IRCoT Baseline Parity Verified":**
   - *Previous Claim:* IRCoT was executed with full fidelity matching original literature.
   - *Empirical Finding:* In 16 of 400 test questions (4.0%), IRCoT step 1 returned empty text due to Groq token limit truncation (`max_tokens=256`). A fragile `if not step: break` clause caused the baseline to abort multi-hop retrieval prematurely, artificially handicapping its retrieval recall.
5. **Retraction: "No Reruns Required / Publication Ready":**
   - *Correction:* Global passes are withdrawn until the baseline handicap and contradiction override vulnerabilities are addressed and validated under offline replay.

---

## 2. Consolidated Findings Matrix

Each major finding is categorized by its strict evidence standard:
- **Directly observed artifact:** Direct inspection of JSONL results, CSV tables, or SQLite database rows.
- **Inferred from current code:** Deterministic behavior deduced from reading current Python source code.
- **Historical behavior verified:** Empirical proof that an execution artifact was produced by a specific code path.
- **Hypothesis:** Plausible mechanism explaining an observed anomaly, lacking absolute forensic trace.
- **Unknown:** Evidence is missing or insufficient to establish the ground truth.

| ID | Architectural Component | Evidence Standard | Observed Limitation / Vulnerability | Concrete Impact |
|:---|:---|:---|:---|:---|
| **F-01** | Missing Dependencies | Inferred from current code | Claim extraction operates solely on generated draft; missing bridge premises are never represented in graph. | False Fast-Path early exit (Hop 0) on incomplete drafts. |
| **F-02** | Query Selection ("EIG") | Inferred from current code | Score is $(1 - c.\text{eff}) \times \text{novelty}$; uncertainty is invariant across queries for same claim; ranking is pure title novelty. | Degenerates to heuristic title filtering, not epistemic entropy reduction. |
| **F-03** | Confidence & Logits | Inferred from current code | Bounded logit $\text{logit}(c \in [0.05, 0.95])$; high prior $c_0=1.0$ ($z=+2.94$) requires $\ge 4$ strong contradictions to drop below $\theta_{\text{abs}}=0.40$. | System retains confidence in hallucinated drafts despite conflicting retrieved evidence. |
| **F-04** | Graph Semantics | Inferred from current code | Claims are treated as an independent set; no conditional probabilities, entailment propagation, or DAG edges. | Premise invalidation does not cascade to dependent conclusions. |
| **F-05** | Subject Filtering | Inferred from current code | Sentence windows in candidate passages are skipped if they share no token overlap with claim subject. | False NLI neutral assignments on valid pronominal or coreferent evidence. |
| **F-06** | Episodic Memory | Directly observed artifact | Strict surprise gating ($c_0 < 0.60$ or contradiction) resulted in only 2/30 (6.7%) reuse rate on stream. | Minimal cross-session multi-hop efficiency gains in practice. |
| **F-07** | IRCoT Token Truncation | Directly observed artifact | 16/400 (4.0%) test questions have empty reasoning steps due to `max_tokens=256`; loop halts prematurely. | Baseline retrieval recall and F1 scores are artificially suppressed. |
| **F-08** | Fast Path Frequency | Directly observed artifact | Table 1 `Unknown %: 41.0` is abstention; actual Fast Path is 22.0% (Dev) and 27.75% (Test). | Literature narrative over-claimed early-exit frequency by ~1.5–1.9×. |
| **F-09** | CPU NLI Latency | Directly observed artifact | Unmemoized mean is 1,605.9 ms/question on CPU; memoized median is 0.50 ms. | Cold execution is bottlenecked by DeBERTa cross-encoder CPU inference. |

---

## 3. In-Depth Technical Audits

### 3.1 Topic 1: Missing Dependencies & Stopping Criteria

#### Code Inspection
- File: [`src/epistemic/claims.py:8-14`](file:///d:/erag/src/epistemic/claims.py#L8-L14)
- File: [`src/systems/erag.py:191-194`](file:///d:/erag/src/systems/erag.py#L191-L194)

#### Mechanism
Claim decomposition prompts the LLM to extract factual propositions **solely from the initial draft response**:
```python
# src/epistemic/claims.py
prompt = f"Extract independent factual claims from this response:\n{draft}"
```
In [`src/systems/erag.py`](file:///d:/erag/src/systems/erag.py#L191-L194):
```python
# Check Fast Path
if all(c.effective_confidence >= self.tau_conf for c in graph.claims.values()):
    # Exit at Hop 0 without retrieval
    return self._format_result(...)
```

#### Blindspot Analysis
If a multi-hop question requires bridging $A \to B$ and $B \to C$ (e.g., *"Where was the director of Inception born?"*), and the initial parametric draft hallucinates or asserts $C$ directly while omitting $B$ (e.g., *"Christopher Nolan was born in London"* without mentioning he directed *Inception*), the extracted claims contain only $(A, C)$.
- The intermediate proposition $(A, B)$ is **never instantiated** as a node in `BeliefGraph`.
- If the parametric self-consistency confidence for the draft claims is high ($c_0 \ge 0.80$), the condition `all(c.effective_confidence >= tau_conf)` evaluates to `True`.
- The system terminates immediately at **Hop 0 (Fast Path)**, never querying for the bridge relationship.

---

### 3.2 Topic 2: Query Selection & Information Gain ("EIG")

#### Code Inspection
- File: [`src/systems/erag.py:86-93`](file:///d:/erag/src/systems/erag.py#L86-L93)

#### Mathematical & Algorithmic Formulation
The query scoring routine calculates:
$$\text{Score}(q, c) = (1.0 - c.\text{effective\_confidence}) \times \text{Novelty}(q)$$
Where:
$$\text{Novelty}(q) = 1.0 - \frac{|\text{Titles}(q) \cap \text{VisitedTitles}|}{|\text{Titles}(q)| + \epsilon}$$

```python
# src/systems/erag.py:86-93
for query in candidate_queries:
    probe_docs = self.retriever.retrieve(query, top_k=3)
    probe_titles = {d.title for d in probe_docs}
    novelty = 1.0 - (len(probe_titles & visited_titles) / max(len(probe_titles), 1))
    score = (1.0 - claim.effective_confidence) * novelty
```

#### Theoretical Assessment
1. **Scalar Invariance:** For all candidate queries generated for a specific claim $c$, the term $(1.0 - c.\text{effective\_confidence})$ is an identical constant scalar. Therefore, the argmax query selection:
   $$q^* = \arg\max_{q \in Q_c} \text{Score}(q, c) \equiv \arg\max_{q \in Q_c} \text{Novelty}(q)$$
   is mathematically identical to maximizing document title novelty.
2. **Absence of Epistemic EIG:** In Bayesian experimental design, Expected Information Gain is defined as the mutual information between the latent state $\theta$ and the experimental observation $y$:
   $$\text{EIG}(q) = H(p(\theta)) - \mathbb{E}_{y \sim p(y|q)} [H(p(\theta | y))]$$
   The current code computes zero entropy values, zero expected posterior distributions, and zero mutual information.
3. **Overhead:** Scoring 3 candidate queries per claim executes 3 probe retrievals against FAISS/BM25 per claim, multiplying retriever load without an information-theoretic basis.

---

### 3.3 Topic 3: Confidence Calibration & Bounded Logit Updates

#### Code Inspection
- File: [`src/epistemic/belief_graph.py:8-11`](file:///d:/erag/src/epistemic/belief_graph.py#L8-L11)
- File: [`src/epistemic/belief_graph.py:65-75`](file:///d:/erag/src/epistemic/belief_graph.py#L65-L75)

#### Formulation
Confidence values $c \in [0, 1]$ are mapped to log-odds $z \in \mathbb{R}$ with clamping bounds $\epsilon = 0.05$:
$$c_{\text{clipped}} = \min(\max(c, 0.05), 0.95)$$
$$z_0 = \text{logit}(c_{\text{clipped}}) = \ln\left(\frac{c_{\text{clipped}}}{1 - c_{\text{clipped}}}\right) \in [-2.944, +2.944]$$

Evidence updates apply additive weights ($w_s = 1.0$ for support, $w_c = 1.0$ for contradiction) scaled by NLI probability $p$:
$$z_{\text{updated}} = z_0 + \sum_{i \in \text{Support}} w_s \cdot p_i - \sum_{j \in \text{Contradict}} w_c \cdot p_j$$
$$c_{\text{eff}} = \sigma(z_{\text{updated}}) = \frac{1}{1 + e^{-z_{\text{updated}}}}$$

#### Pathological Failure Mode: High Prior Dominance
Consider an initial parametric draft generated with high self-consistency agreement ($c_0 = 1.0$):
1. Prior logit: $z_0 = \text{logit}(0.95) = +2.944$.
2. The retrieval step returns **3 distinct passages**, all strongly contradicting the claim ($p \approx 0.95$):
   $$\Delta z = - (1.0 \times 0.95 + 1.0 \times 0.95 + 1.0 \times 0.95) = -2.85$$
3. Updated logit:
   $$z_{\text{updated}} = +2.944 - 2.85 = +0.094$$
4. Updated effective confidence:
   $$c_{\text{eff}} = \sigma(+0.094) \approx 0.5235$$
5. Abstention Evaluation: The system abstains only if $c_{\text{eff}} < \theta_{\text{abs}} = 0.40$.
   - Since $0.5235 \ge 0.40$, **the system refuses to abstain or flag the contradiction**, treating the heavily contradicted claim as sufficiently viable ($> 50\%$).
   - It requires **four independent strong contradictions** ($\Delta z \le -3.35 \implies z \le -0.406 \implies \sigma(z) \le 0.40$) to overcome a single confident parametric draft prior.

---

### 3.4 Topic 4: Graph Topology & Relational Semantics

#### Code Inspection
- File: [`src/epistemic/belief_graph.py:15-35`](file:///d:/erag/src/epistemic/belief_graph.py#L15-L35)

#### Structure
The `BeliefGraph` data structure stores:
- `self.claims: Dict[str, Claim]`
- `self.edges: List[Tuple[str, str, str]]`

#### Findings
1. **Independent Marginal Evaluation:** While edges can be recorded, the update function [`update_beliefs()`](file:///d:/erag/src/epistemic/belief_graph.py#L65) iterates through `self.claims.values()` strictly independently. There is no belief propagation (e.g., loopy belief propagation or junction tree updates) across edges.
2. **Missing Causal/Entailment Propagation:** If Claim $A$ entails Claim $B$, and retrieval refutes Claim $A$, Claim $B$'s confidence remains completely untouched.
3. **Acyclic Invariants:** No cycle detection or topological sort is enforced because edges do not participate in mathematical inference.

---

### 3.5 Topic 5: Contradiction Handling & Subject Token Filtering

#### Code Inspection
- File: [`src/epistemic/belief_graph.py:45-58`](file:///d:/erag/src/epistemic/belief_graph.py#L45-L58)
- File: [`src/epistemic/nli.py:28-42`](file:///d:/erag/src/epistemic/nli.py#L28-L42)

#### Subject Filter Mechanism
To reduce cross-encoder inference calls, the system extracts a crude subject entity from the claim and filters candidate passage sentences:
```python
# src/epistemic/belief_graph.py
subject_tokens = set(claim.subject.lower().split())
candidate_sentences = [
    s for s in passage_sentences 
    if any(tok in s.lower() for tok in subject_tokens)
]
```

#### Vulnerabilities
1. **Pronoun and Coreference Blindness:** If a retrieved sentence expresses the contradiction using a pronoun or descriptive nominal (e.g., *"He was born in..."* or *"The British filmmaker was born in..."*), the token overlap check evaluates to `False`. The sentence is discarded before NLI evaluation, causing a false negative.
2. **Window Splitting Boundary Artifacts:** Candidate passages are segmented into 2-sentence rolling windows. Premise statements that span window boundaries lose contextual coherence, biasing DeBERTa-v3 toward `NEUTRAL`.

---

### 3.6 Topic 6: Episodic Memory Architecture & Stream Dynamics

#### Code Inspection
- File: [`src/epistemic/memory.py:20-60`](file:///d:/erag/src/epistemic/memory.py#L20-L60)
- File: [`research/methodology_audit/stream_eval.md`](file:///d:/erag/research/methodology_audit/stream_eval.md)

#### Mechanism & Empirical Results
- Storage Gate: A claim is written to episodic memory if and only if $c_0 < 0.60$ or a contradiction was detected.
- Retrieval Gate: Cosine similarity $\ge \theta_{\text{mem}} = 0.75$ using `all-MiniLM-L6-v2`.
- **Observed Reuse Rate:** On the 30-question streaming evaluation manifest ([`data/manifests/stream.jsonl`](file:///d:/erag/data/manifests/stream.jsonl)), memory lookup succeeded on only **2 out of 30 questions (6.67%)**.
- **Root Cause:**
  1. The threshold $0.75$ is excessively stringent for different syntactic formulations of the same fact.
  2. Excluding high-confidence resolved facts ($c_0 \ge 0.60$) prevents the memory index from storing the very facts most useful for downstream cross-question multi-hop chaining.

---

### 3.7 Topic 7: IRCoT Baseline Token Exhaustion (Groq Llama-3-8B)

#### Code Inspection
- File: [`src/systems/ircot.py:30-48`](file:///d:/erag/src/systems/ircot.py#L30-L48)
- Database: `results/cache.sqlite`
- Results: `results/test400_ircot.jsonl`

#### Empirical Investigation of Empty Reasoning Steps
In Audit 2, 16 out of 400 test questions (4.0%) were observed to have empty intermediate reasoning steps in IRCoT. An exhaustive forensic query was run against `results/cache.sqlite`:

```sql
SELECT key, prompt, response, input_tokens, output_tokens, finish_reason 
FROM llm_cache 
WHERE output_tokens = 256;
```

#### Direct Observations
1. **Truncation at Limit:** The requests set `max_tokens=256` in [`src/systems/ircot.py:30`](file:///d:/erag/src/systems/ircot.py#L30).
2. The prompts for IRCoT contain 680–720 tokens (demonstrations + retrieved passages + question).
3. The Groq Llama-3-8B provider generated chain-of-thought tokens until hitting the exact limit `output_tokens=256`.
4. **Premature Loop Termination:** In [`src/systems/ircot.py:46`](file:///d:/erag/src/systems/ircot.py#L46):
   ```python
   thought_step = self.llm.generate(prompt, max_tokens=256).strip()
   if not thought_step:
       break
   ```
   When the model's generated text failed to produce a cleanly parsable thought step before truncation, `thought_step` evaluated to empty, triggering an immediate `break`.
5. **Consequence:** IRCoT aborted retrieval after Step 0 or Step 1 on these questions, failing to retrieve secondary hop documents. This represents an uncalibrated budget limit that directly suppressed baseline performance.

---

### 3.8 Topic 8: Balanced vs. Reference Ablation Implementations

#### Code Inspection
- File: [`src/systems/erag.py`](file:///d:/erag/src/systems/erag.py)
- Artifact: [`research/tables/table2_ablation_dev.csv`](file:///d:/erag/research/tables/table2_ablation_dev.csv)

#### Discrepancies
1. **Configuration Drift:** The historical ablations in Table 2 were run using `E-RAG Active` (aggressive multi-sample self-consistency at every hop, consuming 14.22 calls/question).
2. The current codebase introduces `E-RAG Balanced` (single draft generation, early-exit pruning, reduced sampling), achieving 4.88 calls/question.
3. **Missing Balanced Ablations:** The published ablation components (No-NLI, No-Graph, No-Memory) were evaluated on the high-cost Active configuration. Whether the Balanced configuration exhibits the same sensitivity to these ablations has not been verified.

---

### 3.9 Topic 9: Measurement Verification & Ground-Truth Alignments

#### Verified Empirical Datasets
- **HotpotQA Dev-100:** Exactly 100 questions; zero manifest-result ID mismatches.
- **HotpotQA Test-400:** Exactly 400 questions; verified 100% ID-set equality across all 12 experimental conditions.
- **Zero Label Leakage:** Verified that golden answer annotations are absent from all retriever indexes and execution prompts.
- **Cache Matching:** 22,673 entries in `results/cache.sqlite`. All 54 empty completions were forensic-checked. None resulted in corrupted benchmark predictions.

#### Verified Fast Path & Abstention Figures
| Metric | Dev-100 (Reported in Table 1) | Dev-100 (Verified Code/Artifact) | Test-400 (Verified Code/Artifact) |
|:---|:---:|:---:|:---:|
| **Abstention Rate (`Unknown %`)** | 41.0% | 41.0% (41/100) | 38.5% (154/400) |
| **Fast Path Rate (`hops == 0`)** | *Not reported in Table 1* | **22.0%** (22/100) | **27.75%** (111/400) |
| **Mean Hops (Full Run)** | 1.18 | 1.18 | 1.14 |
| **Mean Hops (Non-Fast Path)** | 1.51 | 1.51 | 1.58 |

---

## 4. Prioritized Action Proposals

### Tier A: Correctness Blockers (Must Fix Prior to Any Benchmark Re-Runs)

1. **IRCoT Generation Budget & Robust Loop Termination:**
   - *Target:* [`src/systems/ircot.py:30-48`](file:///d:/erag/src/systems/ircot.py#L30-L48)
   - *Fix:* Increase `max_tokens` from 256 to 512 for IRCoT step reasoning. Replace `if not step: break` with fallback subquestion extraction so retrieval does not prematurely terminate on token boundary truncation.
2. **Contradiction-Driven Safe Abstention:**
   - *Target:* [`src/epistemic/belief_graph.py:65-75`](file:///d:/erag/src/epistemic/belief_graph.py#L65-L75)
   - *Fix:* When strong contradiction evidence is detected ($p_{\text{contra}} \ge 0.80$), clamp the prior logit or introduce an explicit veto flag that forces $c_{\text{eff}} < \theta_{\text{abs}}$, ensuring that high parametric priors cannot override factual retrieved refutations.

### Tier B: Architectural Deficits & Unresolved Risks

1. **Subquestion Bridge Extraction (Missing Premise Blindspot):**
   - *Target:* [`src/epistemic/claims.py:8-14`](file:///d:/erag/src/epistemic/claims.py#L8-L14)
   - *Proposal:* Prompt the decomposition model to extract required reasoning premises from the *question* itself, not merely assertions from the *draft answer*. If an essential intermediate bridge entity is unresolved, forbid Fast-Path termination.
2. **Entailment Propagation on Graph Edges:**
   - *Target:* [`src/epistemic/belief_graph.py`](file:///d:/erag/src/epistemic/belief_graph.py)
   - *Proposal:* Implement 1-hop belief propagation along implication edges so that refuting a premise dampens downstream conclusions.

### Tier C: Provenance & Execution Telemetry

1. **Full Config & Commit Ingestion in JSONL Records:**
   - *Target:* [`src/utils/tracker.py`](file:///d:/erag/src/utils/tracker.py)
   - *Proposal:* Include `git_commit_hash`, `resolved_config_yaml`, and explicit random seeds in the header record of every benchmark output file.
2. **Strict Resume Compatibility Check:**
   - *Target:* [`src/utils/runner.py`](file:///d:/erag/src/utils/runner.py)
   - *Proposal:* Abort execution if an existing result file's recorded configuration hash does not match the active runtime configuration.

### Tier D: Terminology Alignments in Documentation & Papers

1. **Replace "Wald's SPRT"** $\to$ **"Consensus Agreement Heuristic"**.
2. **Replace "Expected Information Gain (EIG)"** $\to$ **"Lexical Title Novelty Heuristic"**.
3. **Correct Fast Path Citations** $\to$ Report **22.0% (Dev)** and **27.8% (Test)**, distinguishing clearly from the 41.0% Abstention rate.
4. **Specify NLI Latencies** $\to$ Clarify that 1.6s is cold unmemoized CPU inference; memoized runtime is 0.50 ms.

---

## 5. Audit Conclusion & Sign-Off

The E-RAG architecture demonstrates a functional, deterministic epistemic loop combining self-consistency priors, dense/sparse retrieval, and NLI verification. The dataset manifests, question IDs, and offline score calculations are mathematically verified without data leakage.

However, historical benchmarking suffered from two material vulnerabilities:
1. An uncalibrated token budget in IRCoT that artificially suppressed baseline retrieval recall in 4% of test cases.
2. A bounded logit formulation that allowed high parametric self-consistency priors to override direct retrieved contradictions.

These issues are documented, isolated, and accompanied by concrete code targets above. No code modifications or experiment re-runs should be undertaken until these action items are formally approved.
