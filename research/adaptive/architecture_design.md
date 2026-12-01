# Adaptive E-RAG Architecture Design Specification

**Phase:** Phase 2 Architecture Design  
**Date:** 2026-11-09  
**Status:** Complete Architectural Specification  
**Anchor Commit:** `d34002812dc95b634e211f24f412c9e623693b03`  

---

## 1. System Mission & Architectural Principles

Adaptive Epistemic Retrieval-Augmented Generation (E-RAG Adaptive) is designed to dynamically allocate retrieval, reasoning, verification, and LLM inference resources conditioned on:
1. **Query Complexity:** Structural reasoning depth, entity multiplicity, and relationship topology.
2. **Epistemic Uncertainty:** Disagreement across candidate completions, unverified claims, and contradictory evidence.
3. **Marginal Information Value:** Stopping reasoning iterations and retrieval expansion when the expected epistemic gain no longer justifies API expenditure and CPU latency.

### Core Architectural Axioms
1. **No Uniform Flat Loops:** Unlike IRCoT which iterates a fixed number of CoT steps, and unlike historical E-RAG which adhered to hardcoded $k=3$ and $\text{hops}=2$, E-RAG Adaptive dynamically scales from a 0-hop fast exit for trivial queries to multi-hop bridge verification for complex compositional questions.
2. **Multi-Dimensional Query Profiling:** Query complexity is not reduced to a single scalar difficulty, but characterized across structural dimensions (entities, bridge risk, comparative logic, retrieval ambiguity).
3. **Formal Graph Semantics with Typed Edges:** The reasoning state is maintained in an explicit Directed Acyclic Graph (DAG) with typed edges (`SUPPORTS`, `CONTRADICTS`, `DEPENDS_ON`, `DERIVED_FROM`, `RETRIEVED_FROM`) and verified acyclicity.
4. **Dynamic Budgeting with Configurable Emergency Ceilings:** Operating decisions are guided by cost-benefit marginal value checks, while emergency hard ceilings guard against infinite loops, API overspending, and memory exhaustion.
5. **Calibrated Epistemic Reliability:** Separate tracking of claim confidence, answer support, evidence sufficiency, and contradiction risk, preventing unsupported or contradicted answers from being output with high confidence.

---

## 2. Complete Component Breakdown & Interfaces

```mermaid
flowchart TD
    subgraph Input["1. Input & Profiling"]
        Q["User Question (q)"] --> QA["1. Query Analyzer"]
        QA --> QP["Query Profile (steps, entities, bridge_risk, difficulty)"]
        QP --> BM["7. Budget Manager (Initial Resource Allocation)"]
    end

    subgraph Reasoning_Loop["2. Adaptive Reasoning Loop (Iteration t = 0 .. T_max)"]
        QP --> ARC["6. Adaptive Reasoning Controller"]
        ARC --> RC["4. Retrieval Controller"]
        RC --> RET["Configured Retriever (BM25Plus / MiniLM / BGE)"]
        RET --> POOL["Evidence Pool P_t (Dynamic Top-k)"]
        
        POOL --> CD["2. Claim Decomposition Module"]
        CD --> CLAIMS["Atomic, Intermediate, & Answer Claims"]
        
        CLAIMS --> EE["5. Evidence Evaluation Module (Selective NLI)"]
        POOL --> EE
        EE --> CDG["3. Claim Dependency Graph (DAG with Typed Edges)"]
        
        CDG --> UPD["Epistemic Belief Update & Weakest-Link Propagation"]
        UPD --> STATE["Epistemic State (Uncertainty, Gaps, Contradictions)"]
        
        STATE --> ARC
        BM <--> ARC
        ARC --> STOP_CHECK{"Epistemic Convergence or<br/>Marginal Value < Marginal Cost?"}
        STOP_CHECK -- No --> NEXT["Update Subclaims & Plan Next Retrieval Hop"]
        NEXT --> RC
    end

    subgraph Output["3. Verification & Answering"]
        STOP_CHECK -- Yes --> AAC["8. Answer & Abstention Controller"]
        CDG --> AAC
        AAC --> VETO_CHECK{"Contradiction Veto or<br/>Critical Chain Incomplete?"}
        VETO_CHECK -- Yes --> ABSTAIN["Output: 'unknown' (Selective Abstention)"]
        VETO_CHECK -- No --> ANSWER["Output: Verified Grounded Answer"]
    end
```

---

## 3. Detailed Component Specifications

### 3.1 Module 1: Query Analyzer (`src/adaptive/query_analyzer.py`)

**Responsibility:** Perform fast, multi-dimensional query structural decomposition prior to retrieval.

**Inputs:**
- `question` (str): Raw natural language question.

**Outputs:**
- `QueryProfile`:
  - `question`: str
  - `estimated_hops`: int ($1, 2, 3+$)
  - `entities`: List[str] (Extracted named entities and core nominal phrases)
  - `reasoning_type`: str (`"direct"`, `"comparison"`, `"bridge"`, `"compositional"`)
  - `ambiguity_score`: float $\in [0, 1]$ (Lexical specificity / ambiguity)
  - `bridge_risk`: float $\in [0, 1]$ (Probability that an intermediate bridge entity is required)
  - `expected_evidence_count`: int (Expected number of distinct supporting facts)
  - `initial_k`: int (Query-conditioned initial candidate count, $k \in \{2, 3, 4, 5\}$)
  - `max_recommended_hops`: int (Recommended upper hop bound, $1$ to $4$)

**Profiling Algorithm:**
1. **Entity Extraction:** Identification of proper nouns, quoted titles, and capitalized noun chunks.
2. **Reasoning Type Classifier:**
   - Detect comparative operators (e.g., *"more than"*, *"both"*, *"which came first"*, *"same year"*).
   - Detect relational genitive phrases and prepositional bridges (e.g., *"director of"*, *"mother of the founder of"*).
   - Detect direct factual lookup.
3. **Bridge Risk Estimation:**
   $$\text{BridgeRisk} = \sigma\left(\alpha_1 \cdot \text{len(Entities)} + \alpha_2 \cdot \mathbb{I}(\text{RelationalStructure}) - \alpha_3 \cdot \mathbb{I}(\text{SingleEntityLookup})\right)$$
4. **Dynamic Top-$k$ Initialization:**
   - Single-entity direct queries $\to k=2$ or $3$.
   - Comparative queries with disjoint entities $\to k=4$ or $5$.
   - High bridge risk $\to k=3$ with bridge query reformulation.

---

### 3.2 Module 2: Claim Decomposition Module (`src/adaptive/claims.py`)

**Responsibility:** Decompose answers or reasoning hypotheses into atomic, verifiable subclaims with dependency specifications.

**Inputs:**
- `question`: str
- `draft_answer`: str
- `current_pool`: List[Dict[str, Any]]
- `query_profile`: QueryProfile
- `decomposition_mode`: str (`"dynamic"`, `"atomic_only"`, `"full_decomposition"`)

**Outputs:**
- `List[ClaimSpecification]`:
  - `claim_id`: str
  - `text`: str
  - `claim_type`: str (`"atomic"`, `"intermediate_bridge"`, `"final_answer"`, `"comparison"`)
  - `subject_entity`: str
  - `target_entity`: Optional[str]
  - `depends_on`: List[str] (IDs of parent claims)
  - `is_answer_bearing`: bool

**Dynamic Gating Rules:**
- For simple 1-hop queries with low bridge risk, skip intermediate decomposition and generate a single atomic answer claim (`"The answer to {q} is {draft}."`), avoiding unnecessary LLM calls.
- For multi-hop and bridge queries, enforce explicit intermediate relation claims.
- Validate that dependencies form a valid DAG (no circular dependencies).

---

### 3.3 Module 3: Claim Dependency Graph (`src/adaptive/graph.py`)

**Responsibility:** Maintain the unified epistemic graph over claims, evidence passages, and their dependency edges.

**Node Types:**
1. `ClaimNode`:
   - `id`: str
   - `text`: str
   - `type`: `"atomic"` | `"bridge"` | `"answer"`
   - `c0`: float (Prior confidence from self-consistency)
   - `conf`: float (Post-evidence belief)
   - `eff`: float (Effective confidence after weakest-link propagation)
   - `status`: `"unverified"` | `"supported"` | `"refuted"` | `"ambiguous"`
2. `EvidenceNode`:
   - `id`: str (hash of title + passage text)
   - `title`: str
   - `text`: str
   - `retriever_source`: str (`"bm25"` | `"minilm"` | `"bge"`)
   - `retrieval_hop`: int

**Typed Edge Specification:**
- `SUPPORTS`: EvidenceNode $\to$ ClaimNode (weight = entailment probability $p_{\text{ent}} \ge \theta_s$).
- `CONTRADICTS`: EvidenceNode $\to$ ClaimNode (weight = contradiction probability $p_{\text{con}} \ge \theta_c$).
- `DEPENDS_ON`: ClaimNode $\to$ ClaimNode (Claim $B$ relies on truth of Claim $A$).
- `DERIVED_FROM`: ClaimNode $\to$ EvidenceNode.
- `RETRIEVED_FROM`: EvidenceNode $\to$ Query.

**Acyclicity Enforcement:**
- Cycle detection executed upon every edge addition via Tarjan's or Kahn's topological sort algorithm.
- If a cycle is detected, the invalid backward edge is rejected and an epistemic error is logged.

**Logit-Space Update & Propagation:**
$$z_i = \text{logit}(c_{0, i}) + w_s \sum_{(e, i) \in \text{SUPPORTS}} \text{score}(e, i) - w_c \sum_{(e, i) \in \text{CONTRADICTS}} \text{score}(e, i)$$
$$\text{conf}_i = \sigma(\text{clip}(z_i, -z_{\text{max}}, +z_{\text{max}}))$$
$$\text{eff}_i = \min\left(\text{conf}_i, \min_{p \in \text{parents}(i)} \text{eff}_p\right)$$

---

### 3.4 Module 4: Retrieval Controller (`src/adaptive/retrieval_controller.py`)

**Responsibility:** Decide when, what, and how much to retrieve at each iteration.

**Decisions Made Dynamically:**
1. **Target Claim Selection:** Identifies the unresolved claim with lowest effective confidence on the answer-critical path:
   $$\text{target} = \arg\min_{c \in \text{CriticalGaps}} \text{eff}_c$$
2. **Dynamic Top-$k$ Selection:**
   - If claim contains specific named entities $\to k=2$ or $3$.
   - If claim represents an unresolved bridge query with high ambiguity $\to k=4$ or $5$.
3. **Query Formulation:**
   - Direct entity query for missing bridge premise.
   - Contrastive search query if ambiguous candidates exist.
4. **Saturation & Redundancy Check:**
   - If retrieved passages offer $> 80\%$ title overlap with current pool, stop retrieval expansion and proceed to verification.

---

### 3.5 Module 5: Evidence Evaluation Module (`src/adaptive/evidence.py`)

**Responsibility:** Perform targeted NLI verification without exhausting CPU budget.

**Selective Pair Verification Policy:**
- **Skip Rules:**
  - Do not evaluate passages against claims that already have high-confidence support ($p_{\text{sup}} \ge 0.85$) unless contradiction risk is elevated.
  - Skip passages that fail entity pre-filtering (no lexical or coreferent overlap with claim subject/object).
- **Batch Evaluation:** Group valid (claim, passage window) pairs into memory-safe batches (batch size 16 on CPU).
- **Memoization:** Query and update disk cache (`results/nli_memo.pkl`) to avoid redundant cross-encoder inferences.

---

### 3.6 Module 6: Adaptive Reasoning Controller (`src/adaptive/reasoning_controller.py`)

**Responsibility:** Orchestrate the multi-hop reasoning loop, stopping conditions, and adaptive self-consistency sampling.

**Adaptive Self-Consistency Policy:**
- Simple queries with high evidence support ($c_{\text{eff}} \ge 0.85$): Sample $k=2$ completions. If they agree unanimously, stop sampling immediately (Wald-inspired early consensus).
- Ambiguous or conflicting queries: Allocate up to $k=5$ samples if budget permits.
- Post-Hop Resampling: If the draft answer is unchanged after adding new evidence, retain prior consensus and skip re-sampling ($0$ additional LLM calls).

**Early Stopping Conditions:**
1. **Fast Path Exit:** All answer-critical claims have $\text{status} = \text{"supported"}$, $\text{eff} \ge \theta_{\text{fast}}$, and no missing dependencies.
2. **Epistemic Convergence:** Graph effective confidence change $\Delta \text{eff} < 0.05$ across successive hops.
3. **Cost-Benefit Cutoff:** Expected information gain per dollar falls below threshold:
   $$\frac{\mathbb{E}[\Delta \text{Quality}]}{\Delta \text{Cost}} < \lambda_{\text{min}}$$

---

### 3.7 Module 7: Adaptive Budget Manager (`src/adaptive/budget.py`)

**Responsibility:** Centralized telemetry, marginal cost tracking, and emergency ceiling enforcement.

**Resource Tracking Dimensions:**
- `llm_calls`: int
- `in_tokens`: int
- `out_tokens`: int
- `total_tokens`: int
- `api_cost_usd`: float (computed from actual Groq pricing: $0.15 / 1M prompt, $0.60 / 1M completion)
- `retrieval_ops`: int
- `retrieval_candidates`: int
- `pool_size`: int
- `nli_ops`: int
- `reasoning_hops`: int
- `sc_samples`: int
- `wall_clock_seconds`: float

**Emergency Safety Ceilings (Configurable):**
- `max_llm_calls`: 12 calls per question.
- `max_total_tokens`: 16,384 tokens.
- `max_hops`: 4 hops.
- `max_pool_size`: 15 paragraphs.
- `max_nli_ops`: 40 pair inferences.
- `max_wall_clock_s`: 45.0 seconds.

**Ceiling Trigger Behavior:**
- Safe termination: Halt current sub-routine without throwing unhandled exceptions.
- Structured logging: Record `ceiling_breached`, `breached_dimension`, `state_snapshot`, and pass state to Answer Controller.

---

### 3.8 Module 8: Answer and Abstention Controller (`src/adaptive/answer.py`)

**Responsibility:** Synthesize the final answer from verified claims or execute calibrated abstention.

**Decision Logic:**
1. **Contradiction Veto:**
   If any answer-critical claim has an unmitigated contradiction ($\max p_{\text{con}} \ge \theta_c$ and no $\max p_{\text{sup}} \ge \theta_s$), force abstention (`"unknown"`).
2. **Chain Completeness Check:**
   If any dependency node on the critical path is `"unresolved"` or has missing dependencies, reject the answer.
3. **Calibrated Threshold Gate:**
   $$\text{Answer} = \begin{cases} y_{\text{draft}} & \text{if } \text{eff}_{\text{ans}} \ge \theta_{\text{abs}} \text{ and critical chain verified} \\ \text{"unknown"} & \text{otherwise} \end{cases}$$

---

## 4. Architectural Telemetry & Logging Format

Every question processed by E-RAG Adaptive must produce a unified JSON record with complete traceability:

```json
{
  "question_id": "5a820897554299676cceb1f4",
  "dataset": "hotpotqa",
  "system": "erag_adaptive",
  "retriever": "bge-base-en-v1.5",
  "question": "Who directed the film whose soundtrack includes 'Skyfall'?",
  "gold_answer": "Sam Mendes",
  "prediction": "Sam Mendes",
  "is_correct_em": 1.0,
  "token_f1": 1.0,
  "abstained": false,
  "abstention_reason": "answered",
  "query_profile": {
    "estimated_hops": 2,
    "entities": ["Skyfall"],
    "reasoning_type": "bridge",
    "bridge_risk": 0.85,
    "initial_k": 3
  },
  "graph_summary": {
    "num_claims": 2,
    "num_evidence": 5,
    "critical_chain_verified": true,
    "answer_confidence": 0.912
  },
  "adaptive_decisions": {
    "total_hops": 1,
    "stop_reason": "epistemic_convergence",
    "dynamic_k_per_hop": [3, 2],
    "sc_samples_allocated": 3,
    "nli_pairs_verified": 4,
    "nli_pairs_skipped": 6
  },
  "budget_trace": {
    "llm_calls": 4,
    "in_tokens": 1240,
    "out_tokens": 180,
    "total_tokens": 1420,
    "cost_usd": 0.000294,
    "retrieval_ops": 2,
    "wall_clock_ms": 3210.5,
    "emergency_ceiling_hit": false
  }
}
```

---

## 5. Architectural Verification & Phase Gate Alignment

This design satisfies all requirements of Section 6 and Section 7 of the Master Plan:
- Replaces static parameters with query-conditioned controls.
- Implements formal typed DAG graph semantics.
- Establishes centralized resource accounting with safety ceilings.
- Provides strict selective verification to operate efficiently on 8 GB CPU hardware.

