"""Chapters 1, 2, and 3 content (exact requested subsections) for E-RAG Project Report."""

CHAPTER_1 = [
    ("h1", "1.1 Background of the Research"),
    ("p", (
        "Large Language Models (LLMs) have transformed open-domain knowledge synthesis, automated reasoning, and question "
        "answering through large-scale pretraining over diverse textual corpora. By encoding statistical associations over "
        "hundreds of billions of tokens into transformer feed-forward and attention weights, modern generative models can "
        "compose coherent explanations across wide domains without task-specific retraining. Nevertheless, purely "
        "parametric language models exhibit three structural limitations when deployed in high-precision knowledge workflows: "
        "(1) temporal knowledge staleness once real-world facts evolve past pretraining cutoffs; (2) severe capacity decay on "
        "long-tail encyclopedic entities encountered infrequently during optimization; and (3) uncalibrated factual "
        "fabrication—commonly termed hallucination—wherein fluent decoding masks complete epistemic uncertainty."
    )),
    ("p", (
        "When evaluated empirically on knowledge-intensive benchmarks in this project (Table 4.3b / Phase 9 baselines), "
        "standalone Closed-Book prompting on Groq-hosted openai/gpt-oss-20b achieves just 20.0% Exact Match (0.290 token F1) "
        "on HotpotQA Distractor while failing to abstain reliably (0.800 Expected Calibration Error). Even when provided "
        "external documents via standard single-pass Retrieval-Augmented Generation (RAG), accuracy reaches only 40.5% EM "
        "because static top-k retrieval conditioned solely on surface question phrasing misses downstream bridge documents. "
        "In multi-hop Question Answering (QA), arriving at a verified answer requires traversing two to four interdependent "
        "documents linked by latent intermediate entities (e.g., resolving a historical king's successor through an obscure "
        "provincial chronicle before identifying his regnal title) or performing aligned cross-entity comparisons."
    )),
    ("p", (
        "Furthermore, practical deployment on academic and commodity workstations (for example, an 8.0 GB DDR4 CPU laptop "
        "communicating with metered API inference endpoints) introduces strict memory, wall-clock latency, and token-budget "
        "constraints. Consequently, open-domain multi-hop QA requires an architecture that simultaneously maximizes multi-"
        "document evidence recall, verifies every logical prerequisite explicitly using independent natural language "
        "inference, avoids speculative guessing through principled abstention, and adapts compute consumption dynamically "
        "to question difficulty."
    )),

    ("h1", "1.2 Introduction to Retrieval-Augmented Generation"),
    ("p", (
        "Retrieval-Augmented Generation (RAG) decouples parametric linguistic fluency from mutable external memory by "
        "combining two complementary stages: a non-parametric retriever that extracts top-k relevant text segments from a "
        "document collection, and a conditional generator that synthesizes answers grounded directly in those retrieved "
        "contexts. Classical sparse retrieval approaches such as Okapi BM25+ score exact lexical overlap weighted by inverse "
        "document frequency, preserving crisp fidelity on rare proper nouns, calendar years, and bibliographic identifiers. "
        "Conversely, dense bi-encoder neural retrievers map queries and passages into continuous normalized embedding spaces "
        "(indexed cleanly via FAISS exact inner product), overcoming lexical paraphrase gaps."
    )),
    ("p", (
        "While canonical retrieve-then-read RAG pipelines suffice for single-hop lookups where one passage encloses the "
        "entire reasoning chain, they fail structurally whenever an essential entity remains hidden behind an intermediate "
        "relation. To overcome static blind spots, iterative frameworks such as Interleaved Retrieval Chain-of-Thought "
        "(IRCoT) alternate between generating incremental Chain-of-Thought (CoT) sentences and issuing follow-up search "
        "queries derived from those intermediate sentences. However, IRCoT trusts the generator's unverified reasoning "
        "trajectories monolithically: if an early CoT hypothesis hallucinates a wrong bridge entity, subsequent retrieval hops "
        "pull irrelevant distractors, and the final generator emits answers at implicit 100% confidence."
    )),
    ("p", (
        "The Enhanced Retrieval-Augmented Generation (E-RAG Adaptive) system engineered in this project elevates iterative "
        "retrieval into a closed-loop neuro-symbolic verification state machine. Rather than accepting raw LLM drafts directly, "
        "E-RAG profiles incoming questions zero-shot, retrieves dynamic initial passage depth, decomposes candidate answers "
        "into cycle-checked atomic claims inside an Adaptive Epistemic Belief Graph, scores two-sentence sliding evidence "
        "windows and cross-passage composite contexts using a local DeBERTa-v3 cross-encoder NLI verifier, propagates "
        "weakest-link confidence bounds topologically, and terminates via marginal-utility budget governance."
    )),

    ("h1", "1.3 Problem Statement"),
    ("p", (
        "Systematic diagnostic engineering audits conducted across early static E-RAG prototypes and IRCoT baselines "
        "(Phases 1 through 7 of this research) exposed four interlocking technical, epistemic, and economic failure modes "
        "that limit dependable real-world multi-hop deployment:"
    )),
    ("bullet", "Reasoning-Token Truncation Defect (F-07 Baseline Collapse):", (
        "Modern reasoning-capable hosted LLMs—specifically openai/gpt-oss-20b used on Groq—allocate hidden internal "
        "chain-of-thought reasoning tokens inside the shared max_tokens completion allowance. Legacy IRCoT implementations "
        "enforced step_max_tokens = 256, causing complex multi-hop prompts to exhaust their token envelope on internal "
        "reasoning before emitting follow-up search queries, artifically depressing baseline multi-hop recall and skewing prior comparisons."
    )),
    ("bullet", "Uncalibrated Overconfidence and NLI Contradiction / Abstention Fragility:", (
        "Conventional iterative RAG pipelines exhibit Expected Calibration Error (ECE) between 0.328 and 0.395 because binary "
        "answer emission provides zero uncertainty ranking across ungrounded guesses. Conversely, naively adding cross-encoder "
        "NLI triggered 41.0% 'unknown' abstentions on answerable HotpotQA Dev-100 queries (Table 4.3) due to unrelated "
        "background entities inside Wikipedia articles firing spurious contradiction vetoes (ECE = 0.286-0.360) and minor "
        "punctuation or window-dilution sensitivity suppressing genuine entailments (p_ent dropping from 0.99 to 0.40)."
    )),
    ("bullet", "Non-Adaptive Static Compute Exhaustion:", (
        "Earlier fixed-pipeline verification prototypes (E-RAG-Reference) executed uniform multi-hop traversal and static "
        "k = 5 self-consistency sampling on every question regardless of epistemic sufficiency—consuming 14.22 LLM calls, "
        "9,081.6 tokens, and $1.008 per 1,000 queries even when 51.3% of straightforward queries already achieved verification at Hop 0."
    )),
    ("bullet", "Cross-Passage Split-Premise Verification Blindness:", (
        "Compositional multi-hop reasoning combines premise A from one Wikipedia paragraph with premise B from a second "
        "paragraph. Verifying each retrieved paragraph individually caused local cross-encoder windows to classify valid "
        "synthesized conclusions as NEUTRAL, suppressing Exact Match on multi-document joins."
    )),
    ("p", (
        "Formally, this project addresses the following core research problem: How can a multi-hop QA architecture simultaneously "
        "achieve near-complete multi-document evidence recall across heterogeneous sparse and dense retrievers, enforce "
        "compositional cross-passage NLI verification free of background-distractor veto noise, dynamically govern API and "
        "CPU compute via marginal epistemic return per unit cost, and calibrate predictive uncertainty strictly enough to support "
        "principled selective abstention? Resolving all four facets jointly—rather than tuning retrieval recall or prompt "
        "verbosity in isolation—is essential before automated QA systems can be trusted in knowledge-critical engineering workflows."
    )),

    ("h1", "1.4 Research Motivation"),
    ("p", (
        "Deploying generative QA into consequential workflows—including clinical literature triage, financial due diligence, "
        "regulatory compliance auditing, and scholarly verification—demands a qualitative shift from maximizing raw guess "
        "rates to guaranteeing factual auditability. In regulated environments, outputting a fabricated entity at implicit "
        "1.00 confidence induces severe operational harm, whereas returning an explicit 'unknown' verdict accompanied by a "
        "traceable premise breakdown allows human reviewers to inspect unresolved links safely."
    )),
    ("p", (
        "A second equally practical motivation concerns democratization and hardware accessibility. Enterprise multi-agent RAG "
        "architectures frequently presuppose dedicated multi-GPU clusters running 70B parameter verifiers and distributed "
        "vector databases. By engineering a disciplined modular runtime centered on zero-LLM heuristics, local CPU DeBERTa-v3 "
        "cross-encoding, SQLite/pickle deterministic memoization, and marginal-utility Hop-0 fast-path exits, this research "
        "demonstrates that rigorous closed-loop epistemic verification executes reliably within 1.87 GB peak RAM on a standard "
        "quad-core laptop while cutting external LLM API expenditure by more than half."
    )),
    ("p", (
        "Third, empirical RAG literature often suffers from unblinded dev-to-test hyperparameter tuning and asymmetric baseline "
        "throttling (exemplified by legacy Defect F-07). Locking all source modules and thresholds cryptographically prior to "
        "large-scale evaluation establishes an auditable template for reproducible neuro-symbolic systems research."
    )),

    ("h1", "1.5 Objectives of E-RAG"),
    ("p", (
        "Five measurable engineering and scientific objectives govern the design, freezing, and verification of E-RAG Adaptive:"
    )),
    ("bullet", "Objective 1 — Zero-Cost Query Profiling & Dynamic Initial Retrieval:", (
        "Develop a deterministic sub-millisecond QueryAnalyzer exploiting named-entity counts, 24 bridge relation cues, "
        "and 22 comparison keywords to dynamically calibrate initial retrieval depth k_0 across {1, 2, 3, 4} without spending API tokens."
    )),
    ("bullet", "Objective 2 — Cycle-Safe Epistemic Dependency DAG & Weakest-Link Propagation:", (
        "Architect AdaptiveBeliefGraph enforcing strict DFS cycle rejection (CycleDetectedError), log-odds accumulation, "
        "automatic orphaned-premise inheritance, and monotonic weakest-link confidence clamping (eff(v) <= eff(parents))."
    )),
    ("bullet", "Objective 3 — Precision Guarded NLI Verification & Cross-Passage Joint Synthesis:", (
        "Combine overlapping 2-sentence DeBERTa-v3 sliding windows with single-sentence neutral-rescue fallback, cross-passage "
        "joint context concatenation, and three false-negative safety guards (entity presence, sentence-local negation, and "
        "same-passage background suppression)."
    )),
    ("bullet", "Objective 4 — Marginal-Utility Compute Governance & Centralized Emergency Ceilings:", (
        "Enforce Hop-0 early exits when eff >= 0.80, utility-ratio hop continuation (ratio >= 0.15, gain >= 0.03), "
        "conditional self-consistency inside intermediate confidence bands [0.35, 0.80], and 10 non-negotiable safety caps."
    )),
    ("bullet", "Objective 5 — Unbiased Controlled Parity & Cryptographically Locked Benchmarking:", (
        "Eliminate baseline F-07 truncation via IRCoTControlledRunner (step_max_tokens=768), lock 46 repository files under "
        "SHA-256 checksums, verify 196 automated unit tests, and evaluate all 7,200 frozen queries statistically."
    )),

    ("h1", "1.6 Scope of the Proposed System"),
    ("p", (
        "To ensure rigorous scientific reproducibility without overclaiming unimplemented modules, Table 1.3 delineates the "
        "implemented boundary of the frozen Phase 8 system against deferred external infrastructure extensions. All evaluations "
        "share unified candidate passage normalization, deterministic temperature = 0.0 API settings (reserving temperature = 0.7 "
        "strictly for conditional self-consistency trajectories inside [0.35, 0.80]), and automated unit-level verification."
    )),
    ("table", "Table 1.3: Implemented Scope Boundary vs. Deferred Production Extensions",
     ["System Layer", "Implemented Scope in Frozen Phase 8 E-RAG", "Explicitly Outside Scope (Chapter 6 Future Work)"],
     [
         ["Benchmark Corpora", "HotpotQA, 2WikiMultiHopQA, MuSiQue JSON splits (10-20 paras/Q)", "Unstructured enterprise PDFs, HTML web crawls, OCR stores"],
         ["Retrieval Engines", "Local CPU BM25Plus + MiniLM (384-d) & BGE (768-d) FAISS IndexFlatIP", "Distributed vector DB servers (Qdrant, Milvus, Pinecone)"],
         ["Generator & NLI", "Groq openai/gpt-oss-20b (temp=0.0, effort=low) + CPU DeBERTa-v3", "GPU TensorRT/ONNX FP16 quantization, multi-LLM ensemble"],
         ["Persistence Layer", "SQLite SHA-256 LLM cache (cache.sqlite) + MD5 NLI pickle store", "Multi-tenant networked Redis cluster caching"],
         ["Calibration Model", "Deterministic clipped log-odds accumulation (w_s=1.8, w_c=2.5)", "Parametric supervised Platt / isotonic probability fitting"],
     ],
     [1.30, 2.85, 2.60]),

    ("h1", "1.7 Research Contributions"),
    ("p", (
        "This project contributes both a reusable research codebase and statistically audited multi-backbone evidence "
        "demonstrating how epistemic verification stabilizes iterative RAG. Specifically, the major deliverables span four "
        "verified empirical and engineering pillars backed by reproducible repository artifacts:"
    )),
    ("bullet", "Modular Epistemic Engine & Provenance Suite:", (
        "Delivers 10 decoupled modules inside src/adaptive/ backed by 196 automated regression assertions across 23 test files "
        "and SHA-256 checksum locking across all 46 core codebase and YAML configuration artifacts prior to held-out testing."
    )),
    ("bullet", "Unbiased Baseline Remediation (F-07 & Calibration Logging):", (
        "Eliminates the legacy 256-token reasoning starvation defect in hosted openai/gpt-oss-20b execution via IRCoTControlledRunner "
        "(step_max_tokens = 768) and repairs hardcoded conf = 1.0 scoring on abstained baseline predictions."
    )),
    ("bullet", "Cross-Backbone Grounding, Calibration & Compute Efficiency:", (
        "Establishes statistically significant EM wins in 6 of 9 configurations, universal +8.5 to +26.3 pt Evidence Recall "
        "gains (+42.75 pts All-Gold on 2Wiki BM25+), 35%-55% lower ECE across all 18 cells, and >51% API savings over early "
        "unbudgeted prototypes. Table 1.1 summarizes every resolved baseline flaw."
    )),
    ("table", "Table 1.1: Audited Baseline Deficiencies vs. Implemented E-RAG Adaptive Solutions",
     ["Legacy Bottleneck", "Observed Failure Symptom", "Implemented E-RAG Architectural Remedy"],
     [
         ["F-07 Token Truncation", "256-token cap clipped hidden reasoning tokens", "Lifted controlled step_max_tokens=768 for strict parity"],
         ["Static k=5 Consensus", "14.22 LLM calls/Q ($1.008/1k) even on simple facts", "QueryAnalyzer k_0 in {1..4} + Hop-0 fast-path exit"],
         ["Background Conflict Veto", "Unrelated same-passage entities triggered vetoes", "Entity/predicate scoping + same-passage conflict masking"],
         ["Split-Passage Blindness", "Single-passage NLI missed cross-doc compositions", "Cross-passage joint synthesis concatenation (joint_c*)"],
         ["Binary Confidence Plateau", "IRCoT emitted conf=1.0 on ungrounded chains", "Logit belief propagation + weakest-link parent clamping"],
         ["IRCoT Calibration Bug", "Hardcoded conf=1.0 on abstained rows forced AUROC=0.5", "Fixed conf=0.0 on abstained + selective metric suite"],
     ],
     [1.55, 2.45, 2.75]),

    ("h1", "1.8 Organization of the Report"),
    ("p", (
        "Following GITA Autonomous College B.Tech. major project formatting standards, this report comprises six numbered "
        "main chapters plus an IEEE bibliography spanning exactly 50 body pages (preceded by uncounted preliminary institutional "
        "pages). Chapter 2 reviews retrieval, iterative RAG, NLI, and calibration literature; Chapter 3 specifies every module, "
        "equation, and algorithm implemented inside src/adaptive/; Chapter 4 analyzes 7,200 frozen benchmark runs alongside Phase 7 "
        "ablation/diagnostic tables; Chapter 5 audits individual traces and saturation trade-offs; and Chapter 6 concludes with "
        "verified engineering deliverables and future work boundaries. Table 1.2 details exact page allocations."
    )),
    ("table", "Table 1.2: Structural Organization of the 50-Page Main Project Report",
     ["Chapter", "Title", "Assigned Scope & Allocated Page Span (Body Pages 1-50)"],
     [
         ["Chapter 1", "Introduction", "Background, problem audit, objectives, scope, contributions (Pages 1-7; 7 pp.)"],
         ["Chapter 2", "Literature Review", "IR, RAG evolution, iterative RAG, NLI, calibration gaps (Pages 8-16; 9 pp.)"],
         ["Chapter 3", "Methodology", "Ingestion, chunking, FAISS/BM25+, Epistemic DAG, NLI, budget math (Pages 17-29; 13 pp.)"],
         ["Chapter 4", "Experimental Analysis", "Hardware/dataset setup, Phase 7/8/9 results, stats, calibration (Pages 30-41; 12 pp.)"],
         ["Chapter 5", "Discussion", "Result interpretation, trace audits, strengths, applications, limits (Pages 42-45; 4 pp.)"],
         ["Chapter 6", "Conclusion & Future Work", "Summary, milestones, enhancements, future research directions (Pages 46-48; 3 pp.)"],
         ["References", "IEEE Bibliography", "Verified peer-reviewed citations across RAG, NLI, calibration (Pages 49-50; 2 pp.)"],
     ],
     [1.05, 1.85, 3.85]),
]

CHAPTER_2 = [
    ("h1", "2.1 Introduction"),
    ("p", (
        "Synthesizing an explainable, calibrated, and compute-efficient multi-hop Question Answering system intersects four "
        "distinct scholarly subfields: (1) classical sparse lexical vs. neural dense Information Retrieval; (2) static and "
        "iterative Retrieval-Augmented Generation architectures; (3) fine-grained Natural Language Inference (NLI) claim "
        "verification; and (4) neural uncertainty calibration alongside selective risk-coverage classification. This chapter "
        "surveys seminal works and recent advances across all four traditions, states core mathematical formulations, constructs "
        "cross-framework comparisons, and pinpoints the exact three research gaps closed by E-RAG Adaptive."
    )),

    ("h1", "2.2 Traditional Information Retrieval"),
    ("p", (
        "First-generation open-domain QA retrievers represent queries and documents as high-dimensional sparse vectors indexed "
        "via inverted term files. Anchored in the probabilistic relevance framework of Robertson and Zaragoza (2009), Okapi "
        "BM25 models document relevance using saturating term-frequency curves attenuated by inverse document frequency (IDF) "
        "and document-length normalization against average corpus document length (avgdl). Standard BM25 parameters (k1 around "
        "1.2-1.5, b = 0.75) balance exact keyword match rewards against verbose passage distortion."
    )),
    ("p", (
        "Analyzing asymptotic failure modes on heterogeneous passage lengths, Lv and Zhai (2011) observed that standard BM25 "
        "over-penalizes legitimate matching terms inside unusually long encyclopedic articles, causing high-frequency occurrences "
        "to approach an overly flat ceiling. Their BM25+ refinement introduces a constant lower-bound offset delta (typically "
        "delta = 1.0) ensuring every matching query term confers non-trivial positive marginal score regardless of passage length:"
    )),
    ("eq", ("Score_BM25+(D, Q) = sum_{t in Q} IDF(t) * [ (f(t,D) * (k1 + 1)) / (f(t,D) + k1*(1 - b + b*|D|/avgdl)) + delta ]", "(2.1)")),
    ("p", (
        "In multi-hop Wikipedia QA, BM25+ remains indispensable for matching rare foreign names, historical dates, and numeric "
        "entity identifiers (such as '10 Hudson Yards' or 'Saward of Essex') at sub-millisecond CPU latency (<0.2 ms/query). "
        "Because term-frequency saturation is controlled smoothly through tunable slope parameters (typically k1 in [1.2, 1.5], "
        "b = 0.75, delta = 1.0), exact lexical indices excel whenever question wording shares rare proper-noun surface tokens "
        "with evidence articles. However, purely lexical term matching suffers from fundamental vocabulary mismatch whenever "
        "question predicates employ conceptual paraphrases ('authored by' vs. 'written by', 'monarch of' vs. 'reigned over', "
        "'alma mater' vs. 'educated at') absent verbatim from target passages."
    )),

    ("h1", "2.3 Evolution of RAG Systems"),
    ("p", (
        "To bridge lexical paraphrase gaps, Karpukhin et al. (2020) introduced Dense Passage Retrieval (DPR), replacing inverted "
        "term indices with dual BERT bi-encoders trained via contrastive in-batch negative log-likelihood maximization. By mapping "
        "semantically related questions and passages into proximate inner-product neighborhoods inside normalized d-dimensional "
        "space, similarity scoring becomes exact vector multiplication (Eq. 2.2). While bi-encoders allow pre-computing document "
        "vectors offline for rapid runtime retrieval, full fine-grained token-to-token comparison requires joint cross-encoding "
        "(Eq. 2.2b), wherein premise p and hypothesis h share unified bidirectional self-attention prior to NLI classification:"
    )),
    ("eq", ("Sim_Dense(q, d) = < E_Q(q) / ||E_Q(q)||_2 , E_P(d) / ||E_P(d)||_2 > = cos(theta_{q,d})", "(2.2)")),
    ("eq", ("P_NLI(y | p, h) = softmax( W * Transformer_CLS( [CLS] p [SEP] h [SEP] ) ),   y in {Entail, Neutral, Contradict}", "(2.2b)")),
    ("p", (
        "Because cross-encoder self-attention scales quadratically with pair tokens and cannot pre-index texts independently, "
        "modern retrieval-verification hierarchies pair fast bi-encoder indexing (for broad candidate recall) selectively with "
        "targeted cross-encoder NLI scoring over top-ranked spans."
    )),
    ("p", (
        "Building on neural dense indexing, Lewis et al. (2020) formalized Retrieval-Augmented Generation (RAG), coupling a "
        "pretrained sequence-to-sequence BART generator with a non-parametric FAISS Wikipedia vector index. By treating "
        "retrieved documents z as latent variables marginalized across top-k beam hypotheses (RAG-Sequence and RAG-Token), RAG "
        "eliminated catastrophic closed-book hallucination on single-hop TriviaQA and Natural Questions while permitting runtime "
        "corpus edits solely by refreshing the index without gradient updates."
    )),
    ("p", (
        "Subsequent retrieval-coupled pretraining deepened retriever-reader alignment. REALM (Guu et al., 2020) integrated "
        "a differentiable knowledge retriever directly inside masked language model pretraining, asynchronously refreshing "
        "MIPS (Maximum Inner Product Search) document embeddings across pretraining checkpoints. Atlas (Izacard et al., 2023) "
        "combined T5 Fusion-in-Decoder cross-attention with joint retriever distillation (EMDR2 and Attention Distillation), "
        "achieving remarkable few-shot generalization. Critically, however, canonical DPR, RAG, REALM, and Atlas execute "
        "single-pass retrieval conditioned only on the raw input question q: if resolving hop 2 requires discovering a latent "
        "intermediate entity hidden inside paragraph 1, single-pass vector search fails to fetch downstream bridge evidence."
    )),

    ("h1", "2.4 Existing RAG Architectures"),
    ("p", (
        "Modern iterative multi-hop frameworks relax static one-shot retrieval by weaving retrieval actions dynamically into "
        "sequential natural-language reasoning trajectories:"
    )),
    ("bullet", "Interleaved Retrieval Chain-of-Thought (IRCoT; Trivedi et al., 2023):", (
        "Designed specifically for multi-step QA over HotpotQA, 2WikiMultiHopQA, and MuSiQue, IRCoT alternates step-by-step "
        "between generating one intermediate Chain-of-Thought (CoT) reasoning sentence from the LLM conditioned on the current "
        "evidence pool and issuing that newly authored CoT sentence as the next search query. Newly returned paragraphs are "
        "merged into the prompt pool until the model emits 'So the answer is:' or exhausts max_steps."
    )),
    ("bullet", "Self-Ask (Press et al., 2023):", (
        "Analyzed the 'compositionality gap' wherein LLMs answer atomic sub-facts accurately individually yet fail composite "
        "queries combining them. Self-Ask prompts models to emit explicit follow-up sub-questions ('Follow up: ...') answered "
        "iteratively by external search before aggregating an explicit final answer."
    )),
    ("bullet", "ReAct (Yao et al., 2023):", (
        "Unified free-form Thought traces with discrete environment Action primitives (Search[entity], Lookup[term], Finish[ans]), "
        "enabling dynamic Wikipedia navigation while maintaining human-readable execution logs."
    )),
    ("p", (
        "Despite strong recall improvements over single-pass RAG, IRCoT, Self-Ask, and ReAct share one decisive structural flaw: "
        "all three rely purely on unconstrained autoregressive prompting. First, none decomposes candidate answers into explicit "
        "premise-conclusion graphs capable of isolating missing sub-facts before committing final output strings. Second, under "
        "modern reasoning-enabled APIs (where internal chain-of-thought consumes shared max_tokens limits), tight step budgets "
        "silently clip retrieval query generation—causing premature termination disguised as valid reasoning convergence. Third, "
        "neither IRCoT nor Self-Ask consults an independent discriminative cross-encoder trained explicitly for entailment vs. "
        "contradiction detection, leaving end-users unable to distinguish rock-solid multi-document proofs from plausible hallucinations."
    )),

    ("h1", "2.5 Advanced Retrieval Techniques"),
    ("p", (
        "Modern neural retrieval ecosystems advance along three orthogonal axes: embedding distillation, vector search geometry, "
        "and entropy- or reflection-driven triggering policies. On commodity CPUs, distilled MiniLM architectures (Wang et al., "
        "2020; all-MiniLM-L6-v2) compress deep self-attention transformers into 6-layer 384-dimensional encoders offering <12 ms "
        "query encoding overhead. For higher semantic capacity, BAAI/bge-base-en-v1.5 (Xiao et al., 2024) trains 768-dimensional "
        "representations via RetroMAE masked autoencoding paired with asymmetric instruction query prefixes and hard-negative "
        "contrastive mining. Exact vector similarity over thousands of candidate vectors executes seamlessly in FAISS (Johnson et al., "
        "2021) using flat inner-product indices (IndexFlatIP) requiring zero quantization loss."
    )),
    ("p", (
        "Beyond retriever backbones, two prominent adaptive architectures address when to retrieve during decoding:"
    )),
    ("bullet", "FLARE — Forward-Looking Active Retrieval (Jiang et al., 2023):", (
        "Generates provisional future sentences iteratively; whenever any generated token exhibits probability below threshold "
        "theta_prob, FLARE masks low-confidence spans and queries the search engine with the uncertain draft sentence, then "
        "regenerates grounded output."
    )),
    ("bullet", "Self-RAG — Self-Reflective RAG (Asai et al., 2024):", (
        "Fine-tunes dedicated special reflection tokens ([Retrieve], [IsRel], [IsSup], [IsUse]) directly into a Llama-style "
        "generator via GPT-4 critic distillation so the decoder emits self-critiques inline during segment beam search."
    )),
    ("p", (
        "Both FLARE and Self-RAG couple verification decisions closely to parametric model log-probabilities or costly task-"
        "specific generator fine-tuning, making them inapplicable when querying frozen black-box or hosted instruction APIs "
        "such as Groq-hosted openai/gpt-oss-20b that omit full token logprob vectors. Furthermore, neither system builds an "
        "explicit dependency DAG bounding final conclusion certainty by its weakest retrieved atomic premise, nor exposes "
        "hard emergency caps covering API dollars, CPU cross-encoder counts, and wall-clock execution latency simultaneously."
    )),

    ("h1", "2.6 Related Research Papers"),
    ("p", (
        "Alongside retrieval advances, three research streams—multi-hop benchmark design, fine-grained NLI fact checking, and "
        "statistical uncertainty calibration—provide the rigorous mathematical scaffolding behind E-RAG Adaptive:"
    )),
    ("bullet", "Multi-Hop QA Benchmark Engineering (Table 2.3):", (
        "Yang et al. (2018) introduced HotpotQA with 113k crowdsourced questions paired with sentence-level supporting-fact "
        "annotations across bridge and comparison categories amid 10 distractor paragraphs. Ho et al. (2020) constructed "
        "2WikiMultiHopQA using structured Wikipedia-Wikidata triples to eliminate shortcut reasoning heuristics inside HotpotQA "
        "and expand compositional/inference reasoning types. Trivedi et al. (2022) designed MuSiQue by bottom-up composition of "
        "connected single-hop QA graphs (2 to 4 hops amid 20 distractor passages), proving that models cannot bypass genuine "
        "bridge reasoning on disconnected distractor pools."
    )),
    ("bullet", "Atomic Fact Verification (FEVER, FActScore, DeBERTa-v3 NLI):", (
        "Thorne et al. (2018) codified three-class document entailment labeling (SUPPORTED, REFUTED, NOT ENOUGH INFO) in FEVER. "
        "Min et al. (2023) established through FActScore that grading monolithic paragraphs hides subtle entity errors unless "
        "long generations are decomposed into atomic minimal facts verified individually—though atomic lists lack explicit "
        "dependency edges between prerequisite bridge facts and final answer spans. At the scoring layer, He et al. (2023) "
        "proposed DeBERTaV3 utilizing ELECTRA-style replaced-token detection and disentangled relative position attention, which "
        "Laurer et al. (2024) trained across multi-genre NLI corpora (cross-encoder/nli-deberta-v3-base) delivering sharp "
        "premise-hypothesis contradiction and entailment discrimination. Crucially, joint transformer cross-attention excels "
        "at catching subtle entity or negation mismatches when premises stay concise, motivating localized sliding-window slicing."
    )),
    ("bullet", "Calibration, Self-Consistency & Selective Prediction:", (
        "Guo et al. (2017) demonstrated severe softmax overconfidence in modern neural classifiers and formalized Expected "
        "Calibration Error (ECE) over M confidence histogram bins B_m (Equation 2.3) alongside quadratic Brier scoring (Eq. 2.4). "
        "Wang et al. (2023) introduced Self-Consistency decoding—sampling k diverse reasoning chains and taking majority consensus—"
        "while Geifman and El-Yaniv (2017) formalized selective classification risk-coverage trade-offs (Eq. 2.5) enabling "
        "high-stakes systems to reject ambiguous inputs cleanly:"
    )),
    ("eq", ("ECE = sum_{m=1}^{M} ( |B_m| / N ) * | acc(B_m) - conf(B_m) |", "(2.3)")),
    ("eq", ("Brier(p, y) = (1 / N) * sum_{i=1}^{N} ( p_i - y_i )^2", "(2.4)")),
    ("eq", ("Risk(g | cov = c) = E[ Loss(f(x), y) | g(x) = 1 ],    where P(g(x) = 1) = c", "(2.5)")),
    ("p", (
        "Mathematically, Equations (2.3)-(2.5) decouple two distinct reliability objectives frequently conflated in prior QA "
        "studies. Low Expected Calibration Error ensures that when a system emits a numerical confidence score p, empirical "
        "accuracy across queries falling within bin B_m closely matches p—preventing confident guessing on missing hops. Meanwhile, "
        "selective risk-coverage minimization guarantees that raising the abstention threshold monotonically reduces risk across "
        "the retained answered fraction. Combining selective gating with atomic NLI verification ensures only well-grounded chains "
        "reach downstream human operators while ambiguous distractors trigger inspectable 'unknown' exits."
    )),
    ("table", "Table 2.3: Structural Taxonomy of Standard Multi-Hop QA Benchmarks Used in Literature",
     ["Benchmark Dataset", "Primary Authors & Year", "Paras / Q", "Hop Depth", "Reasoning Modalities Covered"],
     [
         ["HotpotQA (Distractor)", "Yang et al., EMNLP 2018", "10 (2 gold)", "2 hops", "Entity bridge & attribute comparison"],
         ["2WikiMultiHopQA", "Ho et al., COLING 2020", "10 (2-4 gold)", "2 - 4 hops", "Compositional, comparison, inference, bridge"],
         ["MuSiQue (Answerable)", "Trivedi et al., TACL 2022", "20 (2-4 gold)", "2 - 4 hops", "Connected multi-hop DAG compositions"],
     ],
     [1.55, 1.45, 0.90, 0.90, 1.95]),
    ("table", "Table 2.4: Foundational Verification & Calibration Methodologies Surveyed in Section 2.6",
     ["Methodology / Study", "Core Mechanism Introduced", "Direct Relevance & Limitation for E-RAG"],
     [
         ["FEVER (Thorne et al., 2018)", "3-class wiki entailment verification benchmark", "Formalizes SUPPORTED/REFUTED/NEI taxonomy"],
         ["FActScore (Min et al., 2023)", "Atomic claim decomposition before verification", "Avoids holistic paragraph dilution; lacks DAG edges"],
         ["DeBERTaV3 NLI (He/Laurer 2023-24)", "Disentangled attention + ELECTRA pretraining", "Backbone cross-encoder; sensitive to distractor noise"],
         ["Guo ECE / Brier (2017)", "Histogram bin calibration & proper scoring", "Exposes EM=0.45 @ conf=1.0 RAG overconfidence"],
         ["Self-Consistency (Wang et al., 2023)", "Consensus voting over k sampled CoT traces", "Improves stability; high API cost if run statically"],
         ["Selective Risk (Geifman/El-Yaniv 2017)", "Abstention gate parameterized by risk-coverage", "Motivates Selective EM & theta_abs abstention cutoff"],
     ],
     [1.75, 2.30, 2.70]),

    ("h1", "2.7 Comparative Literature Analysis"),
    ("p", (
        "Table 2.1 synthesizes architectural properties across seven landmark frameworks compared directly against E-RAG "
        "Adaptive along four engineering axes: retrieval triggering mechanism, independent verification arbitrator, formal "
        "dependency modeling, and runtime resource governance. While classical sparse and static neural indices prioritize low-"
        "latency single-shot retrieval, interactive loops trade extra tokens for multi-document recall; only E-RAG Adaptive pairs "
        "profiled iterative retrieval with external cross-encoder DAG gating and explicit marginal-utility caps."
    )),
    ("table", "Table 2.1: Comparative Architectural Analysis of Existing RAG Literature vs. E-RAG",
     ["Framework / Authors", "Retrieval Policy", "Verification Arbitrator", "Dependency DAG", "Budget Control"],
     [
         ["BM25+ (Lv & Zhai, 2011)", "Single sparse lexical pass", "None", "No", "Static top-k"],
         ["Standard RAG (Lewis et al., 2020)", "Static dense top-k", "None", "No", "Static top-k"],
         ["IRCoT (Trivedi et al., 2023)", "Interleaved CoT steps", "None", "No", "Fixed max_steps"],
         ["Self-Ask / ReAct (2023)", "Sub-query / tool loops", "None", "Implicit text", "Step cap"],
         ["FLARE (Jiang et al., 2023)", "Token-entropy active", "Generator logprobs", "No", "Prob gate"],
         ["Self-RAG (Asai et al., 2024)", "Fine-tuned reflection tokens", "Parametric self-tag", "No", "Beam/depth"],
         ["E-RAG Adaptive (Proposed)", "Query-profiled + EIG hops", "External DeBERTa-v3 NLI", "Yes (Weakest-Link)", "Marginal ROI + Hard Caps"],
     ],
     [1.65, 1.35, 1.35, 1.15, 1.25]),

    ("h1", "2.8 Limitations of Existing Systems"),
    ("p", (
        "Deep empirical diagnosis across prior multi-hop frameworks isolates four persistent failure phenotypes (Table 2.2) "
        "that explain why high raw retriever similarity fails to guarantee calibrated user answers. Crucially, these four "
        "phenotypes interact multiplicatively: unverified chain drift amplifies uniform over-sampling cost by exploring off-topic "
        "branches, whereas extreme overconfidence hides shortcut stops behind pseudo-deterministic emission."
    )),
    ("table", "Table 2.2: Systemic Failure Phenotypes Observed in Existing RAG Frameworks",
     ["Failure Phenotype", "Primary Affected Systems", "Root Algorithmic Cause", "Downstream Impact"],
     [
         ["Unverified Chain Drift", "IRCoT, ReAct, Self-Ask", "Early speculative entity hypothesis guides Hop-1 search", "Cascading off-topic distractors & hallucinated spans"],
         ["Shortcut Premature Stop", "Standard RAG, FLARE", "Surface entity overlap triggers Hop-0 answer emission", "Low All-Gold recall (13.5-55.3% on MuSiQue/2Wiki)"],
         ["Extreme Overconfidence", "IRCoT, Instruction LLMs", "Binary completion emits conf=1.0 even on misses", "Severe ECE miscalibration (0.348-0.395 on Hotpot/MuSiQue)"],
         ["Uniform Over-Sampling", "Static Self-Consistency", "Fixed k=5 samples + hops executed on trivial queries", "Excessive token bill ($1.008/1k) and slow CPU latency"],
     ],
     [1.45, 1.35, 1.95, 2.00]),
    ("p", (
        "In addition to algorithmic drift and overconfidence, audited literature benchmarks suffer from two recurring experimental "
        "artifacts: (1) Cross-Passage Premise Splitting, wherein single-paragraph entailment verifiers systematically classify "
        "compositional answers requiring two documents as ungrounded neutral spans; and (2) Inconsistent Baseline Token Accounting, "
        "wherein modern hidden-reasoning APIs consume silent scratchpad tokens inside small fixed max_tokens budgets unless "
        "parity caps are deliberately raised. Resolving both evaluation confounds is essential before reliable system comparisons "
        "can be claimed."
    )),

    ("h1", "2.9 Identified Research Gaps"),
    ("p", (
        "Reconciling the strengths of iterative retrieval with atomic verification reveals three distinct methodological gaps "
        "left unaddressed in surveyed literature—each forming a primary engineering axis in E-RAG Adaptive:"
    )),
    ("bullet", "Gap 1 — Absence of Structural Weakest-Link Dependency Graphs:", (
        "Iterative CoT systems generate free-form prose chains without structuring answer-bearing conclusions into a cycle-free "
        "DAG where any unverified upstream bridge claim strictly bounds downstream confidence monotonically."
    )),
    ("bullet", "Gap 2 — Fragile Raw NLI Scoring Over Distractor-Rich Encyclopedic Paragraphs:", (
        "Evaluating DeBERTa-v3 naively across multi-sentence Wikipedia articles produces destructive contradiction false "
        "positives from unrelated background entities while systematically failing multi-passage compositional joins."
    )),
    ("bullet", "Gap 3 — Decoupled Verification and Cost Governance Under Commodity Compute Constraints:", (
        "Literature lacks a unified marginal-utility controller allocating fast-path exits, conditional self-consistency, and "
        "emergency ceilings dynamically across both hosted API tokens and local CPU NLI workloads."
    )),
    ("p", (
        "Additionally, across experimental methodology papers, inconsistent baseline decoding ceilings (such as token truncation "
        "on modern hidden-reasoning APIs) and unstandardized calibration scoring on abstained predictions underscore the necessity "
        "for strict shared-harness parity and cryptographic configuration locking prior to large-scale comparison. Table 2.5 "
        "summarizes how each diagnosed gap maps directly onto targeted architectural mechanisms verified later in Chapters 3 and 4."
    )),
    ("table", "Table 2.5: Mapping Literature Research Gaps onto E-RAG Adaptive Architectural Solutions",
     ["Identified Literature Gap", "Canonical Symptom in Prior Work", "E-RAG Adaptive Design Solution"],
     [
         ["Gap 1: Flat CoT Dependencies", "Final guess ignores broken intermediate hops", "AdaptiveBeliefGraph weak-parent clamping (Eq. 3.4)"],
         ["Gap 2a: Distractor NLI Noise", "Unrelated same-article clauses veto true claims", "Entity/negation scoping + same-passage masking"],
         ["Gap 2b: Split Multi-Doc Premise", "Single-passage NLI marks bridge joins Neutral", "Synthetic joint_{claim_id} cross-passage pairs"],
         ["Gap 3: Static Compute / Caps", "Uniform k=5 sampling wastes $1.008/1k queries", "QueryProfile + Hop-0 exit + Marginal ROI gate"],
         ["Parity: F-07 & AUROC Bias", "256-tok truncation & conf=1.0 on 'unknown'", "768-tok IRCoTControlledRunner + conf=0.0 gate"],
     ],
     [1.75, 2.35, 2.65]),

    ("h1", "2.10 Literature Review Summary"),
    ("p", (
        "This chapter traced progression from BM25+ lexical scoring and DPR/RAG single-pass neural retrieval through iterative "
        "IRCoT, ReAct, Self-Ask, FLARE, and Self-RAG pipelines, integrating FEVER/FActScore atomic verification and Guo/Geifman "
        "calibration metrics. Across three major multi-hop QA corpora (HotpotQA, 2WikiMultiHopQA, MuSiQue), surveyed baselines "
        "consistently face a stark completeness-reliability-cost trilemma: single-pass search loses downstream bridge evidence, "
        "unverified CoT amplifies drift and severe overconfidence, and static verification explodes API costs."
    )),
    ("p", (
        "Comparative analysis confirms that parametric generator probabilities alone (FLARE) or monolithic fine-tuned reflection "
        "tags (Self-RAG) cannot provide trustworthy external grounding when deployed against black-box or reasoning-budgeted hosted "
        "APIs. Meanwhile, unguarded application of cross-encoder NLI over encyclopedic articles introduces contradiction false "
        "positives unless scoped cleanly by entity alignment, sentence-local negation checks, and cross-passage concatenation."
    )),
    ("p", (
        "Crucially, closing these three research gaps simultaneously demands decoupling fluent generation from an external "
        "DeBERTa-v3 cross-encoder DAG verifier equipped with weakest-link parent propagation, entity/negation conflict guards, "
        "cross-passage joint synthesis concatenation, and marginal-utility budget control over locked runtime limits. Chapter 3 "
        "formalizes how E-RAG Adaptive translates each architectural requirement into modular production Python software."
    )),
]

CHAPTER_3 = [
    ("h1", "3.1 Proposed System Overview"),
    ("p", (
        "Adaptive Epistemic Retrieval-Augmented Generation (E-RAG Adaptive) transforms open-domain multi-hop QA from unverified "
        "autoregressive chain prompting into a deterministic closed-loop neuro-symbolic state machine. Rather than accepting "
        "single-shot answers or monolithic CoT text directly, E-RAG treats an initial draft strictly as an unverified hypothesis "
        "subject to atomic claim decomposition, cycle-checked DAG linkage, cross-encoder NLI premise scoring, weakest-link "
        "confidence clamping, and expected-information-gain (EIG) targeted follow-up retrieval."
    )),
    ("p", (
        "Methodologically, the production architecture implemented across 10 modular Python modules inside src/adaptive/ "
        "advances substantially beyond the early research prototype preserved in src/systems/erag.py and src/systems/memory.py. "
        "Whereas prototype src/systems/memory.py maintained an episodic BeliefMemory buffer (theta_mem = 0.75, w_mem = 0.5) "
        "without centralized resource bounds or multi-passage contradiction scoping, the production src/adaptive/ engine enforces "
        "per-question isolated indexing, explicit cycle rejection (CycleDetectedError), cross-passage joint verification, "
        "3-layer contradiction filtering, and centralized 10-dimension EmergencyCeilings governance in AdaptiveBudgetManager."
    )),

    ("h1", "3.2 E-RAG System Architecture"),
    ("p", (
        "As depicted in Figure 3.1, end-to-end inference unfolds across four tightly coupled feedback stages orchestrated by "
        "AdaptiveERAGEngine (src/adaptive/engine.py): Stage I (Zero-API Query Profiling & Soft Budgeting) parses entity typology "
        "in <1 ms to set initial retrieval fan-out k_0 and soft operating tiers; Stage II (Retrieval & Draft Synthesis) queries "
        "a strictly isolated per-question index and elicits an initial draft A_0; Stage III (Epistemic DAG & Dual-Granularity "
        "NLI Verification) decomposes A_0 into atomic claims, verifies 2-sentence windows plus cross-passage joint pairs via "
        "local CPU DeBERTa-v3 with contradiction guards, and clamps effective confidence topologically; and Stage IV (Marginal-"
        "Utility Adaptive Loop) either exits early at Hop 0 (eff >= 0.80), fires targeted EIG or lexical-fallback bridge probes "
        "up to max_reasoning_hops = 4, invokes conditional self-consistency within [0.35, 0.80], or abstains safely."
    )),
    ("fig", r"d:\erag\research\paper\figures\fig1_architecture.png",
     "Figure 3.1: Four-Stage Closed-Loop Architecture of E-RAG Adaptive Integrating Query Profiling, Cross-Encoder "
     "NLI Epistemic DAG Verification, and Marginal-Utility Control.", 6.05),

    ("h1", "3.3 Dataset Description"),
    ("p", (
        "All benchmark inputs traverse strict dataset normalization adapters inside src/adaptive/datasets.py supporting three "
        "canonical multi-hop distractor QA corpora: (1) HotpotQA Distractor (10 candidate Wikipedia paragraphs per question, "
        "2 gold supporting passages across bridge and comparison reasoning types); (2) 2WikiMultiHopQA (10 paragraphs per question, "
        "2-4 gold supporting titles enforcing compositional, comparison, inference, and bridge-comparison chains); and "
        "(3) MuSiQue Answerable (20 candidate paragraphs per question spanning deeper 2-to-4-hop connected factual subgraphs). "
        "Table 3.5 documents the standardized internal NormalizedExample and NormalizedParagraph schemas emitted uniformly "
        "regardless of raw JSON dialect."
    )),
    ("table", "Table 3.5: Normalized Dataset Ingestion Contract Implemented in src/adaptive/datasets.py",
     ["Schema Structure", "Typed Fields Enforced by Adapter", "Reproducibility / Leakage Invariant"],
     [
         ["NormalizedParagraph", "passage_id ('{ds}:{qid}:p{idx}'), title, sentences, text", "Prevents title collisions (MuSiQue duplicates)"],
         ["NormalizedExample", "dataset, qid, question, gold_answer, supporting_titles, paragraphs", "Gold labels segregated strictly outside index"],
         ["to_retriever_paragraphs()", "Returns ONLY {title, text, sentences, passage_id, dataset, qid}", "Raises/excludes is_supporting & gold_answer"],
         ["corpus_sha256()", "SHA-256 hex digest of sorted canonical {passage_id, text}", "Cryptographically certifies identical distractor pool"],
     ],
     [1.45, 2.75, 2.55]),

    ("h1", "3.4 Document Ingestion Pipeline"),
    ("p", (
        "Raw benchmark JSON datasets enter execution exclusively through HotpotQAAdapter, TwoWikiMultiHopQAAdapter, and "
        "MuSiQueAdapter (Figure 3.2). HotpotQA supplies contexts as paired [title, sentence_list] arrays; 2WikiMultiHopQA extends "
        "these with structured question type metadata; and MuSiQue represents contexts inside paragraphs[{title, paragraph_text, "
        "is_supporting}] dictionaries, which MuSiQueAdapter splits conservatively into sentence lists via split_sentences_conservative(). "
        "Crucially, to honor strict factual accuracy regarding implemented code, no external OCR engines, PDF parsers, or web-"
        "scraping ingestion connectors exist inside this repository; all ingestion operates strictly on curated benchmark JSON splits."
    )),
    ("fig", r"d:\erag\research\paper\figures\fig_ingestion_retrieval_pipeline.png",
     "Figure 3.2: Leakage-Free Ingestion, Normalization, Dual-Backbone Indexing, Sliding-Window Chunking, and "
     "Deterministic Caching Pipeline Implemented in E-RAG.", 6.05),

    ("h1", "3.5 Data Preprocessing"),
    ("p", (
        "Consistent text formatting guarantees parity across retrievers and answer scorers. Inside paragraphs_from_item "
        "(src/retrieval/index.py) and NormalizedParagraph.text (src/adaptive/datasets.py), passage strings follow the canonical "
        "concatenation schema '{title}. ' + ' '.join(sentences). Because raw MuSiQue entries store unsegmented paragraph blocks "
        "rather than pre-split sentence arrays, split_sentences_conservative() protects abbreviations ('Dr.', 'Mr.', 'U.S.', "
        "'vs.') and decimal expressions before yielding atomic sentence units. During sparse lexical indexing, BM25Retriever._tokenize() "
        "lowercases strings and extracts alphanumeric tokens via regex r'\\w+'. For NLI cross-encoding, NLI.verify() appends "
        "terminal punctuation if omitted by LLM claim decomposition and removes meta-prefix noise such as 'Answer:' discovered "
        "during Phase 7 diagnostics. During final answer grading (src/eval/metrics.py), normalize_answer() uniformly lowercases "
        "strings, deletes punctuation, strips English articles ('a', 'an', 'the'), and collapses spaces for both E-RAG and IRCoT."
    )),
    ("p", (
        "To eliminate silent dataset contamination across benchmarks, every NormalizedExample hashes permitted passage identifiers "
        "and normalized texts using SHA-256 (corpus_sha256()), verifying pre- and post-indexing identity alongside runtime assertions "
        "blocking access to gold_answer strings or is_supporting indicators prior to answer commit."
    )),

    ("h1", "3.6 Text Chunking Techniques"),
    ("p", (
        "Naive fixed-token overlapping chunking frequently slices multi-clause Wikipedia biographies mid-sentence, stranding "
        "anaphoric pronouns ('he', 'the structure') away from antecedent proper nouns. E-RAG avoids mid-sentence fractures "
        "through an asymmetric Dual-Granularity Chunking strategy tuned individually to retrieval vs. verification:"
    )),
    ("bullet", "Coarse Granularity (Paragraph-Level Indexing):", (
        "Retrieval stores index whole Wikipedia paragraphs (3-8 sentences per passage) preserving document titles as anchor "
        "headers so dense bi-encoders and BM25+ capture full entity topology without diluting passage context."
    )),
    ("bullet", "Fine Granularity (Sliding 2-Sentence & Single-Sentence NLI Windows):", (
        "Inside src/epistemic/nli.py, NLI._windows(sentences, title, w=2) constructs overlapping 2-sentence premises prefixed "
        "by article title ('{title}: {s_i} {s_{i+1}}') truncated strictly at max_length = 512 tokens via DeBERTa's tokenizer. "
        "Evaluating 6-to-8-sentence biographical paragraphs holistically dilutes attention weights across unrelated background facts; "
        "localized two-sentence windows preserve adjacent pronoun antecedents while sharply isolating atomic predicates. "
        "Whenever all 2-sentence windows yield neutral scores on a candidate claim, Exp B rescue evaluates individual single-"
        "sentence slices (w = 1) strictly for entailment (keeping 2-sentence contradiction maxima untouched) to overcome cross-"
        "attention dilution discovered on '10 Hudson Yards' and 'Hugo Carvana' during Phase 7."
    )),

    ("h1", "3.7 Embedding Generation"),
    ("p", (
        "Dense vector embeddings execute locally on CPU via the Embedder class in src/retrieval/index.py wrapping "
        "SentenceTransformers. To evaluate retrieval sensitivity systematically, two dense embedding backbones are benchmarked "
        "independently alongside sparse BM25+: (1) sentence-transformers/all-MiniLM-L6-v2 generating compact 384-dimensional "
        "float32 vectors (batch_size = 64, normalize_embeddings = True, 2.04 s cold load, +111.5 MB RAM); and (2) BAAI/bge-base-en-v1.5 "
        "producing richer 768-dimensional float32 representations (2.67 s cold load, +426.4 MB RAM). Embedder.format_query() "
        "automatically prepends model-specific asymmetric prompts ('Represent this sentence for searching relevant passages: ' "
        "for BGE queries; 'query: ' / 'passage: ' prefixes when configured with E5 models) and caches encoded float32 unit "
        "vectors inside an in-memory memo dictionary (self.memo) so repeated follow-up bridge queries incur zero neural recomputation."
    )),
    ("p", (
        "Enforcing L2 normalization at encode time restricts all document and query representations onto the d-dimensional unit "
        "hypersphere (||x||_2 = 1.0), eliminating scalar magnitude bias across varying Wikipedia paragraph lengths during nearest-"
        "neighbor similarity computation."
    )),

    ("h1", "3.8 Vector Database Integration"),
    ("p", (
        "For vector similarity search, NormalizedRetrieverFactory instantiates isolated per-question in-memory FAISS "
        "faiss.IndexFlatIP(dim) indices over L2-normalized float32 passage matrices X in R^(M x dim) (M = 10 for HotpotQA/"
        "2Wiki; M = 20 for MuSiQue). Because every row vector satisfies ||x_i||_2 = 1, IndexFlatIP computes exact cosine "
        "similarity (<q, x_i>) with zero HNSW or IVF approximation loss—adding just 266.2 ms (MiniLM) or 1,488.6 ms (BGE) "
        "index construction latency on CPU. Pooled-corpus utility helpers additionally deduplicate identical paragraphs using "
        "MD5(title || text) keys inside build_pooled(). Strictly reflecting repository implementation, no external persistent "
        "vector database servers (such as Qdrant, Milvus, or Chroma services) are deployed; instead, E-RAG integrates local "
        "CPU FAISS indices with SQLite persistence (CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT) inside "
        "results/cache.sqlite) and NLI pickle memoization (results/nli_memo.pkl), as cataloged in Table 3.6."
    )),
    ("table", "Table 3.6: Implemented Indexing & Persistent Deterministic Cache Stores in E-RAG",
     ["Storage Component", "Implementation Module & File", "Indexing / Hashing Mechanism", "Verified Telemetry / Footprint"],
     [
         ["FAISS Vector Index", "src/retrieval/index.py (IndexFlatIP)", "Normalized float32 cosine dot-product per Q", "11.9 ms (MiniLM) / 81.3 ms (BGE) query"],
         ["BM25+ Lexical Index", "src/retrieval/index.py (BM25Plus)", "Lowercase \\w+ tokenization; TF lower-bound", "0.45 ms build / 0.15 ms query (+1.2 MB)"],
         ["SQLite LLM Cache", "src/llm/client.py (results/cache.sqlite)", "SHA-256(ns, model, msgs, temp, tokens, idx)", "11,802 completions cached (<0.5 ms hit)"],
         ["NLI Pair Memo", "src/epistemic/nli.py (nli_memo.pkl)", "MD5(claim || premise_window_text)", "12,996 premise-claim scores memoized"],
     ],
     [1.35, 1.85, 1.80, 1.75]),

    ("h1", "3.9 Semantic Retrieval"),
    ("p", (
        "Before emitting Hop-0 retrieval calls, QueryAnalyzer (src/adaptive/query_analyzer.py) profiles each incoming question "
        "deterministically using regex named-entity extraction, 24 hardcoded BRIDGE_RELATIONS phrases ('directed by', "
        "'screenwriter', 'headquarters', 'successor', 'located in', 'nationality of'), and 22 COMPARISON_WORDS ('same', "
        "'both', 'older', 'more', 'younger', 'distinct'). Based on entity count |E|, reasoning type ('direct', 'bridge', "
        "'comparison', 'compositional'), bridge risk r_b in [0, 1], and lexical ambiguity a_q in [0, 1], Equation (3.1) assigns "
        "dynamic initial retrieval fan-out k_0 across {1, 2, 3, 4}, preserving shallow retrieval (k_0 = 1) for atomic queries "
        "while provisioning deeper recall (k_0 = 3 or 4) for multi-entity comparisons."
    )),
    ("p", (
        "Concurrently, AdaptiveBudgetManager computes initial epistemic uncertainty U_0 in [0, 1] (Eq. 3.6) to select the soft "
        "operating budget tier ('low', 'medium', or 'high') documented in Table 3.8 prior to launching search(query, k) on either "
        "sparse BM25Retriever or dense FAISS IndexFlatIP."
    )),

    ("h1", "3.10 Retrieval Enhancement Mechanisms"),
    ("p", (
        "Whenever initial Hop-0 draft verification leaves critical graph claims below theta_gap = 0.60, "
        "AdaptiveRetrievalController (src/adaptive/retrieval_controller.py) engages three synergistic retrieval enhancement mechanisms:"
    )),
    ("bullet", "1. Expected Information Gain (EIG) Bridge Probe Generation:", (
        "Selects the lowest-confidence critical claim node with minimal unresolved dependency order and prompts the LLM "
        "strictly for distinct follow-up entity queries targeting missing predicate information rather than repeating keywords."
    )),
    ("bullet", "2. Deterministic Lexical Bridge Fallback (_formulate_bridge_fallback_query):", (
        "When LLM probe generation yields empty strings or misses entities, deterministic regex extraction joins capitalized "
        "entities from the unresolved ClaimNode with question predicate stems as an immediate fallback search query."
    )),
    ("bullet", "3. Passage-Hash Deduplication & Novelty-Filtered Pool Expansion:", (
        "Candidate passages returned by subsequent hops are screened against SHA-256 text hashes and already-indexed titles "
        "(respecting emergency cap max_pool_size = 15), halting immediately via 'no_new_evidence' or 'redundancy_stop' if "
        "novelty falls below 1 - redundancy_threshold."
    )),
    ("p", (
        "Importantly, AdaptiveRetrievalController decouples candidate query formulation cleanly from emergency bounds: "
        "remaining_pool_capacity and hop limits are queried dynamically from AdaptiveBudgetManager, preventing localized search "
        "heurisitics from exceeding global API, NLI pair, or memory envelopes even on adversarial 20-paragraph MuSiQue examples."
    )),

    ("h1", "3.11 Context Construction"),
    ("p", (
        "Context assembly bridges raw passage retrieval with both LLM synthesis and cross-encoder premise verification. For "
        "LLM prompt construction (src/llm/prompts.py), deduplicated passages from pool P are formatted in rank order as "
        "'[{rank}] {title}: {text}' up to the operating context budget, preserving top-ranked entity centrality while strictly "
        "excluding gold labels, dataset provenance keys, or supporting-fact booleans. Preserving deterministic passage ordering "
        "ensures temperature = 0.0 drafts remain reproducible across local FAISS/BM25+ index evaluations."
    )),
    ("p", (
        "For atomic compositional verification (_verify_compositional_claims inside src/adaptive/engine.py), EvidenceEvaluator "
        "constructs synthetic Joint Cross-Passage Contexts (labeled 'joint_{claim_id}'): pairing the top-scoring entailment/entity "
        "sentence window from passage A directly alongside the top complementary window from distinct passage B bounded safely "
        "within DeBERTa's 512-token input limit. Concatenating separated bridge clauses into a single joint cross-attention input "
        "resolves multi-document premise splitting while leaving contradiction guards isolated within their original source paragraphs."
    )),

    ("h1", "3.12 LLM Integration"),
    ("p", (
        "Every generative call across Hop-0 drafting, atomic claim decomposition, EIG bridge query synthesis, and conditional "
        "self-consistency routes uniformly through the LLM wrapper and Tracker telemetry accumulator in src/llm/client.py. "
        "Inference targets Groq's openai/gpt-oss-20b endpoint configured cleanly with reasoning_effort = 'low', deterministic "
        "decoding temperature = 0.0 (temperature = 0.7 reserved strictly for diversity sampling inside conditional SC), "
        "max_tokens = 1024, and timeout = 30.0 s wrapped in automatic exponential retry backoff on transient rate limits. Every "
        "response payload is keyed by full 64-character SHA-256 digest over {namespace, model, messages, temperature, max_tokens, "
        "reasoning_effort, sample_idx} inside results/cache.sqlite, computing real-time prompt ($0.15/1M) and completion "
        "($0.60/1M) token cost via Tracker (recording calls, in_tokens, out_tokens, and cumulative api_lat seconds)."
    )),
    ("p", (
        "Keeping reasoning_effort = 'low' paired with max_tokens = 1024 ensures internal chain-of-thought reasoning spans never "
        "starve final claim decomposition JSON or concise answer spans, directly preventing the F-07 truncation pathology."
    )),

    ("h1", "3.13 Response Generation"),
    ("p", (
        "Rather than streaming speculative tokens straight to end users, AnswerAbstentionController (src/adaptive/answer.py) gates "
        "final response emission behind topological belief aggregation using three strict sequential policies: (1) Hard Contradiction "
        "Veto: returns 'unknown' ('abstained_contradiction_veto') if any answer-critical node exhibits entity-grounded contradiction "
        "exceeding theta_contradiction = 0.80; (2) Dependency Completeness Guard: returns 'unknown' ('abstained_missing_dependency') "
        "whenever missing_deps = True flags an orphaned unlinked prerequisite; and (3) Epistemic Sufficiency Gate: returns "
        "'unknown' ('abstained_low_confidence') whenever weakest-link effective confidence eff(v_ans) falls below theta_abs = 0.40. "
        "Queries clearing all three barriers emit crisp normalized answer spans stripped of verbose hedging, while also archiving "
        "raw pre-gate draft_answer strings inside predictions.jsonl to support lossless post-hoc abstention auditing (Chapter 5)."
    )),

    ("h1", "3.14 Algorithms and Mathematical Formulations"),
    ("p", (
        "Five exact mathematical expressions govern query profiling, log-odds evidence pooling, sigmoid belief normalization, "
        "topological weakest-link propagation, and marginal epistemic utility stopping inside E-RAG Adaptive:"
    )),
    ("eq", (
        "k_0(q) = 4 if comp/compo or (bridge & a_q>0.5); 3 if bridge & a_q<=0.5; 1 if direct(|E|=1, r_b<0.25, a_q<=0.65); else 2", "(3.1)"
    )),
    ("eq", (
        "L_raw(v) = clip( L_0 + sum_{e in Sup(v)} w_s * p_ent(e, v) - sum_{e in Con(v)} w_c * p_con_eff(e, v), -6.0, +6.0 )", "(3.2)"
    )),
    ("eq", ("conf(v) = sigma(L_raw(v)) = 1 / (1 + exp(-L_raw(v)))", "(3.3)")),
    ("eq", ("eff(v) = min( conf(v),  min_{u in Parents(v)} eff(u) )", "(3.4)")),
    ("eq", ("UtilityRatio = delta_E / (NormalizedOpCost + eps) >= 0.15   AND   delta_E >= 0.03", "(3.5)")),
    ("eq", ("U_0 = min( 1.0,  0.45 * bridge_risk + 0.35 * ambiguity + 0.20 * min(1.0, (est_hops - 1) / 2.0) )", "(3.6)")),
    ("p", (
        "All claim nodes initialize at base prior c_0 = 0.50 (L_0 = 0.0) under frozen logit gains w_s = 1.8, w_c = 2.5, and "
        "clipping bound = 6.0 (configs/adaptive.yaml). Crucially, windows satisfying both p_ent < theta_s (0.50) and p_con_eff < "
        "theta_c (0.50) leave L_raw invariant, avoiding cumulative prior erosion on irrelevant background passages. Structurally, "
        "AdaptiveBeliefGraph validates acyclicity via depth-first traversal whenever any DEPENDS_ON edge is inserted—raising "
        "CycleDetectedError immediately to guarantee well-defined topological ordering from foundational facts up to child answer "
        "claims. Orphaned bridge claims omitted from dependency arrays automatically chain sequentially behind prior premises inside "
        "_populate_graph(), ensuring Equation (3.4) propagates prerequisite weakness faithfully down to final output certainty."
    )),
    ("p", (
        "Moreover, EvidenceEvaluator applies three precision guards before passing p_con_eff into Equation (3.2): explicit "
        "entity token matching preserving numerals (e.g., '10' in '10 Hudson Yards'), sentence-local negation alignment "
        "(_has_relevant_negation), and same-passage background suppression (zeroing secondary window conflict when a co-located "
        "window strongly entails the identical claim). Table 3.1 summarizes canonical belief transitions, and Algorithms 3.1 "
        "and 3.2 specify closed-loop runtime execution and guarded NLI scoring."
    )),
    ("table", "Table 3.1: Canonical Logit-Space Belief Transitions & Weakest-Link Gate Outcomes",
     ["Observed NLI Evidence State", "Raw Logit L_raw", "Local conf(v)", "Effective eff(v)", "Controller Action"],
     [
         ["All windows neutral (<0.50)", "0.00 (no shift)", "0.500", "0.500", "Hold -> Launch Adaptive Hop or EIG probe"],
         ["Strong single-window entail (0.95)", "+1.71 (+1.8*0.95)", "0.847", "min(0.847, par)", "Hop-0 fast exit if parents >= 0.80"],
         ["Same-passage conflict masked", "Sup > 0, eff_con=0", "0.858", "0.858", "Ignore background distractor conflict"],
         ["Weak prerequisite parent (0.32)", "+1.71 on child", "0.847", "0.320 (clamped)", "Abstain ('unknown') via < theta_abs=0.40"],
         ["Entity-grounded contradiction (0.88)", "-2.20 (-2.5*0.88)", "0.100", "0.100 (veto)", "Trigger contradiction veto abstention"],
     ],
     [1.75, 1.25, 0.90, 1.05, 1.80]),
    ("code", "Algorithm 3.1: Closed-Loop E-RAG Adaptive Verification Execution (AdaptiveERAGEngine.run)", [
        "Input: Question q, Per-Example Normalized Index R, Frozen Config C (configs/adaptive.yaml)",
        "1. profile <- QueryAnalyzer.analyze(q); k_0 <- profile.initial_k in {1, 2, 3, 4}",
        "2. Pool P <- sha256_dedup(R.search(q, k=k_0)); Budget <- AdaptiveBudgetManager.allocate_initial_budget()",
        "3. draft <- LLM(q, P, temp=0.0); Claims V <- decompose_claims(q, draft, max_claims=5)",
        "4. G <- AdaptiveBeliefGraph(V, E); run DFS cycle check on DEPENDS_ON edges (CycleDetectedError)",
        "5. verify_evidence_selectively(G, P, window=2, theta_s=0.50, theta_c=0.50) + joint_cross_passage(P)",
        "6. G.update()  # Accumulate Equation (3.2), apply Equation (3.3), propagate weakest-link Equation (3.4)",
        "7. WHILE Budget.within_ceilings() AND stop_reason is None:",
        "     IF eff(v_ans) >= 0.80 AND dep_complete: BREAK ('sufficient_evidence_verified')",
        "     IF MarginalUtility(hop_next) < 0.15 OR gain < 0.03: BREAK ('diminishing_epistemic_returns')",
        "     q_next <- AdaptiveRetrievalController.plan_next_retrieval(G, gaps); P <- P U R.search(q_next)",
        "     re-draft if bridge discovered; run incremental NLI + G.update()",
        "8. IF eff(v_ans) in [0.35, 0.80] AND Budget.can_afford_sc(): conditional_self_consistency(G, k<=5)",
        "9. RETURN AnswerAbstentionController.decide(G, theta_abs=0.40, theta_contradiction=0.80)",
    ]),
    ("code", "Algorithm 3.2: Precision Guarded NLI Evidence Scoring & Safety Filtering (EvidenceEvaluator)", [
        "Input: Claim node v, Candidate pool P, Thresholds (theta_s=0.50, theta_c=0.50)",
        "1. Extract ClaimEntities E(v) via extract_claim_entities(v) preserving numerals (e.g., '10 Hudson Yards')",
        "2. Clean claim text: append terminal '.' if missing; strip 'Answer:' meta-prefixes",
        "3. FOR each passage p in P where (v.id, passage_key(p)) not in verified_pairs:",
        "     w_scores <- DeBERTa_v3.score_windows(v, p, window=2)   # Compute p_ent, p_con per 2-sent slice",
        "     IF max(w_scores.p_ent) < theta_s AND max(w_scores.p_con) < theta_c:",
        "         w_rescue <- DeBERTa_v3.score_windows(v, p, window=1) # Exp B single-sentence neutral rescue",
        "         update p_ent from w_rescue while keeping window=2 contradiction max intact",
        "     IF max(p_con) >= theta_c:",
        "         Check E(v) appearance & _has_relevant_negation() sentence boundary alignment",
        "         Apply same-passage coherence: zero p_con if adjacent window in same p entails >= theta_s",
        "4. IF multi-passage dependencies remain neutral: build joint_{v.id} window pair and re-score p_ent",
        "5. RETURN filtered Sup(v) and Con(v) edge weights to AdaptiveBeliefGraph",
    ]),
    ("table", "Table 3.8: Dynamic Soft Operating Budget Tiers Conditioned on QueryProfile (src/adaptive/budget.py)",
     ["Complexity Tier", "Trigger Condition (QueryProfile)", "Soft LLM Calls", "Soft Ret. Ops", "Soft SC", "Soft NLI Ops"],
     [
         ["low", "direct AND bridge_risk < 0.30 AND est_hops == 1", "2", "2", "1", "6"],
         ["medium", "bridge OR comparison OR est_hops == 2", "5", "3", "3", "16"],
         ["high", "compositional OR est_hops >= 3", "8", "4", "4", "24"],
         ["Hard Ceiling", "Non-negotiable EmergencyCeilings clamp (all tiers)", "12 max", "6 max", "5 max", "40 max"],
     ],
     [0.95, 2.55, 0.82, 0.82, 0.72, 0.89]),

    ("h1", "3.15 Implementation Details"),
    ("p", (
        "Production software modularity segregates responsibilities cleanly across 10 focused files inside src/adaptive/ "
        "alongside cryptographic provenance locking (src/provenance.py). To ensure strict checkpoint resume safety across multi-"
        "hour CPU test sweeps, compute_config_hash() recursively canonicalizes retrieval, model, erag, ircot, nli, memory, "
        "and prompt YAML dictionaries into a 64-character SHA-256 identity string. Active PID lockfiles guard output streams "
        "against simultaneous writes (raising ActiveProcessLockError or StaleLockDetectedError cleanly), while fail-closed "
        "resume guards (IncompatibleResumeError, CorruptedOutputFileError, and LegacyOutputError) forbid mixing mismatched runs."
    )),
    ("p", (
        "Table 3.2 maps every source module in src/adaptive/ to its implemented classes and responsibilities, Table 3.3 records "
        "every frozen hyperparameter locked in configs/adaptive.yaml, Table 3.4 summarizes automated unit test coverage (196/196 "
        "passing post-freeze across 23 test files), and Table 3.7 documents the structured JSON telemetry record exported per query. "
        "Inside src/adaptive/budget.py, the centralized EmergencyCeilings dataclass enforces 10 hard non-negotiable operational "
        "bounds (max_llm_calls = 12, max_total_tokens = 16384, max_api_cost_usd = $0.05, max_retrieval_ops = 6, max_reasoning_hops = 4, "
        "max_pool_size = 15, max_nli_ops = 40, max_sc_samples = 5, max_claims = 5, max_wall_clock_s = 45.0 s), returning "
        "ceiling_breached telemetry snapshots cleanly whenever any limit triggers. In addition, post-execution validation "
        "scripts (scripts/verify_freeze.py) re-verify every locked SHA-256 digest in research/freeze/freeze_manifest.json before "
        "statistical summarization runs execute."
    )),
    ("table", "Table 3.2: Implemented Python Modules & Responsibilities in src/adaptive/",
     ["Module File", "Primary Classes / Functions", "Implemented Architectural Scope"],
     [
         ["query_analyzer.py", "QueryAnalyzer, QueryProfile", "Entity extraction, subtype classification, bridge risk, dynamic k_0"],
         ["datasets.py", "Hotpot/2Wiki/MuSiQueAdapters", "Zero-leakage normalization, SHA-256 corpus hashes, retriever factory"],
         ["graph.py", "AdaptiveBeliefGraph, ClaimNode", "DFS cycle detection, logit updates, topological weakest-link clamping"],
         ["evidence.py", "EvidenceEvaluator", "2-sentence NLI windows, joint passage pairs, 3 contradiction guards"],
         ["reasoning_controller.py", "AdaptiveReasoningController", "EpistemicState tracking & conditional SC within [0.35, 0.80]"],
         ["retrieval_controller.py", "AdaptiveRetrievalController", "Uncovered gap diagnosis, redundancy checks, EIG bridge formulation"],
         ["budget.py", "AdaptiveBudgetManager, EmergencyCeilings", "Marginal ROI gating (0.15 / 0.03) & centralized hard safety bounds"],
         ["answer.py", "AnswerAbstentionController", "Contradiction veto (>0.80), dependency guard & low-conf triage (<0.40)"],
         ["engine.py", "AdaptiveERAGEngine", "Orchestrates full verification loop and exports predictions.jsonl traces"],
         ["ircot_controlled.py", "IRCoTControlledRunner", "F-07 fixed (step_max_tokens=768) fair IRCoT baseline runner"],
     ],
     [1.45, 1.85, 3.45]),
    ("table", "Table 3.3: Immutable Phase 8 Frozen Configuration Parameters (configs/adaptive.yaml)",
     ["Subsystem", "Configuration Key", "Frozen Value", "Operational Role"],
     [
         ["Generator API", "model.name / reasoning_effort", "openai/gpt-oss-20b / low", "Groq endpoint ($0.15/1M in, $0.60/1M out)"],
         ["NLI Verifier", "nli.model / window / batch", "DeBERTa-v3-base / 2 / 16", "CPU local cross-encoder; theta_s=0.50, theta_c=0.50"],
         ["Logit Weights", "epistemic.w_s / w_c / clip", "1.8 / 2.5 / 6.0", "Support & contradiction weights + clipping bound"],
         ["Epistemic Gates", "theta_fast / gap / abs / con", "0.80 / 0.60 / 0.40 / 0.80", "Early-exit, bridge expansion, abstain & veto gates"],
         ["Utility Policy", "min_utility_ratio / min_gain", "0.15 / 0.03", "Marginal epistemic return threshold per hop"],
         ["Hard Ceilings", "calls/tok/hops/pool/nli/time", "12 / 16384 / 4 / 15 / 40 / 45s", "Centralized non-negotiable emergency safety limits"],
         ["IRCoT Control", "step_max_tokens / k / steps", "768 / 3 / 4 (pool_cap=12)", "F-07 un-truncated baseline parity specification"],
     ],
     [1.30, 1.75, 1.75, 1.95]),
    ("table", "Table 3.4: Automated Regression & Provenance Verification Matrix (196/196 Passing)",
     ["Verification Category", "Test Files Audited", "Verified System Invariants"],
     [
         ["Graph & Belief Propagation", "test_graph.py, test_claims.py", "CycleDetectedError enforcement, topological sort, min-parent clamp"],
         ["Contradiction & Dep Policy", "test_conflict_policy.py, test_missing_dependency.py", "Entity/negation guards, background masking, unlinked dep block"],
         ["Budget & Fast Path", "test_adaptive_budget_manager.py, test_smoke_fast_path_safety.py", "Hard emergency ceiling halts, Hop-0 sufficient early exit"],
         ["Determinism & Provenance", "test_batch2a_dedup_and_telemetry.py, test_provenance_and_resume.py", "SHA-256 deduplication, lock handling, checkpoint resume"],
         ["Adapters & Fair Baseline", "test_dataset_adapters.py, test_ircot_controlled.py", "Zero gold-label leakage, F-07 768-token baseline behavior"],
     ],
     [1.50, 2.30, 2.95]),
    ("table", "Table 3.7: Per-Query Audit Telemetry Record Exported to predictions.jsonl",
     ["Logged JSON Field Group", "Concrete Captured Metrics", "Scientific Audit Purpose"],
     [
         ["Identity & Prediction", "qid, dataset, system, draft_answer, prediction, abstained", "Detects valid drafts withheld by NLI gates"],
         ["Epistemic State", "raw_epistemic_confidence, confidence_for_calibration, stop_reason", "Evaluates selective AUROC & stop distributions"],
         ["Retrieval Grounding", "retrieved_titles, pool_size, corpus_sha256, gold_recall, all_gold", "Certifies pool parity and recall completeness"],
         ["Budget & Timing Trace", "llm_calls, in_tokens, out_tokens, api_cost_usd, nli_ops, wall_clock_ms", "Computes Pareto cost and latency breakdown"],
     ],
     [1.45, 2.85, 2.45]),

    ("h1", "3.16 System Workflow and Architecture Diagrams"),
    ("p", (
        "Figures 3.3 and 3.4 illustrate runtime execution through both an authentic frozen Test-400 numerical trace and the "
        "unified controller state machine. On HotpotQA BGE item 5a83172455429954d2e2ec14, initial Hop-0 verification leaves "
        "the answer-bearing composite claim unresolved across split paragraphs until Hop-1 EIG retrieval pulls 'Saward of "
        "Essex' and joint cross-passage concatenation (joint_c2) lifts weakest-link effective confidence to eff(c2) = 0.7937, "
        "committing exact match 'S\u00e6ward' (EM = 1.0). Figure 3.4 depicts the complete AdaptiveBudgetManager state machine "
        "governing Hop-0 fast-path exits, marginal-utility loop continuation, conditional self-consistency, and safety gates."
    )),
    ("fig", r"d:\erag\research\paper\figures\fig_dag_worked_example.png",
     "Figure 3.3: Worked Epistemic Dependency DAG Execution Trace (HotpotQA BGE ID: 5a83172455429954d2e2ec14) "
     "Demonstrating Atomic Premises, Joint Synthesis (joint_c2), and Weakest-Link Gate Commit.", 6.1),
    ("p", (
        "As shown vertically in Figure 3.3, individual premise nodes verify independently via sliding-window scoring before "
        "weakest-link edge propagation (Eq. 3.4) clamps the final conclusion strictly by its lowest-confidence prerequisite "
        "(0.7937), guaranteeing composite answers never inherit false certainty from partially grounded drafts."
    )),
    ("fig", r"d:\erag\research\paper\figures\fig_controller_workflow.png",
     "Figure 3.4: AdaptiveBudgetManager Marginal-Utility Stopping State Machine, Conditional SC Allocation, "
     "and AnswerAbstentionController Decision Hierarchy.", 6.1),
    ("p", (
        "Specifically, Figure 3.4 highlights four primary non-ceiling exit branches emitted into runtime telemetry: "
        "'sufficient_evidence_verified' (immediate Hop-0 fast-path return once all critical claims and parents clear "
        "eff >= 0.80 without contradictions); 'diminishing_epistemic_returns' (marginal epistemic gain falling below 0.03); "
        "'marginal_cost_exceeds_benefit' (utility ratio falling beneath 0.15); and 'no_new_evidence' when follow-up probes "
        "yield already-hashed passages."
    )),
    ("p", (
        "Together, Figures 3.1 through 3.4 trace how every query flows deterministically from normalized dataset ingestion "
        "through local DeBERTa-v3 window scoring, cycle-free dependency gating, conditional consensus refinement inside the "
        "intermediate band [0.35, 0.80], and marginal-utility termination. Chapter 4 presents complete quantitative findings "
        "validating this frozen architecture across 7,200 held-out evaluations."
    )),
]
