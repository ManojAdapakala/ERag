"""Unified chapter & front-matter registry for the 50-page main-content E-RAG report."""

from chapters_p1 import CHAPTER_1, CHAPTER_2, CHAPTER_3
from chapters_p2 import CHAPTER_4, CHAPTER_5, CHAPTER_6, REFERENCES

ACRONYMS = [
    ("1", "RAG", "Retrieval-Augmented Generation"),
    ("2", "E-RAG", "Enhanced / Adaptive Epistemic Retrieval-Augmented Generation"),
    ("3", "IRCoT", "Interleaved Retrieval Chain-of-Thought"),
    ("4", "LLM", "Large Language Model"),
    ("5", "QA", "Question Answering"),
    ("6", "NLI", "Natural Language Inference"),
    ("7", "DAG", "Directed Acyclic Graph"),
    ("8", "EIG", "Expected Information Gain"),
    ("9", "BM25+", "Best Matching 25 Plus (Okapi Lexical Retriever with Lower-Bound TF)"),
    ("10", "MiniLM", "all-MiniLM-L6-v2 (384-Dimensional Dense Bi-Encoder Retriever)"),
    ("11", "BGE", "BAAI/bge-base-en-v1.5 (768-Dimensional Dense Bi-Encoder Retriever)"),
    ("12", "FAISS", "Facebook AI Similarity Search (IndexFlatIP Cosine Engine)"),
    ("13", "EM", "Exact Match Accuracy Metric"),
    ("14", "F1", "Token-Level Harmonic Mean F1 Score"),
    ("15", "EvRec / AG", "Evidence Recall / All-Gold Complete Support Recall"),
    ("16", "ECE", "Expected Calibration Error (10-Bin Uniform Confidence Calibration)"),
    ("17", "AUROC", "Area Under the Receiver Operating Characteristic Curve"),
    ("18", "SelEM / Cov", "Selective Exact Match / Answering Coverage Fraction"),
    ("19", "SC", "Conditional Self-Consistency Consensus Sampling"),
    ("20", "CI", "Bootstrap Confidence Interval (B = 10,000 Resamples, 95% Level)"),
]

ABSTRACT_TEXT = (
    "Large Language Models (LLMs) deployed within Retrieval-Augmented Generation (RAG) pipelines "
    "frequently exhibit ungrounded reasoning, premature synthesis over incomplete evidence, and extreme "
    "overconfidence when answering multi-hop open-domain questions. Conventional iterative frameworks such "
    "as Interleaved Retrieval Chain-of-Thought (IRCoT) rely on unconstrained parametric reasoning steps "
    "that suffer from truncation under reasoning-token budgets and lack explicit factual verification prior "
    "to answer emission. This project presents Adaptive Epistemic Retrieval-Augmented Generation (E-RAG "
    "Adaptive), a closed-loop neuro-symbolic framework that structures multi-hop reasoning as an explicit "
    "Directed Acyclic Graph (DAG) of atomic sub-claims and dependency edges. Dual-granularity cross-encoder "
    "Natural Language Inference (DeBERTa-v3) coupled with entity-scoped negation guards verifies every claim "
    "in logit belief space, propagating weakest-link confidence bounds from foundational premises to the final "
    "answer node. A centralized Adaptive Budget Manager governs dynamic retrieval depth, expected information "
    "gain query formulation, conditional self-consistency sampling, and marginal-utility stopping under strict "
    "hard safety ceilings. Following a cryptographic Phase 8 code freeze (46 SHA-256 verified files; 196 automated "
    "tests passing), exhaustive evaluation across 18 dataset-retriever configurations on HotpotQA, "
    "2WikiMultiHopQA, and MuSiQue (Test-400 per dataset; N = 7,200 total evaluations) confirms that E-RAG "
    "Adaptive outperforms controlled IRCoT by +4.0 to +8.75 Exact Match percentage points on balanced tasks, "
    "elevates All-Gold evidence recall by up to +42.75 percentage points (e.g., 87.75% vs. 45.00% on "
    "2WikiMultiHopQA BM25+), and reduces Expected Calibration Error by 35% to 55%."
)

INDEX_TERMS = (
    " Adaptive Retrieval-Augmented Generation, Multi-Hop Question Answering, "
    "Natural Language Inference, Epistemic Directed Acyclic Graph, Uncertainty Calibration, "
    "Marginal-Utility Resource Control, Selective Prediction."
)

CHAPTERS = {
    1: CHAPTER_1,
    2: CHAPTER_2,
    3: CHAPTER_3,
    4: CHAPTER_4,
    5: CHAPTER_5,
    6: CHAPTER_6,
}

TARGET_CHAPTER_PAGES = {
    1: 7,
    2: 9,
    3: 13,
    4: 12,
    5: 4,
    6: 3,
    "REFERENCES": 2,
}
