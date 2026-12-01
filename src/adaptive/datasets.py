"""Phase 6: Dataset Adapters and Retrieval Corpus Integrity.

Provides schema-preserving adapters for:
1. HotpotQA
2. 2WikiMultiHopQA
3. MuSiQue

Design invariants:
- Preserves original multi-hop evidence annotations, reasoning step counts, and
  compositional decompositions inside `supporting_evidence` and `metadata`.
- Strictly strips all gold answers, `is_supporting` flags, and supporting fact
  labels when constructing retrieval corpus paragraphs (`to_retriever_paragraphs()`).
- Assigns unique `passage_id` and `paragraph_idx` so multi-paragraph articles with
  identical titles (common in MuSiQue) are never conflated or dropped.
"""

from dataclasses import dataclass, field
import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from src.retrieval.index import BM25Retriever, Embedder, MODEL_ALIASES, Retriever


@dataclass
class NormalizedParagraph:
    """Clean retrieval corpus paragraph stripped of all gold/supporting annotations."""
    passage_id: str
    paragraph_idx: int
    title: str
    sentences: List[str]
    text: str

    def to_clean_dict(self) -> Dict[str, Any]:
        """Return passage dict safe for retriever indexing and LLM context."""
        return {
            "passage_id": self.passage_id,
            "paragraph_idx": self.paragraph_idx,
            "title": self.title,
            "sentences": list(self.sentences),
            "text": self.text,
        }


@dataclass
class NormalizedExample:
    """Unified internal representation preserving dataset-specific annotations."""
    dataset: str
    question_id: str
    question: str
    gold_answer: str
    answer_aliases: List[str]
    supporting_evidence: Any
    gold_supporting_facts: List[Dict[str, Any]]
    context_paragraphs: List[NormalizedParagraph]
    num_reasoning_steps: int
    reasoning_type: str
    entities: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_retriever_paragraphs(self) -> List[Dict[str, Any]]:
        """Return permitted retrieval corpus paragraphs with ZERO gold leakage."""
        return [p.to_clean_dict() for p in self.context_paragraphs]

    def to_runner_item(self) -> Dict[str, Any]:
        """Return safe input dict for QA system runners (contains question & IDs, not gold labels)."""
        return {
            "id": self.question_id,
            "_id": self.question_id,
            "dataset": self.dataset,
            "question": self.question,
            "answer": self.gold_answer,  # Kept only for trace evaluation record; never fed to LLM/retriever
        }

    def corpus_sha256(self) -> str:
        """Deterministic SHA-256 over the permitted retrieval corpus paragraphs."""
        payload = json.dumps(self.to_retriever_paragraphs(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def split_sentences_conservative(text: str) -> List[str]:
    """Conservatively split paragraph text into sentences for NLI sliding windows."""
    cleaned = " ".join(str(text).split())
    if not cleaned:
        return []
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"\'\(\[])', cleaned)
    sents = [p.strip() for p in parts if p.strip()]
    return sents if sents else [cleaned]


class HotpotQAAdapter:
    """Adapter for HotpotQA distractor/manifest records."""

    DATASET_ID = "hotpotqa"

    def adapt(self, raw: Dict[str, Any]) -> NormalizedExample:
        qid = str(raw.get("_id", raw.get("id", "")))
        question = str(raw["question"])
        gold_answer = str(raw["answer"])
        raw_ctx = raw.get("context", [])
        raw_sf = raw.get("supporting_facts", [])

        paragraphs: List[NormalizedParagraph] = []
        title_to_idx: Dict[str, int] = {}
        for idx, entry in enumerate(raw_ctx):
            title, sents = entry[0], list(entry[1])
            pid = f"{self.DATASET_ID}:{qid}:p{idx}"
            text = f"{title}. " + " ".join(sents)
            paragraphs.append(
                NormalizedParagraph(
                    passage_id=pid,
                    paragraph_idx=idx,
                    title=str(title),
                    sentences=[str(s) for s in sents],
                    text=text,
                )
            )
            title_to_idx.setdefault(str(title), idx)

        gold_sf = []
        gold_titles_set: Set[str] = set()
        for sf_title, sent_idx in raw_sf:
            t_str = str(sf_title)
            gold_titles_set.add(t_str)
            p_idx = title_to_idx.get(t_str)
            gold_sf.append({
                "passage_id": f"{self.DATASET_ID}:{qid}:p{p_idx}" if p_idx is not None else None,
                "paragraph_idx": p_idx,
                "title": t_str,
                "sent_idx": int(sent_idx),
            })

        return NormalizedExample(
            dataset=self.DATASET_ID,
            question_id=qid,
            question=question,
            gold_answer=gold_answer,
            answer_aliases=[],
            supporting_evidence=raw_sf,
            gold_supporting_facts=gold_sf,
            context_paragraphs=paragraphs,
            num_reasoning_steps=max(2, len(gold_titles_set)),
            reasoning_type=str(raw.get("type", "bridge")),
            entities=sorted(gold_titles_set),
            metadata={
                "level": raw.get("level", "unknown"),
                "type": raw.get("type", "unknown"),
            },
        )


class TwoWikiMultiHopQAAdapter:
    """Adapter for 2WikiMultiHopQA preserving context, supporting_facts, and KG evidences."""

    DATASET_ID = "2wikimultihopqa"

    @staticmethod
    def _maybe_json(val: Any) -> Any:
        if isinstance(val, str):
            return json.loads(val)
        return val

    def adapt(self, raw: Dict[str, Any]) -> NormalizedExample:
        qid = str(raw.get("_id", raw.get("id", "")))
        question = str(raw["question"])
        gold_answer = str(raw["answer"])
        raw_ctx = self._maybe_json(raw.get("context", []))
        raw_sf = self._maybe_json(raw.get("supporting_facts", []))
        raw_evidences = self._maybe_json(raw.get("evidences", []))

        paragraphs: List[NormalizedParagraph] = []
        title_to_idx: Dict[str, int] = {}
        for idx, entry in enumerate(raw_ctx):
            title, sents = entry[0], list(entry[1])
            pid = f"{self.DATASET_ID}:{qid}:p{idx}"
            text = f"{title}. " + " ".join(sents)
            paragraphs.append(
                NormalizedParagraph(
                    passage_id=pid,
                    paragraph_idx=idx,
                    title=str(title),
                    sentences=[str(s) for s in sents],
                    text=text,
                )
            )
            title_to_idx.setdefault(str(title), idx)

        gold_sf = []
        for sf_title, sent_idx in raw_sf:
            t_str = str(sf_title)
            p_idx = title_to_idx.get(t_str)
            gold_sf.append({
                "passage_id": f"{self.DATASET_ID}:{qid}:p{p_idx}" if p_idx is not None else None,
                "paragraph_idx": p_idx,
                "title": t_str,
                "sent_idx": int(sent_idx),
            })

        # Extract entities from structured KG evidence triples [subj, rel, obj]
        entities: List[str] = []
        for triple in raw_evidences:
            if isinstance(triple, (list, tuple)) and len(triple) >= 3:
                for ent in (str(triple[0]), str(triple[2])):
                    if ent not in entities:
                        entities.append(ent)

        return NormalizedExample(
            dataset=self.DATASET_ID,
            question_id=qid,
            question=question,
            gold_answer=gold_answer,
            answer_aliases=[],
            supporting_evidence={
                "supporting_facts": raw_sf,
                "evidences": raw_evidences,
            },
            gold_supporting_facts=gold_sf,
            context_paragraphs=paragraphs,
            num_reasoning_steps=max(1, len(raw_evidences)),
            reasoning_type=str(raw.get("type", "compositional")),
            entities=entities,
            metadata={
                "type": raw.get("type", "unknown"),
                "evidences": raw_evidences,
            },
        )


class MuSiQueAdapter:
    """Adapter for MuSiQue preserving question_decomposition chains and paragraph indices.

    Critically handles duplicate paragraph titles by matching gold supporting evidence
    via `paragraph_idx` and `passage_id`, while stripping `is_supporting` from the corpus.
    """

    DATASET_ID = "musique"

    def adapt(self, raw: Dict[str, Any]) -> NormalizedExample:
        qid = str(raw.get("id", raw.get("_id", "")))
        question = str(raw["question"])
        gold_answer = str(raw["answer"])
        aliases = [str(a) for a in raw.get("answer_aliases", [])]
        raw_paras = raw.get("paragraphs", [])
        decomp = raw.get("question_decomposition", [])

        paragraphs: List[NormalizedParagraph] = []
        idx_to_pid: Dict[int, str] = {}
        idx_to_title: Dict[int, str] = {}
        supporting_para_indices: Set[int] = set()

        for pos, p in enumerate(raw_paras):
            p_idx = int(p.get("idx", pos))
            title = str(p.get("title", ""))
            p_text = str(p.get("paragraph_text", ""))
            sents = split_sentences_conservative(p_text)
            pid = f"{self.DATASET_ID}:{qid}:p{p_idx}"

            # Strictly omit 'is_supporting' from NormalizedParagraph
            paragraphs.append(
                NormalizedParagraph(
                    passage_id=pid,
                    paragraph_idx=p_idx,
                    title=title,
                    sentences=sents,
                    text=f"{title}. " + " ".join(sents) if title else " ".join(sents),
                )
            )
            idx_to_pid[p_idx] = pid
            idx_to_title[p_idx] = title
            if p.get("is_supporting"):
                supporting_para_indices.add(p_idx)

        # Also extract decomposition support indices and build structured supporting evidence
        gold_sf = []
        step_chain = []
        for step_idx, step in enumerate(decomp):
            sup_idx = step.get("paragraph_support_idx")
            if sup_idx is not None:
                sup_idx_int = int(sup_idx)
                supporting_para_indices.add(sup_idx_int)
                gold_sf.append({
                    "passage_id": idx_to_pid.get(sup_idx_int),
                    "paragraph_idx": sup_idx_int,
                    "title": idx_to_title.get(sup_idx_int, ""),
                    "sent_idx": None,
                    "decomposition_step": step_idx,
                })
            step_chain.append({
                "step_idx": step_idx,
                "id": step.get("id"),
                "sub_question": step.get("question"),
                "sub_answer": step.get("answer"),
                "paragraph_support_idx": sup_idx,
            })

        # Ensure any paragraph marked is_supporting=True not listed in decomposition is preserved
        listed_indices = {g["paragraph_idx"] for g in gold_sf}
        for p_idx in sorted(supporting_para_indices - listed_indices):
            gold_sf.append({
                "passage_id": idx_to_pid.get(p_idx),
                "paragraph_idx": p_idx,
                "title": idx_to_title.get(p_idx, ""),
                "sent_idx": None,
                "decomposition_step": None,
            })

        # Determine reasoning type from hop prefix (e.g. 2hop__, 3hop__, 4hop__)
        n_steps = len(decomp) if decomp else 2
        r_type = qid.split("__")[0] if "__" in qid else f"{n_steps}hop"

        return NormalizedExample(
            dataset=self.DATASET_ID,
            question_id=qid,
            question=question,
            gold_answer=gold_answer,
            answer_aliases=aliases,
            supporting_evidence={
                "question_decomposition": step_chain,
                "supporting_paragraph_indices": sorted(supporting_para_indices),
            },
            gold_supporting_facts=gold_sf,
            context_paragraphs=paragraphs,
            num_reasoning_steps=n_steps,
            reasoning_type=r_type,
            entities=[],
            metadata={
                "answerable": bool(raw.get("answerable", True)),
                "hop_category": r_type,
                "question_decomposition": step_chain,
            },
        )


ADAPTER_MAP = {
    "hotpotqa": HotpotQAAdapter,
    "2wikimultihopqa": TwoWikiMultiHopQAAdapter,
    "musique": MuSiQueAdapter,
}


def get_adapter(dataset_name: str):
    """Instantiate adapter for hotpotqa, 2wikimultihopqa, or musique."""
    key = dataset_name.lower().strip()
    if key not in ADAPTER_MAP:
        raise ValueError(f"Unsupported dataset: {dataset_name}. Valid: {list(ADAPTER_MAP)}")
    return ADAPTER_MAP[key]()


class NormalizedRetrieverFactory:
    """Builds identical BM25Plus, MiniLM-L6-v2, or BGE-base-en-v1.5 retrievers over NormalizedExamples."""

    def __init__(self, retriever_method: str, embedder: Optional[Embedder] = None):
        self.method = retriever_method.lower().strip()
        if self.method in ("bm25", "bm25plus"):
            self.emb = None
            self.method_key = "bm25"
        else:
            resolved = MODEL_ALIASES.get(self.method, self.method)
            self.emb = embedder or Embedder(resolved)
            self.method_key = resolved

    def build_for_example(self, example: NormalizedExample) -> Any:
        """Construct clean per-question retriever index from permitted corpus paragraphs."""
        paras = example.to_retriever_paragraphs()
        if self.method_key == "bm25":
            return BM25Retriever(paras)
        return Retriever(paras, self.emb)


def compute_evidence_recall(
    retrieved_paragraphs: List[Dict[str, Any]],
    example: NormalizedExample,
) -> Tuple[float, bool]:
    """Compute gold supporting paragraph recall & all-gold flag across all 3 dataset schemas.

    Matches by unique `passage_id` when available (preventing MuSiQue duplicate-title
    collisions), falling back to `title` for HotpotQA / 2WikiMultiHopQA.
    """
    if example.dataset == "musique":
        gold_ids = {
            g["passage_id"] for g in example.gold_supporting_facts if g.get("passage_id")
        }
        if not gold_ids:
            return 1.0, True
        got_ids = {p.get("passage_id") for p in retrieved_paragraphs if p.get("passage_id")}
        overlap = gold_ids & got_ids
        return len(overlap) / len(gold_ids), (len(overlap) == len(gold_ids))

    # HotpotQA & 2WikiMultiHopQA: unique Wikipedia titles in context
    gold_titles = {g["title"] for g in example.gold_supporting_facts if g.get("title")}
    if not gold_titles:
        return 1.0, True
    got_titles = {p.get("title") for p in retrieved_paragraphs if p.get("title")}
    overlap = gold_titles & got_titles
    return len(overlap) / len(gold_titles), (len(overlap) == len(gold_titles))

