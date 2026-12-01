"""Phase 6: Build frozen dataset splits and master manifest for all three benchmarks.

Preserves existing HotpotQA splits untouched (`data/manifests/{debug,dev,test}.jsonl`),
generates seeded stratified disjoint dev-100 and test-400 splits for 2WikiMultiHopQA
and MuSiQue, validates corpus integrity via adapters, and outputs
`research/datasets/manifest.json`.
"""

import collections
import hashlib
import json
import os
import random
import sys
from typing import Any, Dict, List

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.adaptive.datasets import (
    HotpotQAAdapter,
    MuSiQueAdapter,
    TwoWikiMultiHopQAAdapter,
)


SEED = 13
PREPROCESSING_VERSION = "v1.0_normalized_schema"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def stratified_split(
    records: List[Dict[str, Any]],
    strata_fn,
    n_dev: int,
    n_test: int,
    seed: int,
    id_field: str,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministic stratified sampling without replacement ensuring dev & test disjointness."""
    rng = random.Random(seed)
    strata = collections.defaultdict(list)
    for r in records:
        strata[strata_fn(r)].append(r)

    for v in strata.values():
        v.sort(key=lambda x: str(x[id_field]))
        rng.shuffle(v)

    total = len(records)
    dev, test = [], []
    for key in sorted(strata):
        v = strata[key]
        nd = round(n_dev * len(v) / total)
        nt = round(n_test * len(v) / total)
        dev.extend(v[:nd])
        test.extend(v[nd : nd + nt])

    rng.shuffle(dev)
    rng.shuffle(test)
    dev = dev[:n_dev]
    test = test[:n_test]

    # Top up or trim deterministically if rounding shifted counts by 1
    used_ids = {str(r[id_field]) for r in dev + test}
    remaining = [r for r in sorted(records, key=lambda x: str(x[id_field])) if str(r[id_field]) not in used_ids]
    rng.shuffle(remaining)
    while len(dev) < n_dev and remaining:
        dev.append(remaining.pop())
    while len(test) < n_test and remaining:
        test.append(remaining.pop())

    dev_ids = {str(r[id_field]) for r in dev}
    test_ids = {str(r[id_field]) for r in test}
    assert len(dev) == n_dev, f"Expected {n_dev} dev, got {len(dev)}"
    assert len(test) == n_test, f"Expected {n_test} test, got {len(test)}"
    assert len(dev_ids & test_ids) == 0, "Dev/test overlap detected!"
    return dev, test


def corpus_hash_for_records(records: List[Dict[str, Any]], adapter) -> str:
    """Compute canonical SHA-256 hash over all permitted retrieval corpora in a split."""
    h = hashlib.sha256()
    for r in records:
        ex = adapter.adapt(r)
        h.update(ex.corpus_sha256().encode("utf-8"))
    return h.hexdigest()


def write_jsonl(path: str, records: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main() -> None:
    os.makedirs("research/datasets", exist_ok=True)

    # ------------------------------------------------------------------
    # 1. HotpotQA (Preserve existing splits untouched)
    # ------------------------------------------------------------------
    hp_adapter = HotpotQAAdapter()
    hp_raw_path = "data/raw/hotpot_dev_distractor_v1.json"
    hp_debug_path = "data/manifests/debug.jsonl"
    hp_dev_path = "data/manifests/dev.jsonl"
    hp_test_path = "data/manifests/test.jsonl"

    hp_debug = load_jsonl(hp_debug_path)
    hp_dev = load_jsonl(hp_dev_path)
    hp_test = load_jsonl(hp_test_path)

    assert len({r["_id"] for r in hp_dev} & {r["_id"] for r in hp_test}) == 0

    hp_entry = {
        "dataset_name": "HotpotQA",
        "dataset_id": "hotpotqa",
        "version": "dev_distractor_v1",
        "source": "Official HotpotQA distractor dev release (hotpot_dev_distractor_v1.json)",
        "raw_file": hp_raw_path,
        "raw_sha256": sha256_file(hp_raw_path),
        "preprocessing_version": PREPROCESSING_VERSION,
        "question_id_policy": "Preserved original HotpotQA `_id` hashes verbatim without modification.",
        "evidence_annotation_format": "supporting_facts: [[title, sent_idx], ...]; context: [[title, [sent_0, ...]], ...] (10 paragraphs per item).",
        "exclusions_and_limitations": [
            "EXPLICIT DEVELOPMENT DISCLOSURE: HotpotQA Test-400 (data/manifests/test.jsonl) was previously evaluated in historical Phases 1-5 of this project. It serves as an established continuity benchmark rather than an untouched holdout.",
            "All splits sampled from hard-level distractor setting (bridge=80%, comparison=20%)."
        ],
        "splits": {
            "debug": {
                "path": hp_debug_path,
                "n": len(hp_debug),
                "sha256": sha256_file(hp_debug_path),
                "corpus_sha256": corpus_hash_for_records(hp_debug, hp_adapter),
                "by_type": dict(collections.Counter(r["type"] for r in hp_debug)),
                "previously_used_for_development": True,
            },
            "dev": {
                "path": hp_dev_path,
                "n": len(hp_dev),
                "sha256": sha256_file(hp_dev_path),
                "corpus_sha256": corpus_hash_for_records(hp_dev, hp_adapter),
                "by_type": dict(collections.Counter(r["type"] for r in hp_dev)),
                "previously_used_for_development": True,
            },
            "test": {
                "path": hp_test_path,
                "n": len(hp_test),
                "sha256": sha256_file(hp_test_path),
                "corpus_sha256": corpus_hash_for_records(hp_test, hp_adapter),
                "by_type": dict(collections.Counter(r["type"] for r in hp_test)),
                "previously_used_for_development": True,
            },
        },
    }

    # ------------------------------------------------------------------
    # 2. 2WikiMultiHopQA
    # ------------------------------------------------------------------
    w2_adapter = TwoWikiMultiHopQAAdapter()
    w2_raw_path = "data/raw/2wikimultihop_dev.parquet"
    df_2w = pd.read_parquet(w2_raw_path)

    w2_records: List[Dict[str, Any]] = []
    w2_malformed = 0
    for rec in df_2w.to_dict(orient="records"):
        try:
            rec["context"] = json.loads(rec["context"]) if isinstance(rec["context"], str) else rec["context"]
            rec["supporting_facts"] = json.loads(rec["supporting_facts"]) if isinstance(rec["supporting_facts"], str) else rec["supporting_facts"]
            rec["evidences"] = json.loads(rec["evidences"]) if isinstance(rec["evidences"], str) else rec["evidences"]
            if not str(rec.get("answer", "")).strip() or not rec["context"]:
                w2_malformed += 1
                continue
            w2_adapter.adapt(rec)
            w2_records.append(rec)
        except Exception:
            w2_malformed += 1

    w2_dev, w2_test = stratified_split(
        w2_records,
        strata_fn=lambda r: str(r.get("type", "unknown")),
        n_dev=100,
        n_test=400,
        seed=SEED,
        id_field="_id",
    )
    w2_dev_path = "data/manifests/2wikimultihopqa/dev.jsonl"
    w2_test_path = "data/manifests/2wikimultihopqa/test.jsonl"
    write_jsonl(w2_dev_path, w2_dev)
    write_jsonl(w2_test_path, w2_test)

    w2_entry = {
        "dataset_name": "2WikiMultiHopQA",
        "dataset_id": "2wikimultihopqa",
        "version": "dev_v1 (xanhho/2WikiMultihopQA)",
        "source": "HuggingFace official author repository xanhho/2WikiMultihopQA (dev.parquet)",
        "raw_file": w2_raw_path,
        "raw_sha256": sha256_file(w2_raw_path),
        "total_source_examples": len(df_2w),
        "malformed_excluded": w2_malformed,
        "preprocessing_version": PREPROCESSING_VERSION,
        "question_id_policy": "Preserved original 2WikiMultiHopQA `_id` strings verbatim.",
        "evidence_annotation_format": "supporting_facts: [[title, sent_idx], ...]; evidences: [[subj, rel, obj], ...] KG reasoning triples; context: [[title, [sent_0, ...]], ...] (10 paragraphs per item).",
        "exclusions_and_limitations": [
            "Stratified across all 4 official reasoning types (compositional, comparison, bridge_comparison, inference) with seed=13.",
            "Test-400 split is strictly untouched and disjoint from Dev-100."
        ],
        "splits": {
            "dev": {
                "path": w2_dev_path,
                "n": len(w2_dev),
                "sha256": sha256_file(w2_dev_path),
                "corpus_sha256": corpus_hash_for_records(w2_dev, w2_adapter),
                "by_type": dict(collections.Counter(r["type"] for r in w2_dev)),
                "previously_used_for_development": False,
            },
            "test": {
                "path": w2_test_path,
                "n": len(w2_test),
                "sha256": sha256_file(w2_test_path),
                "corpus_sha256": corpus_hash_for_records(w2_test, w2_adapter),
                "by_type": dict(collections.Counter(r["type"] for r in w2_test)),
                "previously_used_for_development": False,
            },
        },
    }

    # ------------------------------------------------------------------
    # 3. MuSiQue
    # ------------------------------------------------------------------
    msq_adapter = MuSiQueAdapter()
    msq_raw_path = "data/raw/musique_ans_v1.0_dev.jsonl"
    raw_msq = load_jsonl(msq_raw_path)

    msq_records: List[Dict[str, Any]] = []
    msq_malformed = 0
    for rec in raw_msq:
        try:
            if not rec.get("answerable", True) or not str(rec.get("answer", "")).strip() or not rec.get("paragraphs"):
                msq_malformed += 1
                continue
            msq_adapter.adapt(rec)
            msq_records.append(rec)
        except Exception:
            msq_malformed += 1

    msq_dev, msq_test = stratified_split(
        msq_records,
        strata_fn=lambda r: f"{len(r.get('question_decomposition', []))}hop",
        n_dev=100,
        n_test=400,
        seed=SEED,
        id_field="id",
    )
    msq_dev_path = "data/manifests/musique/dev.jsonl"
    msq_test_path = "data/manifests/musique/test.jsonl"
    write_jsonl(msq_dev_path, msq_dev)
    write_jsonl(msq_test_path, msq_test)

    msq_entry = {
        "dataset_name": "MuSiQue",
        "dataset_id": "musique",
        "version": "musique_ans_v1.0_dev",
        "source": "HuggingFace dgslibisey/MuSiQue (musique_ans_v1.0_dev.jsonl)",
        "raw_file": msq_raw_path,
        "raw_sha256": sha256_file(msq_raw_path),
        "total_source_examples": len(raw_msq),
        "malformed_excluded": msq_malformed,
        "preprocessing_version": PREPROCESSING_VERSION,
        "question_id_policy": "Preserved original MuSiQue `id` strings (e.g., `2hop__...`, `3hop__...`, `4hop__...`) verbatim.",
        "evidence_annotation_format": "paragraphs: [{idx, title, paragraph_text, is_supporting}]; question_decomposition: ordered [{id, question, answer, paragraph_support_idx}]. `is_supporting` is strictly stripped from retrieval corpus.",
        "exclusions_and_limitations": [
            "Uses official answerable subset (musique_ans_v1.0_dev, 2,417 items across 2-hop, 3-hop, and 4-hop chains).",
            "1,293 / 2,417 source examples contain multiple distinct paragraphs sharing the same Wikipedia article title; corpus indexing and recall matching strictly use unique `passage_id` and `paragraph_idx` rather than title alone.",
            "Test-400 split is strictly untouched and disjoint from Dev-100."
        ],
        "splits": {
            "dev": {
                "path": msq_dev_path,
                "n": len(msq_dev),
                "sha256": sha256_file(msq_dev_path),
                "corpus_sha256": corpus_hash_for_records(msq_dev, msq_adapter),
                "by_hops": dict(collections.Counter(f"{len(r['question_decomposition'])}hop" for r in msq_dev)),
                "previously_used_for_development": False,
            },
            "test": {
                "path": msq_test_path,
                "n": len(msq_test),
                "sha256": sha256_file(msq_test_path),
                "corpus_sha256": corpus_hash_for_records(msq_test, msq_adapter),
                "by_hops": dict(collections.Counter(f"{len(r['question_decomposition'])}hop" for r in msq_test)),
                "previously_used_for_development": False,
            },
        },
    }

    master_manifest = {
        "manifest_version": "1.0",
        "seed": SEED,
        "preprocessing_version": PREPROCESSING_VERSION,
        "corpus_integrity_policy": "Retrieval corpora are constructed per question using NormalizedExample.to_retriever_paragraphs(), which strictly omits gold answers, supporting_facts, KG evidences, question_decomposition, and paragraph is_supporting flags. Both E-RAG Adaptive and IRCoT-Controlled receive identical NormalizedRetrieverFactory instances.",
        "datasets": {
            "hotpotqa": hp_entry,
            "2wikimultihopqa": w2_entry,
            "musique": msq_entry,
        },
    }

    with open("research/datasets/manifest.json", "w", encoding="utf-8") as f:
        json.dump(master_manifest, f, indent=2, ensure_ascii=False)

    print("Generated research/datasets/manifest.json successfully.")
    for ds_key, ds_val in master_manifest["datasets"].items():
        print(f"  {ds_key}: splits={list(ds_val['splits'].keys())}")


if __name__ == "__main__":
    main()

