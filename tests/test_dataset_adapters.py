"""Unit and integrity tests for Phase 6: Dataset Adapters & Corpus Integrity."""

import json
import os
import pytest

from src.adaptive.datasets import (
    HotpotQAAdapter,
    MuSiQueAdapter,
    NormalizedRetrieverFactory,
    TwoWikiMultiHopQAAdapter,
    compute_evidence_recall,
    get_adapter,
)


def test_hotpotqa_adapter_preserves_annotations_and_strips_leakage():
    raw = {
        "_id": "hp_001",
        "question": "Where was the director of Inception born?",
        "answer": "London",
        "type": "bridge",
        "level": "hard",
        "supporting_facts": [["Inception", 0], ["Christopher Nolan", 0]],
        "context": [
            ["Inception", ["Inception is a 2010 film directed by Christopher Nolan."]],
            ["Christopher Nolan", ["Christopher Nolan was born in London."]],
        ],
    }
    ex = HotpotQAAdapter().adapt(raw)
    assert ex.dataset == "hotpotqa"
    assert ex.question_id == "hp_001"
    assert ex.gold_answer == "London"
    assert ex.num_reasoning_steps == 2

    paras = ex.to_retriever_paragraphs()
    assert len(paras) == 2
    for p in paras:
        assert "is_supporting" not in p
        assert "supporting_facts" not in p
        assert "answer" not in p

    recall, all_gold = compute_evidence_recall([paras[0]], ex)
    assert recall == pytest.approx(0.5)
    assert all_gold is False

    recall2, all_gold2 = compute_evidence_recall(paras, ex)
    assert recall2 == pytest.approx(1.0)
    assert all_gold2 is True


def test_2wiki_adapter_parses_json_strings_and_preserves_kg_evidences():
    raw = {
        "_id": "2w_001",
        "type": "compositional",
        "question": "Who is the mother of Xawery?",
        "answer": "Malgorzata",
        "context": json.dumps([
            ["Film A", ["Film A was directed by Xawery."]],
            ["Xawery", ["Xawery's mother is Malgorzata."]],
        ]),
        "supporting_facts": json.dumps([["Film A", 0], ["Xawery", 0]]),
        "evidences": json.dumps([
            ["Film A", "director", "Xawery"],
            ["Xawery", "mother", "Malgorzata"],
        ]),
    }
    ex = TwoWikiMultiHopQAAdapter().adapt(raw)
    assert ex.dataset == "2wikimultihopqa"
    assert ex.num_reasoning_steps == 2
    assert len(ex.metadata["evidences"]) == 2
    assert "Xawery" in ex.entities
    assert "Malgorzata" in ex.entities

    paras = ex.to_retriever_paragraphs()
    assert len(paras) == 2
    assert "evidences" not in paras[0]


def test_musique_adapter_strips_is_supporting_and_handles_duplicate_titles():
    raw = {
        "id": "2hop__100_200",
        "question": "Who is the spouse of the performer of Song X?",
        "answer": "Jane Doe",
        "answer_aliases": ["J. Doe"],
        "answerable": True,
        "paragraphs": [
            {"idx": 0, "title": "Song X", "paragraph_text": "Song X is performed by John Smith.", "is_supporting": True},
            {"idx": 1, "title": "John Smith", "paragraph_text": "John Smith is an American singer.", "is_supporting": False},
            {"idx": 2, "title": "John Smith", "paragraph_text": "John Smith married Jane Doe in 2010.", "is_supporting": True},
        ],
        "question_decomposition": [
            {"id": 100, "question": "Song X >> performer", "answer": "John Smith", "paragraph_support_idx": 0},
            {"id": 200, "question": "#1 >> spouse", "answer": "Jane Doe", "paragraph_support_idx": 2},
        ],
    }
    ex = MuSiQueAdapter().adapt(raw)
    assert ex.dataset == "musique"
    assert ex.num_reasoning_steps == 2
    assert ex.reasoning_type == "2hop"
    assert ex.answer_aliases == ["J. Doe"]
    assert len(ex.metadata["question_decomposition"]) == 2

    paras = ex.to_retriever_paragraphs()
    assert len(paras) == 3
    # Ensure ZERO is_supporting leakage
    for p in paras:
        assert "is_supporting" not in p
        assert "question_decomposition" not in p

    # Duplicate title "John Smith": idx 1 is distractor, idx 2 is gold supporting!
    # Retrieving idx 0 and idx 1 must yield 0.5 recall (not 1.0!) because idx 2 was missed.
    recall_wrong, all_wrong = compute_evidence_recall([paras[0], paras[1]], ex)
    assert recall_wrong == pytest.approx(0.5)
    assert all_wrong is False

    # Retrieving idx 0 and idx 2 must yield 1.0 recall.
    recall_right, all_right = compute_evidence_recall([paras[0], paras[2]], ex)
    assert recall_right == pytest.approx(1.0)
    assert all_right is True


def test_bm25_retriever_over_all_three_normalized_datasets():
    """Verify NormalizedRetrieverFactory builds clean BM25Plus indices for all 3 datasets."""
    hp_ex = get_adapter("hotpotqa").adapt({
        "_id": "hp1", "question": "Q?", "answer": "A", "type": "bridge", "level": "hard",
        "supporting_facts": [["T1", 0]], "context": [["T1", ["Alpha beta gamma."]], ["T2", ["Delta epsilon."]]],
    })
    w2_ex = get_adapter("2wikimultihopqa").adapt({
        "_id": "w2_1", "question": "Q?", "answer": "A", "type": "inference",
        "supporting_facts": [["T1", 0]], "evidences": [["T1", "rel", "A"]],
        "context": [["T1", ["Alpha beta gamma."]], ["T2", ["Delta epsilon."]]],
    })
    msq_ex = get_adapter("musique").adapt({
        "id": "2hop__1_2", "question": "Q?", "answer": "A", "answerable": True,
        "paragraphs": [
            {"idx": 0, "title": "T1", "paragraph_text": "Alpha beta gamma.", "is_supporting": True},
            {"idx": 1, "title": "T1", "paragraph_text": "Delta epsilon.", "is_supporting": False},
        ],
        "question_decomposition": [{"id": 1, "question": "q1", "answer": "A", "paragraph_support_idx": 0}],
    })

    factory = NormalizedRetrieverFactory("bm25plus")
    for ex in (hp_ex, w2_ex, msq_ex):
        ret = factory.build_for_example(ex)
        hits = ret.search("Alpha beta", k=1)
        assert len(hits) == 1
        assert hits[0]["title"] == "T1"
        assert "is_supporting" not in hits[0]


def test_manifest_and_splits_disjointness_on_disk():
    """Verify generated research/datasets/manifest.json and dev/test disjointness."""
    manifest_path = "research/datasets/manifest.json"
    if not os.path.exists(manifest_path):
        pytest.skip("Dataset manifest not built yet")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    assert set(manifest["datasets"].keys()) == {"hotpotqa", "2wikimultihopqa", "musique"}
    for ds_id, ds_info in manifest["datasets"].items():
        dev_path = ds_info["splits"]["dev"]["path"]
        test_path = ds_info["splits"]["test"]["path"]
        assert os.path.exists(dev_path)
        assert os.path.exists(test_path)
        with open(dev_path, "r", encoding="utf-8") as fd:
            dev_rows = [json.loads(l) for l in fd if l.strip()]
        with open(test_path, "r", encoding="utf-8") as ft:
            test_rows = [json.loads(l) for l in ft if l.strip()]
        assert len(dev_rows) == 100
        assert len(test_rows) == 400
        id_key = "id" if ds_id == "musique" else "_id"
        dev_ids = {r[id_key] for r in dev_rows}
        test_ids = {r[id_key] for r in test_rows}
        assert len(dev_ids & test_ids) == 0

