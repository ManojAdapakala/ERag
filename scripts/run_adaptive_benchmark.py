"""Phase 7+ Experiment Runner: E-RAG Adaptive vs IRCoT-Controlled.

Executes any (dataset, split, system, retriever) cell under unified corpus access,
logging full per-question traces, metrics, peak RAM, API cost, and reproducibility metadata
under `research/experiments/erag_adaptive/`.
"""

import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
import yaml
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.adaptive.datasets import (
    NormalizedRetrieverFactory,
    compute_evidence_recall,
    get_adapter,
)
from src.adaptive.engine import AdaptiveERAGEngine
from src.adaptive.ircot_controlled import IRCoTControlledRunner
from src.epistemic.nli import NLI
from src.eval.metrics import auroc, brier, ece_by_level, exact_match, f1_score, is_unknown
from src.llm.client import LLM, Tracker


def get_peak_ram_mb() -> float:
    """Measure current process PeakWorkingSetSize in MB on Windows."""
    if os.name != "nt":
        return 0.0
    try:
        class PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]

        h = kernel32.OpenProcess(0x0400 | 0x0010, False, os.getpid())
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb)
        kernel32.CloseHandle(h)
        return float(pmc.PeakWorkingSetSize / (1024 * 1024))
    except Exception:
        return 0.0


def git_head_sha() -> str:
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return res.stdout.strip()
    except Exception:
        return "unknown"


def split_file_path(dataset: str, split: str) -> str:
    ds = dataset.lower().strip()
    if ds == "hotpotqa":
        return f"data/manifests/{split}.jsonl"
    if ds in ("2wikimultihopqa", "musique"):
        return f"data/manifests/{ds}/{split}.jsonl"
    raise ValueError(f"Unknown dataset: {dataset}")


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _compute_ece10(confs: List[float], corrects: List[int]) -> float:
    """Compute standard 10-bin ECE on [0, 1]."""
    if not confs:
        return 0.0
    bins = np.linspace(0.0, 1.0, 11)
    ece_val = 0.0
    n = len(confs)
    for i in range(10):
        lo, hi = bins[i], bins[i + 1]
        if i == 9:
            mask = [(lo <= c <= hi) for c in confs]
        else:
            mask = [(lo <= c < hi) for c in confs]
        cnt = sum(mask)
        if cnt > 0:
            acc = float(np.mean([corrects[j] for j, m in enumerate(mask) if m]))
            avg_c = float(np.mean([confs[j] for j, m in enumerate(mask) if m]))
            ece_val += (cnt / n) * abs(acc - avg_c)
    return float(ece_val)


def summarize_records(records: List[Dict[str, Any]], dataset: str, system: str, retriever: str, peak_ram_mb: float) -> Dict[str, Any]:
    """Compute comprehensive answer, evidence, epistemic reliability, efficiency, and cost metrics."""
    n = len(records)
    if n == 0:
        return {"dataset": dataset, "system": system, "retriever": retriever, "n": 0}

    em_list = [r["em"] for r in records]
    f1_list = [r["f1"] for r in records]
    rec_list = [r["evidence_recall"] for r in records]
    all_gold_list = [float(r["all_gold"]) for r in records]
    abstained_list = [bool(r["abstained"]) for r in records]

    answered = [r for r in records if not r["abstained"]]
    coverage = len(answered) / n
    selective_em = float(np.mean([r["em"] for r in answered])) if answered else 0.0
    selective_f1 = float(np.mean([r["f1"] for r in answered])) if answered else 0.0

    # Confidence vector for calibration (0.0 when abstained; epistemic confidence or 1.0 when answered)
    confs = [float(r.get("confidence_for_calibration", 0.0 if r["abstained"] else 1.0)) for r in records]
    corrects = [int(r["em"] >= 1.0) for r in records]
    brier_score = brier(confs, corrects)
    ece_val = _compute_ece10(confs, corrects)
    auroc_val = auroc(confs, corrects)

    # Selective (answered-only) calibration metrics isolating intra-answer discrimination
    sel_confs = [float(r.get("confidence_for_calibration", 1.0)) for r in answered]
    sel_corrects = [int(r["em"] >= 1.0) for r in answered]
    sel_brier = float(brier(sel_confs, sel_corrects)) if answered else 0.0
    sel_ece = _compute_ece10(sel_confs, sel_corrects) if answered else 0.0
    sel_auroc = float(auroc(sel_confs, sel_corrects)) if answered else None

    latencies = [float(r["budget_trace"].get("wall_clock_ms", 0.0)) for r in records]
    llm_calls = [int(r["budget_trace"].get("llm_calls", 0)) for r in records]
    in_tokens = [int(r["budget_trace"].get("in_tokens", 0)) for r in records]
    out_tokens = [int(r["budget_trace"].get("out_tokens", 0)) for r in records]
    total_tokens = [int(r["budget_trace"].get("total_tokens", 0)) for r in records]
    costs = [float(r["budget_trace"].get("api_cost_usd", 0.0)) for r in records]
    ret_ops = [int(r["budget_trace"].get("retrieval_ops", 0)) for r in records]
    nli_ops = [int(r["budget_trace"].get("nli_ops", 0)) for r in records]
    hops = [int(r["total_hops"]) for r in records]
    sc_samples = [int(r["budget_trace"].get("sc_samples", 0)) for r in records]

    total_cost = float(sum(costs))
    total_correct = sum(corrects)

    return {
        "dataset": dataset,
        "system": system,
        "retriever": retriever,
        "n": n,
        "exact_match": float(np.mean(em_list)),
        "token_f1": float(np.mean(f1_list)),
        "evidence_recall": float(np.mean(rec_list)),
        "all_gold_recall": float(np.mean(all_gold_list)),
        "coverage": float(coverage),
        "selective_em": float(selective_em),
        "selective_f1": float(selective_f1),
        "abstention_rate": float(np.mean(abstained_list)),
        "brier_score": float(brier_score),
        "ece_10bin": float(ece_val),
        "auroc": float(auroc_val) if not np.isnan(auroc_val) else None,
        "selective_brier": float(sel_brier),
        "selective_ece_10bin": float(sel_ece),
        "selective_auroc": float(sel_auroc) if (sel_auroc is not None and not np.isnan(sel_auroc)) else None,
        "mean_llm_calls": float(np.mean(llm_calls)),
        "std_llm_calls": float(np.std(llm_calls)),
        "mean_in_tokens": float(np.mean(in_tokens)),
        "mean_out_tokens": float(np.mean(out_tokens)),
        "mean_total_tokens": float(np.mean(total_tokens)),
        "mean_retrieval_ops": float(np.mean(ret_ops)),
        "mean_nli_ops": float(np.mean(nli_ops)),
        "mean_hops": float(np.mean(hops)),
        "mean_sc_samples": float(np.mean(sc_samples)),
        "mean_latency_ms": float(np.mean(latencies)),
        "median_latency_ms": float(np.median(latencies)),
        "p95_latency_ms": float(np.percentile(latencies, 95)),
        "total_cost_usd": total_cost,
        "cost_per_question_usd": total_cost / n,
        "cost_per_1k_usd": (total_cost / n) * 1000.0,
        "cost_per_correct_answer_usd": (total_cost / total_correct) if total_correct > 0 else None,
        "peak_ram_mb": float(peak_ram_mb),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run E-RAG Adaptive or IRCoT-Controlled benchmark cell.")
    ap.add_argument("--config", default="configs/adaptive.yaml")
    ap.add_argument("--dataset", required=True, choices=["hotpotqa", "2wikimultihopqa", "musique"])
    ap.add_argument("--split", required=True, choices=["debug", "dev", "test"])
    ap.add_argument("--system", required=True, choices=["erag_adaptive", "ircot_controlled"])
    ap.add_argument("--retriever", required=True, choices=["bm25", "minilm", "bge"])
    ap.add_argument("--limit", type=int, default=None, help="Optional subset limit for dev validation")
    ap.add_argument("--exp-id", required=True, help="Unique experiment ID")
    ap.add_argument("--out-root", default="research/experiments/erag_adaptive")
    ap.add_argument("--allow-test", action="store_true", help="Explicit guard required to run test split")
    ap.add_argument("--resume", action="store_true", help="Resume from existing predictions.jsonl")
    args = ap.parse_args()

    if args.split == "test" and not args.allow_test:
        raise RuntimeError("Refusing to run test split without --allow-test flag (Phase 8 freeze required).")

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Override retriever config cleanly without modifying YAML
    cfg.setdefault("retrieval", {})["method"] = args.retriever

    out_dir = Path(args.out_root) / args.exp_id / args.dataset / args.split / args.system / args.retriever
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"

    # Load dataset & adapt
    in_path = split_file_path(args.dataset, args.split)
    raw_items = load_jsonl(in_path)
    if args.limit is not None:
        raw_items = raw_items[: args.limit]

    adapter = get_adapter(args.dataset)
    examples = [adapter.adapt(r) for r in raw_items]

    # Resume handling
    existing_records: List[Dict[str, Any]] = []
    done_ids = set()
    if args.resume and pred_path.exists():
        existing_records = load_jsonl(str(pred_path))
        done_ids = {r["question_id"] for r in existing_records}
    elif pred_path.exists() and not args.resume:
        raise FileExistsError(f"{pred_path} already exists! Use a new --exp-id or pass --resume.")

    # Initialize isolated caches under out_root
    cache_dir = Path(args.out_root) / "_caches"
    cache_dir.mkdir(parents=True, exist_ok=True)
    llm = LLM(
        cfg,
        use_cache=True,
        namespace=f"{args.exp_id}_{args.dataset}_{args.split}",
        cache_path=str(cache_dir / "llm_cache.sqlite"),
    )

    ret_factory = NormalizedRetrieverFactory(args.retriever)

    nli = None
    if args.system == "erag_adaptive":
        nli_cfg = cfg.get("nli", {})
        nli = NLI(
            name=nli_cfg.get("model", "cross-encoder/nli-deberta-v3-base"),
            window=nli_cfg.get("window", 2),
            batch=nli_cfg.get("batch", 16),
        )
        # Redirect NLI memoization away from historical results/nli_memo.pkl
        nli.memo_path = cache_dir / "nli_memo.pkl"
        nli.memo = {}
        if nli.memo_path.exists():
            import pickle
            try:
                with open(nli.memo_path, "rb") as mf:
                    nli.memo = pickle.load(mf)
            except Exception:
                nli.memo = {}

    ep_cfg = cfg.get("epistemic", {})
    engine = AdaptiveERAGEngine(
        theta_fast=ep_cfg.get("theta_fast", 0.80),
        theta_gap=ep_cfg.get("theta_gap", 0.60),
        theta_abs=ep_cfg.get("theta_abs", 0.40),
        theta_contradiction=ep_cfg.get("theta_contradiction", 0.80),
    )
    ircot_runner = IRCoTControlledRunner.from_config(cfg)

    records = list(existing_records)
    mode = "a" if args.resume else "w"

    with open(pred_path, mode, encoding="utf-8") as fout:
        for ex in tqdm(examples, desc=f"{args.dataset}/{args.split}/{args.system}/{args.retriever}"):
            if ex.question_id in done_ids:
                continue

            retriever = ret_factory.build_for_example(ex)
            runner_item = ex.to_runner_item()
            tracker = Tracker()
            err_msg = None

            try:
                if args.system == "erag_adaptive":
                    trace = engine.run(
                        runner_item,
                        retriever,
                        llm,
                        nli=nli,
                        cfg=cfg,
                        tracker=tracker,
                        retriever_name=args.retriever,
                    )
                    pred = trace.prediction
                    abstained = trace.abstained or is_unknown(pred)
                    rec_val, all_gold = compute_evidence_recall(trace.pool_passages, ex)
                    raw_conf_cal = float(trace.epistemic_state.get("answer_confidence", 0.0))
                    conf_cal = 0.0 if abstained else raw_conf_cal

                    rec_dict = {
                        "question_id": ex.question_id,
                        "dataset": ex.dataset,
                        "system": "erag_adaptive",
                        "retriever": args.retriever,
                        "question": ex.question,
                        "gold_answer": ex.gold_answer,
                        "prediction": pred,
                        "draft_answer": trace.draft_answer,
                        "em": exact_match(pred, ex.gold_answer),
                        "f1": f1_score(pred, ex.gold_answer),
                        "abstained": bool(abstained),
                        "completed_by_evidence": trace.completed_by_evidence,
                        "output_reason": trace.output_reason,
                        "stop_reason": trace.stop_reason,
                        "total_hops": trace.total_hops,
                        "evidence_recall": rec_val,
                        "all_gold": all_gold,
                        "raw_epistemic_confidence": raw_conf_cal,
                        "confidence_for_calibration": conf_cal,
                        "pool_titles": trace.pool_titles,
                        "pool_passages": trace.pool_passages,
                        "query_profile": trace.query_profile,
                        "epistemic_state": trace.epistemic_state,
                        "adaptive_decisions": trace.adaptive_decisions,
                        "budget_trace": trace.budget_trace,
                        "graph_snapshot": trace.graph_snapshot,
                        "error": None,
                    }
                else:
                    trace = ircot_runner.run(
                        runner_item,
                        retriever,
                        llm,
                        cfg=cfg,
                        tracker=tracker,
                        retriever_name=args.retriever,
                    )
                    pred = trace.prediction
                    abstained = is_unknown(pred)
                    rec_val, all_gold = compute_evidence_recall(trace.pool_passages, ex)

                    rec_dict = {
                        "question_id": ex.question_id,
                        "dataset": ex.dataset,
                        "system": "ircot_controlled",
                        "retriever": args.retriever,
                        "question": ex.question,
                        "gold_answer": ex.gold_answer,
                        "prediction": pred,
                        "em": exact_match(pred, ex.gold_answer),
                        "f1": f1_score(pred, ex.gold_answer),
                        "abstained": bool(abstained),
                        "stop_reason": trace.stop_reason,
                        "total_hops": trace.total_hops,
                        "steps": trace.steps,
                        "evidence_recall": rec_val,
                        "all_gold": all_gold,
                        "raw_epistemic_confidence": 0.0 if abstained else 1.0,
                        "confidence_for_calibration": 0.0 if abstained else 1.0,
                        "pool_titles": trace.pool_titles,
                        "pool_passages": trace.pool_passages,
                        "budget_trace": trace.budget_trace,
                        "deviations_metadata": trace.deviations_metadata,
                        "error": None,
                    }
            except Exception as exc:
                err_msg = repr(exc)
                rec_dict = {
                    "question_id": ex.question_id,
                    "dataset": ex.dataset,
                    "system": args.system,
                    "retriever": args.retriever,
                    "question": ex.question,
                    "gold_answer": ex.gold_answer,
                    "prediction": "unknown",
                    "em": 0.0,
                    "f1": 0.0,
                    "abstained": True,
                    "stop_reason": "runtime_error",
                    "total_hops": 0,
                    "evidence_recall": 0.0,
                    "all_gold": False,
                    "confidence_for_calibration": 0.0,
                    "budget_trace": {"llm_calls": tracker.llm_calls, "wall_clock_ms": 0.0},
                    "error": err_msg,
                }

            fout.write(json.dumps(rec_dict, ensure_ascii=False) + "\n")
            fout.flush()
            records.append(rec_dict)

    if nli is not None:
        nli._save_memo()
    llm.close()

    peak_ram = get_peak_ram_mb()
    summary = summarize_records(records, args.dataset, args.system, args.retriever, peak_ram)

    with open(out_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    meta = {
        "exp_id": args.exp_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_head_sha(),
        "config_path": args.config,
        "config_sha256": hashlib.sha256(open(args.config, "rb").read()).hexdigest(),
        "dataset": args.dataset,
        "split": args.split,
        "split_file": in_path,
        "split_sha256": hashlib.sha256(open(in_path, "rb").read()).hexdigest(),
        "system": args.system,
        "retriever": args.retriever,
        "n_examples": len(records),
        "peak_ram_mb": peak_ram,
    }
    with open(out_dir / "experiment_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

