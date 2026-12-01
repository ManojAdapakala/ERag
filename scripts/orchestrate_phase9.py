"""
Phase 9 Sequential Benchmark Orchestrator
Executes all 18 benchmark cells on frozen Test-400 splits.
Runs sequentially to respect CPU and memory limits (< 2.15 GB working set).
"""
import os
import sys
import subprocess
import time
from datetime import datetime, timezone

BASE_DIR = r"D:\erag"
PYTHON_EXE = os.path.join(BASE_DIR, ".venv", "Scripts", "python.exe")
EXP_ID = "phase9_test_frozen"
LOG_DIR = os.path.join(BASE_DIR, "research", "experiments", "erag_adaptive", EXP_ID)
os.makedirs(LOG_DIR, exist_ok=True)
MASTER_LOG = os.path.join(LOG_DIR, "orchestrator_log.txt")

CELLS = [
    # 1. HotpotQA Test-400 (Continuity Baseline)
    {"dataset": "hotpotqa", "system": "ircot_controlled", "retriever": "bm25"},
    {"dataset": "hotpotqa", "system": "ircot_controlled", "retriever": "minilm"},
    {"dataset": "hotpotqa", "system": "ircot_controlled", "retriever": "bge"},
    {"dataset": "hotpotqa", "system": "erag_adaptive", "retriever": "bm25"},
    {"dataset": "hotpotqa", "system": "erag_adaptive", "retriever": "minilm"},
    {"dataset": "hotpotqa", "system": "erag_adaptive", "retriever": "bge"},

    # 2. 2WikiMultiHopQA Test-400 (Generalization)
    {"dataset": "2wikimultihopqa", "system": "ircot_controlled", "retriever": "bm25"},
    {"dataset": "2wikimultihopqa", "system": "ircot_controlled", "retriever": "minilm"},
    {"dataset": "2wikimultihopqa", "system": "ircot_controlled", "retriever": "bge"},
    {"dataset": "2wikimultihopqa", "system": "erag_adaptive", "retriever": "bm25"},
    {"dataset": "2wikimultihopqa", "system": "erag_adaptive", "retriever": "minilm"},
    {"dataset": "2wikimultihopqa", "system": "erag_adaptive", "retriever": "bge"},

    # 3. MuSiQue Test-400 (Compositional Reasoning)
    {"dataset": "musique", "system": "ircot_controlled", "retriever": "bm25"},
    {"dataset": "musique", "system": "ircot_controlled", "retriever": "minilm"},
    {"dataset": "musique", "system": "ircot_controlled", "retriever": "bge"},
    {"dataset": "musique", "system": "erag_adaptive", "retriever": "bm25"},
    {"dataset": "musique", "system": "erag_adaptive", "retriever": "minilm"},
    {"dataset": "musique", "system": "erag_adaptive", "retriever": "bge"},
]

def log(msg: str):
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    line = f"[{timestamp}] {msg}"
    print(line, flush=True)
    with open(MASTER_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")

def main():
    log(f"Starting Phase 9 Sequential Benchmark Execution (18 cells, N=400 per cell)")
    
    # Step 1: Pre-flight verify code freeze
    log("Verifying Phase 8 code freeze manifest...")
    res = subprocess.run([PYTHON_EXE, "scripts/verify_freeze.py"], cwd=BASE_DIR, capture_output=True, text=True)
    if res.returncode != 0:
        log(f"CRITICAL: Freeze verification failed!\n{res.stdout}\n{res.stderr}")
        sys.exit(1)
    log("Freeze verified successfully. Working tree is 100% compliant.")

    total_cells = len(CELLS)
    for idx, cell in enumerate(CELLS, 1):
        ds = cell["dataset"]
        sys_name = cell["system"]
        ret = cell["retriever"]
        cell_desc = f"{ds} | {sys_name} | {ret} ({idx}/{total_cells})"
        
        # Check if already completed
        summary_file = os.path.join(LOG_DIR, ds, "test", sys_name, ret, "metrics_summary.json")
        pred_file = os.path.join(LOG_DIR, ds, "test", sys_name, ret, "predictions.jsonl")
        
        if os.path.exists(summary_file) and os.path.exists(pred_file):
            # Check count
            with open(pred_file, "r", encoding="utf-8") as pf:
                lines = [l for l in pf if l.strip()]
            if len(lines) >= 400:
                log(f"SKIPPING cell {cell_desc}: Already completed with {len(lines)} records.")
                continue

        log(f"--- STARTING CELL {cell_desc} ---")
        cmd = [
            PYTHON_EXE,
            "scripts/run_adaptive_benchmark.py",
            "--config", "configs/adaptive.yaml",
            "--dataset", ds,
            "--split", "test",
            "--system", sys_name,
            "--retriever", ret,
            "--exp-id", EXP_ID,
            "--allow-test",
            "--resume"
        ]
        
        start_t = time.time()
        proc = subprocess.run(cmd, cwd=BASE_DIR)
        elapsed = time.time() - start_t
        
        if proc.returncode != 0:
            log(f"ERROR: Cell {cell_desc} exited with code {proc.returncode} after {elapsed:.1f}s.")
            sys.exit(proc.returncode)
        
        log(f"COMPLETED CELL {cell_desc} in {elapsed:.1f}s ({elapsed/60:.2f}m).")

    log("ALL 18 BENCHMARK CELLS COMPLETED SUCCESSFULLY!")

if __name__ == "__main__":
    main()

