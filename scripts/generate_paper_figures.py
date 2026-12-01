"""
Generates high-DPI (300 DPI) publication figures for the 6-page Springer LNCS paper
directly from verified Phase 9 frozen Test-400 artifacts.
Features a redesigned multi-stage architecture diagram with inline Epistemic DAG visual.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

BASE_DIR = Path(r"D:\erag")
EXP_DIR = BASE_DIR / "research" / "experiments" / "erag_adaptive" / "phase9_test_frozen"
FIG_DIR = BASE_DIR / "research" / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.titlesize": 9.8,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.6,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def make_fig1():
    """Publication-grade 4-stage E-RAG Adaptive Architecture Diagram with inline DAG & Manhattan routing."""
    fig, ax = plt.subplots(figsize=(11.2, 4.9))
    ax.set_xlim(0, 112)
    ax.set_ylim(0, 49)
    ax.axis("off")

    # Background stage swimlanes
    stages = [
        (1.0,  2.0, 21.5, 42.0, "#F7F9FC", "#CBD5E1", "I. Profiling & Budget"),
        (24.5, 2.0, 23.0, 42.0, "#F5F8FA", "#CBD5E1", "II. Retrieval & Synthesis"),
        (49.5, 2.0, 32.0, 42.0, "#F6FAF7", "#B7DFC2", "III. Verification & Epistemic DAG"),
        (83.5, 2.0, 27.5, 42.0, "#FFFBF2", "#E6CFA0", "IV. Utility Gate & Decision"),
    ]
    for sx, sy, sw, sh, fc, ec, title in stages:
        band = patches.FancyBboxPatch(
            (sx, sy), sw, sh, boxstyle="round,pad=0.3,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=0.9, linestyle="-", zorder=0
        )
        ax.add_patch(band)
        ax.text(sx + sw / 2, sy + sh - 1.6, title, ha="center", va="center",
                fontsize=8.2, fontweight="bold", color="#334155")

    def card(x, y, w, h, title, sub="", fc="#FFFFFF", ec="#1E3A5F", lw=1.3, t_col="#0F172A", s_col="#475569", t_sz=8.0):
        # Soft drop shadow
        sh = patches.FancyBboxPatch(
            (x + 0.35, y - 0.35), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
            facecolor="#CBD5E1", edgecolor="none", alpha=0.45, zorder=1
        )
        ax.add_patch(sh)
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
        )
        ax.add_patch(rect)
        if sub:
            ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
                    fontsize=t_sz, fontweight="bold", color=t_col, zorder=3)
            ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                    fontsize=t_sz - 1.25, color=s_col, zorder=3)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=t_sz, fontweight="bold", color=t_col, zorder=3)

    def orth_arrow(pts, label=None, lx=None, ly=None, col="#1E3A5F", ls="-", lw=1.25):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if len(pts) > 2:
            ax.plot(xs[:-1], ys[:-1], color=col, lw=lw, ls=ls, zorder=4)
        ax.annotate(
            "", xy=pts[-1], xytext=pts[-2],
            arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, ls=ls, shrinkA=0, shrinkB=2),
            zorder=4
        )
        if label:
            tx = lx if lx is not None else (xs[0] + xs[-1]) / 2
            ty = ly if ly is not None else (ys[0] + ys[-1]) / 2
            ax.text(tx, ty, label, ha="center", va="center", fontsize=6.9, color=col, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92), zorder=5)

    # --- Stage I: Profiling & Budget ---
    card(2.8, 30.5, 18.0, 9.2, "Query Analyzer (q)", "Type, Entities, Bridge Risk\nInitial top-$k_0 \\in \\{1, 2, 3, 4\\}$", fc="#EFF6FF", ec="#1D4ED8")
    card(2.8, 14.5, 18.0, 10.5, "Budget Manager", "Dynamic Soft Allocations\n12 Telemetry Metrics &\nCentralized Safety Ceilings", fc="#FEF3C7", ec="#B45309")
    card(2.8, 3.8, 18.0, 6.8, "Frozen Policy Config", "configs/adaptive.yaml\n46-File SHA-256 Freeze", fc="#F8FAFC", ec="#64748B", t_sz=7.5)

    # --- Stage II: Retrieval & Synthesis ---
    card(26.5, 30.5, 19.0, 9.2, "Retrieval Controller", "BM25+ | MiniLM | BGE\nDynamic Gap-Targeted top-k", fc="#EFF6FF", ec="#1D4ED8")
    card(26.5, 17.5, 19.0, 8.8, "Candidate Synthesis", "Initial Draft A0 (T=0.0)\nShared Reader Prompt", fc="#FFFFFF", ec="#334155")
    card(26.5, 4.2, 19.0, 8.2, "Conditional SC (T=0.7)", "0..5 Samples (No k≥2 Rule)\nSkipped if Support=0 or Veto", fc="#FEF3C7", ec="#B45309", t_sz=7.6)

    # --- Stage III: Verification & Epistemic DAG ---
    card(51.5, 30.5, 28.0, 9.2, "Claim Decomposer & Integrity Guard", "Bypass on Crisp 1-Hop | Strip 'Answer:' Prefix\nBlock Entity Swaps & Unintended Negations", fc="#FFFFFF", ec="#334155")
    card(51.5, 18.0, 28.0, 8.8, "Dual-Granularity NLI (DeBERTa-v3)", "Primary Win-2 + Neutral-Only Win-1 Rescue\nEntity-Matched Sentence Negation Scoping", fc="#EFF6FF", ec="#1D4ED8")

    # Inline Visual Epistemic DAG Box in Stage III bottom
    dag_bg = patches.FancyBboxPatch(
        (51.8, 3.8), 27.4, 11.2, boxstyle="round,pad=0.25,rounding_size=0.8",
        facecolor="#ECFDF5", edgecolor="#047857", linewidth=1.25, zorder=2
    )
    ax.add_patch(dag_bg)
    ax.text(65.5, 13.7, "Epistemic Dependency DAG (Weakest-Link t-Norm)", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color="#065F46", zorder=3)
    # Mini graph nodes inside DAG box
    for nx, ny, lbl, col in [
        (56.0, 9.8, "e1", "#DBEAFE"),
        (56.0, 5.8, "e2", "#FEE2E2"),
        (65.0, 9.8, "c0 (Bridge)", "#FFFFFF"),
        (74.2, 7.6, "c1 (Ans)", "#D1FAE5"),
    ]:
        nw = 4.2 if lbl.startswith("e") else 6.8
        nh = 2.4
        b = patches.FancyBboxPatch((nx - nw/2, ny - nh/2), nw, nh, boxstyle="round,pad=0.1,rounding_size=0.4",
                                   fc=col, ec="#065F46" if not lbl=="e2" else "#B91C1C", lw=0.9, zorder=3)
        ax.add_patch(b)
        ax.text(nx, ny, lbl, ha="center", va="center", fontsize=6.6, fontweight="bold", color="#0F172A", zorder=4)
    ax.annotate("", xy=(61.5, 9.8), xytext=(58.2, 9.8), arrowprops=dict(arrowstyle="-|>", color="#047857", lw=1.0), zorder=4)
    ax.text(59.8, 10.9, "SUP", fontsize=5.8, ha="center", color="#047857", fontweight="bold", zorder=4)
    ax.annotate("", xy=(70.7, 8.2), xytext=(68.5, 9.4), arrowprops=dict(arrowstyle="-|>", color="#1E293B", lw=1.0), zorder=4)
    ax.text(69.7, 9.7, "DEP", fontsize=5.8, ha="center", color="#1E293B", fontweight="bold", zorder=4)
    ax.annotate("", xy=(70.7, 7.0), xytext=(58.2, 5.8), arrowprops=dict(arrowstyle="-|>", color="#B91C1C", lw=1.0), zorder=4)
    ax.text(64.5, 5.4, "CON (Entity-Scoped)", fontsize=5.8, ha="center", color="#B91C1C", fontweight="bold", zorder=4)

    # --- Stage IV: Utility Gate & Decision ---
    card(85.5, 29.8, 23.5, 9.8, "Epistemic State S_t (6 Vars)", "conf(A) = min eff(c) | Ev. Suff.\nDep. Complete | Contradiction Risk", fc="#ECFDF5", ec="#047857")
    card(85.5, 16.8, 23.5, 9.6, "Marginal Utility Gate", "ΔU = E[Δconf] / ΔCost ≥ γ_min\nHop-0 Fast Exit if conf(A) ≥ θ_fast", fc="#FEF3C7", ec="#B45309")
    card(85.5, 3.8, 11.2, 8.6, "Verified\nAnswer", "conf ≥ θ_abs\n& No Veto", fc="#DCFCE7", ec="#15803D", t_sz=7.6)
    card(98.0, 3.8, 11.2, 8.6, "Abstain\n('unknown')", "Veto ≥ θ_con\nor Low Supp.", fc="#FEE2E2", ec="#B91C1C", t_sz=7.5)

    # --- Clean Orthogonal Arrows ---
    orth_arrow([(20.8, 35.1), (26.5, 35.1)], label="k0", lx=23.6, ly=36.5)
    orth_arrow([(11.8, 30.5), (11.8, 25.0)])
    orth_arrow([(11.8, 10.6), (11.8, 14.5)], ls=":", col="#64748B")
    orth_arrow([(20.8, 19.8), (26.5, 19.8)], ls="--", col="#B45309")

    orth_arrow([(36.0, 30.5), (36.0, 26.3)], label="Pool P_t", lx=39.2, ly=28.4)
    orth_arrow([(36.0, 12.4), (36.0, 17.5)], label="SC Consensus", lx=40.6, ly=14.9, col="#B45309", ls="--")
    orth_arrow([(45.5, 21.9), (48.5, 21.9), (48.5, 35.1), (51.5, 35.1)], label="A0", lx=48.5, ly=28.8)
    orth_arrow([(45.5, 33.8), (47.8, 33.8), (47.8, 23.8), (51.5, 23.8)], ls=":", col="#475569")

    orth_arrow([(65.5, 30.5), (65.5, 26.8)], label="Subclaims C", lx=70.5, ly=28.6)
    orth_arrow([(65.5, 18.0), (65.5, 15.0)], label="p_ent, p_con", lx=70.8, ly=16.5)
    orth_arrow([(79.2, 9.4), (82.4, 9.4), (82.4, 34.7), (85.5, 34.7)], label="eff(c)", lx=82.4, ly=22.4, col="#047857")

    orth_arrow([(97.2, 29.8), (97.2, 26.4)], label="S_t", lx=99.2, ly=28.1, col="#047857")
    orth_arrow([(91.1, 16.8), (91.1, 12.4)], label="Accept", lx=88.5, ly=14.6, col="#15803D")
    orth_arrow([(103.6, 16.8), (103.6, 12.4)], label="Veto", lx=106.0, ly=14.6, col="#B91C1C")

    # Conditional SC arrow along bottom channel
    orth_arrow([(85.5, 18.8), (81.2, 18.8), (81.2, 2.7), (36.0, 2.7), (36.0, 4.2)],
               label="Conditional SC (Only if Support>0 & Uncertain)", lx=58.0, ly=1.6, col="#B45309", ls="--")

    # Top Adaptive Hop-t+1 Loopback
    orth_arrow([(97.2, 39.6), (97.2, 46.8), (36.0, 46.8), (36.0, 39.7)],
               label="Hop t+1: Target Unresolved Gap c* = argmin eff(c) -> Expand Pool (No Mandatory Hop or SC)",
               lx=66.5, ly=47.8, col="#B45309")

    plt.tight_layout(pad=0.25)
    out = FIG_DIR / "fig1_architecture.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved redesigned", out)


def load_summaries():
    data = {}
    for ds in ["hotpotqa", "2wikimultihopqa", "musique"]:
        for ret in ["bm25", "minilm", "bge"]:
            for sys_name in ["ircot_controlled", "erag_adaptive"]:
                p = EXP_DIR / ds / "test" / sys_name / ret / "metrics_summary.json"
                with open(p, "r", encoding="utf-8") as f:
                    data[(ds, ret, sys_name)] = json.load(f)
    return data


def make_fig2(data):
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.25))
    labels = [
        "HP\nBM25", "HP\nMini", "HP\nBGE",
        "2W\nBM25", "2W\nMini", "2W\nBGE",
        "MQ\nBM25", "MQ\nMini", "MQ\nBGE",
    ]
    keys = [
        ("hotpotqa", "bm25"), ("hotpotqa", "minilm"), ("hotpotqa", "bge"),
        ("2wikimultihopqa", "bm25"), ("2wikimultihopqa", "minilm"), ("2wikimultihopqa", "bge"),
        ("musique", "bm25"), ("musique", "minilm"), ("musique", "bge"),
    ]
    x = np.arange(len(keys))
    w = 0.36

    panels = [
        ("exact_match", "(a) Exact Match Accuracy (Higher Better)", "Exact Match", (0.0, 0.62)),
        ("evidence_recall", "(b) Evidence Recall (Higher Better)", "Evidence Recall", (0.35, 1.06)),
        ("ece_10bin", "(c) Expected Calibration Error (Lower Better)", "ECE (10-bin)", (0.0, 0.45)),
    ]

    for ax, (metric, title, ylabel, ylim) in zip(axes, panels):
        ir_vals = [data[(ds, ret, "ircot_controlled")][metric] for ds, ret in keys]
        er_vals = [data[(ds, ret, "erag_adaptive")][metric] for ds, ret in keys]

        ax.bar(x - w / 2, ir_vals, width=w, label="IRCoT-Controlled", color="#8FAADC", edgecolor="#2F5597", linewidth=0.6)
        b2 = ax.bar(x + w / 2, er_vals, width=w, label="E-RAG Adaptive", color="#1F4E79", edgecolor="#0D2B45", linewidth=0.6)

        ax.set_title(title, fontweight="bold", pad=5)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=6.8)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.axvline(2.5, color="#CCCCCC", linestyle=":", linewidth=0.9)
        ax.axvline(5.5, color="#CCCCCC", linestyle=":", linewidth=0.9)

        for rect in b2:
            val = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, val + 0.008, f"{val:.2f}",
                    ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#0D2B45",
                    rotation=90 if metric == "ece_10bin" else 0)

    axes[0].legend(loc="upper right", frameon=True, framealpha=0.92)
    plt.tight_layout(w_pad=1.4)
    out = FIG_DIR / "fig2_benchmark_comparison.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def make_fig3(data):
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.15))

    ax = axes[0]
    cov_levels = np.linspace(0.20, 1.00, 17)
    for ds, ds_lbl, col_er, col_ir in [
        ("hotpotqa", "HotpotQA BGE", "#1F4E79", "#7F9FD9"),
        ("musique", "MuSiQue BGE", "#2E7D32", "#90C994"),
    ]:
        with open(EXP_DIR / ds / "test" / "erag_adaptive" / "bge" / "predictions.jsonl", "r", encoding="utf-8") as f:
            er_recs = [json.loads(l) for l in f if l.strip()]
        with open(EXP_DIR / ds / "test" / "ircot_controlled" / "bge" / "predictions.jsonl", "r", encoding="utf-8") as f:
            ir_recs = [json.loads(l) for l in f if l.strip()]

        er_sorted = sorted(er_recs, key=lambda r: r.get("raw_epistemic_confidence", r.get("confidence_for_calibration", 0.0)), reverse=True)
        ir_sorted = sorted(ir_recs, key=lambda r: r.get("confidence_for_calibration", 0.0), reverse=True)

        er_ems = [np.mean([x["em"] for x in er_sorted[:max(1, int(round(c * len(er_sorted))))]]) for c in cov_levels]
        ir_ems = [np.mean([x["em"] for x in ir_sorted[:max(1, int(round(c * len(ir_sorted))))]]) for c in cov_levels]

        ax.plot(cov_levels * 100, er_ems, "-o", markersize=2.8, lw=1.5, color=col_er, label=f"E-RAG ({ds_lbl})")
        ax.plot(cov_levels * 100, ir_ems, "--s", markersize=2.6, lw=1.2, color=col_ir, label=f"IRCoT ({ds_lbl})")

    ax.set_title("(a) Selective EM vs. Coverage (BGE)", fontweight="bold", pad=5)
    ax.set_xlabel("Coverage (% Answered)")
    ax.set_ylabel("Selective Exact Match")
    ax.set_ylim(0.22, 0.70)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=6.6, frameon=True)

    ax = axes[1]
    ds_markers = {"hotpotqa": "o", "2wikimultihopqa": "^", "musique": "D"}
    ds_names = {"hotpotqa": "HotpotQA", "2wikimultihopqa": "2WikiQA", "musique": "MuSiQue"}
    for ds in ["hotpotqa", "2wikimultihopqa", "musique"]:
        for i, ret in enumerate(["bm25", "minilm", "bge"]):
            m_ir = data[(ds, ret, "ircot_controlled")]
            m_er = data[(ds, ret, "erag_adaptive")]
            ax.scatter(m_ir["cost_per_1k_usd"], m_ir["exact_match"], marker=ds_markers[ds], s=36,
                       color="#8FAADC", edgecolor="#2F5597", zorder=3,
                       label=f"IRCoT {ds_names[ds]}" if i == 0 else None)
            ax.scatter(m_er["cost_per_1k_usd"], m_er["exact_match"], marker=ds_markers[ds], s=46,
                       color="#1F4E79", edgecolor="#0D2B45", zorder=4,
                       label=f"E-RAG {ds_names[ds]}" if i == 0 else None)
            ax.plot([m_ir["cost_per_1k_usd"], m_er["cost_per_1k_usd"]],
                    [m_ir["exact_match"], m_er["exact_match"]],
                    color="#BBBBBB", lw=0.8, zorder=1)
    ax.set_title("(b) Cost ($/1k) vs. Exact Match", fontweight="bold", pad=5)
    ax.set_xlabel("API Cost per 1,000 Queries (USD)")
    ax.set_ylabel("Exact Match")
    ax.set_ylim(0.15, 0.62)
    ax.set_xlim(0.24, 0.80)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=6.1, ncol=2, frameon=True, framealpha=0.92)

    ax = axes[2]
    ds_list = ["hotpotqa", "2wikimultihopqa", "musique"]
    ds_lbls = ["HotpotQA\n(BGE)", "2WikiQA\n(BGE)", "MuSiQue\n(BGE)"]
    hop_buckets = {0: [], 1: [], 2: [], "3+": []}
    for ds in ds_list:
        with open(EXP_DIR / ds / "test" / "erag_adaptive" / "bge" / "predictions.jsonl", "r", encoding="utf-8") as f:
            recs = [json.loads(l) for l in f if l.strip()]
        n = len(recs)
        hop_buckets[0].append(sum(1 for r in recs if r.get("total_hops", 0) == 0) / n * 100)
        hop_buckets[1].append(sum(1 for r in recs if r.get("total_hops", 0) == 1) / n * 100)
        hop_buckets[2].append(sum(1 for r in recs if r.get("total_hops", 0) == 2) / n * 100)
        hop_buckets["3+"].append(sum(1 for r in recs if r.get("total_hops", 0) >= 3) / n * 100)

    x_pos = np.arange(len(ds_list))
    bottom = np.zeros(len(ds_list))
    colors = ["#2E7D32", "#4E9A51", "#1F4E79", "#B37400"]
    lbls = ["Hop 0 (Fast Exit)", "Hop 1", "Hop 2", "Hop 3–4"]
    for (hk, vals), col, lb in zip(hop_buckets.items(), colors, lbls):
        vals_arr = np.array(vals)
        ax.bar(x_pos, vals_arr, bottom=bottom, width=0.52, color=col, edgecolor="white", linewidth=0.7, label=lb)
        for xi, v, b in zip(x_pos, vals_arr, bottom):
            if v >= 7.0:
                ax.text(xi, b + v / 2, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=7.0, fontweight="bold")
        bottom += vals_arr

    ax.set_title("(c) Dynamic Hop Allocation (% Queries)", fontweight="bold", pad=5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(ds_lbls)
    ax.set_ylabel("Share of Queries (%)")
    ax.set_ylim(0, 126)
    ax.legend(loc="upper center", ncol=2, fontsize=6.4, frameon=True, framealpha=0.95)

    plt.tight_layout(w_pad=1.4)
    out = FIG_DIR / "fig3_dynamics_calibration_pareto.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    make_fig1()
    data = load_summaries()
    make_fig2(data)
    make_fig3(data)
