"""Generates 4 publication-grade 350-DPI figures for the 8-page Springer LNCS paper
directly from verified Phase 9 frozen Test-400 logs and cost_effectiveness_matrix_test400.csv.
"""
import csv
import json
from pathlib import Path
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

BASE_DIR = Path(r"D:\erag")
EXP_DIR = BASE_DIR / "research" / "experiments" / "erag_adaptive" / "phase9_test_frozen"
COST_CSV = BASE_DIR / "research" / "cost" / "cost_effectiveness_matrix_test400.csv"
FIG_DIR = BASE_DIR / "research" / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.0,
    "axes.titlesize": 9.8,
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.7,
    "legend.fontsize": 7.4,
    "figure.dpi": 350,
    "savefig.dpi": 350,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def make_arch_v2():
    """Fig. 1: Redesigned 4-stage E-RAG Adaptive architecture with clean typography and zero overlapping channels."""
    fig, ax = plt.subplots(figsize=(11.6, 5.5))
    ax.set_xlim(0, 116)
    ax.set_ylim(0, 55)
    ax.axis("off")

    stages = [
        (1.2,  5.5, 22.0, 42.5, "#F8FAFC", "#CBD5E1", "I. Query Profiling & Budget"),
        (25.2, 5.5, 24.5, 42.5, "#F4F7FB", "#CBD5E1", "II. Isolated Retrieval & Synthesis"),
        (51.7, 5.5, 34.5, 42.5, "#F4FAF7", "#A7F3D0", "III. Verification & Epistemic DAG"),
        (88.2, 5.5, 26.6, 42.5, "#FFFDF5", "#FDE68A", "IV. Marginal-Utility Decision Gate"),
    ]
    for sx, sy, sw, sh, fc, ec, title in stages:
        band = patches.FancyBboxPatch(
            (sx, sy), sw, sh, boxstyle="round,pad=0.35,rounding_size=1.1",
            facecolor=fc, edgecolor=ec, linewidth=1.0, zorder=0
        )
        ax.add_patch(band)
        ax.text(sx + sw / 2, sy + sh - 1.65, title, ha="center", va="center",
                fontsize=8.3, fontweight="bold", color="#1E293B")

    def card(x, y, w, h, title, sub="", fc="#FFFFFF", ec="#1E3A5F", lw=1.25, t_col="#0F172A", s_col="#475569", t_sz=8.0):
        sh = patches.FancyBboxPatch(
            (x + 0.3, y - 0.3), w, h, boxstyle="round,pad=0.22,rounding_size=0.75",
            facecolor="#CBD5E1", edgecolor="none", alpha=0.40, zorder=1
        )
        ax.add_patch(sh)
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.22,rounding_size=0.75",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
        )
        ax.add_patch(rect)
        if sub:
            ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
                    fontsize=t_sz, fontweight="bold", color=t_col, zorder=3)
            ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                    fontsize=t_sz - 1.25, color=s_col, zorder=3, linespacing=1.22)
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
            arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, ls=ls, shrinkA=0, shrinkB=2, mutation_scale=11),
            zorder=4
        )
        if label:
            tx = lx if lx is not None else (xs[0] + xs[-1]) / 2
            ty = ly if ly is not None else (ys[0] + ys[-1]) / 2
            ax.text(tx, ty, label, ha="center", va="center", fontsize=6.9, color=col, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec=col, lw=0.45, alpha=0.96), zorder=5)

    # --- Stage I ---
    card(2.8, 33.8, 18.8, 9.6, "Query Analyzer ($q$)",
         "Subtype, Entities, Bridge Risk $r_b$\nInitial Fan-Out $k_0 \\in \\{1,2,3,4\\}$", fc="#EFF6FF", ec="#1D4ED8")
    card(2.8, 19.8, 18.8, 9.8, "Adaptive Budget Manager",
         "Uncertainty Tier $U_0 \\rightarrow$ Soft Quota\n10 Emergency Safety Ceilings", fc="#FEF3C7", ec="#B45309")
    card(2.8, 7.2, 18.8, 8.2, "Phase 8 SHA-256 Freeze",
         "46 Locked Code & YAML Artifacts\nSQLite LLM + MD5 NLI Caches", fc="#F1F5F9", ec="#64748B", t_sz=7.5)

    # --- Stage II ---
    card(27.0, 33.8, 21.0, 9.6, "Adaptive Retrieval Controller",
         "BM25+ | MiniLM-384 | BGE-768\nTargeted EIG + Lexical Fallback", fc="#EFF6FF", ec="#1D4ED8")
    card(27.0, 20.0, 21.0, 9.6, "Candidate Synthesis (Groq)",
         "Initial Draft $A_0$ ($T=0.0$)\nStrict Zero-Leakage Passage Pool $P_t$", fc="#FFFFFF", ec="#334155")
    card(27.0, 7.2, 21.0, 8.4, "Conditional SC ($T=0.7$)",
         "Trigger iff $0.35 \\leq \\mathrm{eff}(A) \\leq 0.80$\n$0..5$ Samples (Skipped if Vetoed)", fc="#FEF3C7", ec="#B45309", t_sz=7.5)

    # --- Stage III ---
    card(53.4, 34.0, 31.0, 9.4, "Claim Decomposer & Integrity Guards",
         "Strip 'Answer:' Prefix | Terminal Punctuation Norm.\nBlock Entity Swaps & Orphaned Bridge Links", fc="#FFFFFF", ec="#334155")
    card(53.4, 21.0, 31.0, 9.4, "Dual-Granularity & Joint Cross-Passage NLI",
         "CPU DeBERTa-v3: Win-2 + Neutral Win-1 Rescue + joint_$c^*$\nEntity/Numeral Match & Same-Passage Conflict Masking", fc="#EFF6FF", ec="#1D4ED8")

    # Inline Visual DAG box
    dag_bg = patches.FancyBboxPatch(
        (53.4, 7.2), 31.0, 10.6, boxstyle="round,pad=0.22,rounding_size=0.75",
        facecolor="#ECFDF5", edgecolor="#047857", linewidth=1.25, zorder=2
    )
    ax.add_patch(dag_bg)
    ax.text(68.9, 16.5, "Epistemic Dependency DAG (Weakest-Link Propagation)", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color="#065F46", zorder=3)
    nodes = [
        (57.2, 12.6, "$e_1$", "#DBEAFE", "#1D4ED8", 3.8),
        (57.2, 8.8,  "$e_2$", "#FEE2E2", "#B91C1C", 3.8),
        (67.2, 12.6, "$c_0$ (Bridge)", "#FFFFFF", "#047857", 7.6),
        (78.8, 10.6, "$c_1$ (Ans)", "#D1FAE5", "#047857", 7.2),
    ]
    for nx, ny, lbl, col, ecol, nw in nodes:
        b = patches.FancyBboxPatch((nx - nw / 2, ny - 1.2), nw, 2.4, boxstyle="round,pad=0.08,rounding_size=0.38",
                                   fc=col, ec=ecol, lw=0.95, zorder=3)
        ax.add_patch(b)
        ax.text(nx, ny, lbl, ha="center", va="center", fontsize=6.7, fontweight="bold", color="#0F172A", zorder=4)
    ax.annotate("", xy=(63.3, 12.6), xytext=(59.2, 12.6), arrowprops=dict(arrowstyle="-|>", color="#047857", lw=1.0), zorder=4)
    ax.text(61.25, 13.9, "SUP", fontsize=5.8, ha="center", color="#047857", fontweight="bold", zorder=4)
    ax.annotate("", xy=(75.1, 11.4), xytext=(71.1, 12.6), arrowprops=dict(arrowstyle="-|>", color="#1E293B", lw=1.0), zorder=4)
    ax.text(73.3, 13.0, "DEP", fontsize=5.8, ha="center", color="#1E293B", fontweight="bold", zorder=4)
    ax.annotate("", xy=(75.1, 9.7), xytext=(59.2, 8.8), arrowprops=dict(arrowstyle="-|>", color="#B91C1C", lw=1.0), zorder=4)
    ax.text(67.2, 8.2, "CON (Entity-Scoped)", fontsize=5.7, ha="center", color="#B91C1C", fontweight="bold", zorder=4)

    # --- Stage IV ---
    card(89.9, 33.8, 23.2, 9.6, "Epistemic State $S_t$",
         "Heuristic Belief: $\\mathrm{eff}(A) = \\min\\,\\mathrm{eff}(c_j)$\nSupp., Dep. Complete, Veto Risk", fc="#ECFDF5", ec="#047857")
    card(89.9, 20.6, 23.2, 9.6, "Marginal-Utility Gate",
         "Hop-0 Exit iff $\\mathrm{eff}(A) \\geq 0.80$\nContinue iff $\\Delta U \\geq 0.15,\\, \\Delta E \\geq 0.03$", fc="#FEF3C7", ec="#B45309")
    card(89.9, 7.2, 10.9, 9.0, "Verified\nAnswer", "$\\mathrm{eff} \\geq 0.40$\nNo Veto", fc="#DCFCE7", ec="#15803D", t_sz=7.6)
    card(102.2, 7.2, 10.9, 9.0, "Abstain\n('unknown')", "Veto $\\geq 0.80$\nor Low $\\mathrm{eff}$", fc="#FEE2E2", ec="#B91C1C", t_sz=7.5)

    # --- Clean Arrows & Dedicated Channels ---
    orth_arrow([(21.6, 38.6), (27.0, 38.6)], label="$k_0$", lx=24.3, ly=40.3)
    orth_arrow([(12.2, 33.8), (12.2, 29.6)])
    orth_arrow([(12.2, 15.4), (12.2, 19.8)], ls=":", col="#64748B")
    orth_arrow([(21.6, 24.7), (27.0, 24.7)], ls="--", col="#B45309")

    orth_arrow([(37.5, 33.8), (37.5, 29.6)], label="Pool $P_t$", lx=41.5, ly=31.7)
    orth_arrow([(37.5, 15.6), (37.5, 20.0)], label="Consensus", lx=42.2, ly=17.8, col="#B45309", ls="--")

    # Stage II -> Stage III connectors in the clean corridor x=49.5..51.7
    orth_arrow([(48.0, 24.8), (50.6, 24.8), (50.6, 38.7), (53.4, 38.7)], label="$A_0$", lx=50.6, ly=31.7)
    orth_arrow([(48.0, 37.0), (49.7, 37.0), (49.7, 26.2), (53.4, 26.2)], ls=":", col="#475569")

    # Stage III vertical flow
    orth_arrow([(68.9, 34.0), (68.9, 30.4)], label="Claims $C$", lx=74.3, ly=32.2)
    orth_arrow([(68.9, 21.0), (68.9, 17.8)], label="$p_{\\mathrm{ent}},\\,p_{\\mathrm{con}}$", lx=74.8, ly=19.4)

    # Stage III -> Stage IV in clean corridor x=86.2..88.2
    orth_arrow([(84.4, 12.5), (87.2, 12.5), (87.2, 38.6), (89.9, 38.6)], label="$\\mathrm{eff}(c)$", lx=87.2, ly=26.2, col="#047857")

    # Stage IV internal gates
    orth_arrow([(101.5, 33.8), (101.5, 30.2)], label="$S_t$", lx=103.6, ly=32.0, col="#047857")
    orth_arrow([(95.3, 20.6), (95.3, 16.2)], label="Accept", lx=92.5, ly=18.5, col="#15803D")
    orth_arrow([(107.6, 20.6), (107.6, 16.2)], label="Abstain", lx=110.5, ly=18.5, col="#B91C1C")

    # Outer Bottom Channel (Conditional SC) — completely clear below all swimlanes (y=2.3)
    orth_arrow([(89.9, 23.0), (85.6, 23.0), (85.6, 2.3), (37.5, 2.3), (37.5, 7.2)],
               label="Conditional Self-Consistency Branch (only if Support $> 0$ & $0.35 \\leq \\mathrm{eff}(A) \\leq 0.80$)",
               lx=62.5, ly=2.3, col="#B45309", ls="--")

    # Outer Top Channel (Adaptive Hop t+1) — completely clear above all swimlanes (y=52.0)
    orth_arrow([(101.5, 43.4), (101.5, 51.8), (37.5, 51.8), (37.5, 43.4)],
               label="Adaptive Hop $t+1$: Target $c^* = \\arg\\min\\,\\mathrm{eff}(c)$ via EIG / Fallback Probe (No Mandatory Hop or SC)",
               lx=69.5, ly=51.8, col="#B45309")

    plt.tight_layout(pad=0.25)
    out = FIG_DIR / "fig_springer_arch_v2.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def make_dag_v2():
    """Fig. 2: Clean non-overlapping worked trace on HotpotQA BGE ID 5a83172455429954d2e2ec14."""
    fig, ax = plt.subplots(figsize=(11.4, 4.4))
    ax.set_xlim(0, 114)
    ax.set_ylim(0, 44)
    ax.axis("off")

    # Title Banner
    banner = patches.FancyBboxPatch(
        (2.0, 36.2), 110.0, 6.2, boxstyle="round,pad=0.25,rounding_size=0.8",
        facecolor="#EFF6FF", edgecolor="#1D4ED8", linewidth=1.1, zorder=1
    )
    ax.add_patch(banner)
    ax.text(57.0, 40.3,
            "Verified Frozen Execution Trace (HotpotQA BGE ID: 5a83172455429954d2e2ec14)",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color="#0F172A")
    ax.text(57.0, 37.8,
            "Gold Answer: \"Sæward\"   |   Adaptive Hops: 1   |   NLI Pairs: 10   |   Decision: Answered (EM = 1.0)   |   Final eff(c2) = 0.7937",
            ha="center", va="center", fontsize=7.8, color="#334155")

    def box(x, y, w, h, title, body, fc, ec, lw=1.2):
        sh = patches.FancyBboxPatch((x + 0.3, y - 0.3), w, h, boxstyle="round,pad=0.2,rounding_size=0.6",
                                    fc="#CBD5E1", ec="none", alpha=0.38, zorder=1)
        ax.add_patch(sh)
        r = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.6",
                                   fc=fc, ec=ec, lw=lw, zorder=2)
        ax.add_patch(r)
        ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center", fontsize=7.7, fontweight="bold", color="#0F172A", zorder=3)
        ax.text(x + w / 2, y + h * 0.31, body, ha="center", va="center", fontsize=7.1, color="#334155", zorder=3, linespacing=1.24)

    # Column Headers
    for cx, lbl in [(19.5, "Retrieved Passage Windows"), (62.5, "Epistemic Claim Graph Nodes"), (100.5, "Weakest-Link Gate")]:
        ax.text(cx, 33.8, lbl, ha="center", va="center", fontsize=8.0, fontweight="bold", color="#475569")

    # Left Evidence Cards (x=2.5..36.5)
    box(2.5, 23.0, 34.0, 8.6, "Evidence E1 (Sexred#a809489bb489)",
        "\"Sexred, or Sexræd (d. 626?), was a\nking of the East-Saxons.\"  [Hop 0 Pool]", "#ECFDF5", "#047857")
    box(2.5, 12.6, 34.0, 8.6, "Evidence E2 (Sæward of Essex#1f66...)",
        "Bridge document fetched at Adaptive Hop 1\nidentifying co-monarch \"Sæward\".", "#ECFDF5", "#047857")
    box(2.5, 2.2, 34.0, 8.6, "Joint Cross-Passage Context (joint_c2)",
        "Concatenated cross-document premise\n(\"Sexred\" + \"Sæward of Essex\", <= 512 tok).", "#EFF6FF", "#1D4ED8")

    # Middle Claim Cards (x=47.5..78.0)
    box(47.5, 23.0, 30.5, 8.6, "Claim c0 [Atomic Prerequisite]",
        "\"Sexred was a king of the East-Saxons.\"\nc0=0.50 | logit=+1.796 | eff=0.858 [SUP]", "#F8FAFC", "#1D4ED8")
    box(47.5, 12.6, 30.5, 8.6, "Claim c1 [Bridge Prerequisite]",
        "\"Sæward was the brother of Sexred.\"\nc0=0.50 | logit=+1.788 | eff=0.857 [SUP]", "#F8FAFC", "#1D4ED8")
    box(47.5, 2.2, 30.5, 8.6, "Claim c2 [Final Answer Claim]",
        "\"Sæward was brother of a king of East-Saxons.\"\nc0=0.50 | logit=+1.347 | eff=0.794 [SUP]", "#FEF3C7", "#B45309")

    # Horizontal NLI Arrows + White Pill Labels clearly positioned ABOVE shaft
    for y_mid, pill_txt, ecol in [
        (27.3, "SUPPORTS  w = 0.998", "#047857"),
        (16.9, "SUPPORTS  w = 0.994", "#047857"),
        (6.5,  "JOINT SUP w = 0.749", "#1D4ED8"),
    ]:
        ax.annotate("", xy=(47.3, y_mid), xytext=(36.7, y_mid),
                    arrowprops=dict(arrowstyle="-|>", color=ecol, lw=1.4, mutation_scale=11), zorder=4)
        ax.text(42.0, y_mid + 2.0, pill_txt, ha="center", va="center", fontsize=6.6, fontweight="bold",
                color=ecol, bbox=dict(boxstyle="round,pad=0.16", fc="#FFFFFF", ec=ecol, lw=0.45), zorder=5)

    # Dependency Edges cleanly routed on right of Claim column (x=78..86) with horizontal pills!
    # c2 -> c1
    ax.annotate("", xy=(78.2, 16.9), xytext=(78.2, 8.0),
                arrowprops=dict(arrowstyle="-|>", color="#B45309", lw=1.25, ls="--",
                                connectionstyle="arc3,rad=0.45", mutation_scale=10), zorder=4)
    # c2 -> c0
    ax.annotate("", xy=(78.2, 27.3), xytext=(78.2, 5.2),
                arrowprops=dict(arrowstyle="-|>", color="#B45309", lw=1.25, ls="--",
                                connectionstyle="arc3,rad=0.55", mutation_scale=10), zorder=4)
    ax.text(85.2, 19.6, "DEPENDS_ON\nParents(c2)={c0,c1}", ha="center", va="center", fontsize=6.3,
            fontweight="bold", color="#B45309",
            bbox=dict(boxstyle="round,pad=0.18", fc="#FFFBEB", ec="#B45309", lw=0.5), zorder=5)

    # Right Decision Gate Box (x=92.2..112.6)
    gate = patches.FancyBboxPatch(
        (92.2, 4.2), 20.4, 25.0, boxstyle="round,pad=0.25,rounding_size=0.8",
        facecolor="#ECFDF5", edgecolor="#065F46", linewidth=1.35, zorder=2
    )
    ax.add_patch(gate)
    ax.text(102.4, 26.2, "Weakest-Link &\nDecision Gate", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="#065F46", zorder=3)
    ax.plot([94.0, 110.8], [23.3, 23.3], color="#A7F3D0", lw=1.0, zorder=3)
    ax.text(102.4, 19.5, "min parent eff:\nmin(0.858, 0.857) = 0.857", ha="center", va="center",
            fontsize=7.2, color="#1E293B", zorder=3)
    ax.text(102.4, 14.0, "Final answer conf:\neff($c_2$) = min(0.794, 0.857)\n= 0.7937 $\\geq$ 0.40", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color="#0F172A", zorder=3)
    commit = patches.FancyBboxPatch(
        (94.0, 5.8), 16.8, 4.4, boxstyle="round,pad=0.15,rounding_size=0.5",
        facecolor="#DCFCE7", edgecolor="#15803D", linewidth=1.1, zorder=3
    )
    ax.add_patch(commit)
    ax.text(102.4, 8.0, "No Contradiction Veto\nCOMMIT: \"Sæward\"", ha="center", va="center",
            fontsize=7.5, fontweight="bold", color="#15803D", zorder=4)

    # Arrow from c2 to Decision Gate bottom left
    ax.annotate("", xy=(92.0, 8.0), xytext=(78.2, 4.5),
                arrowprops=dict(arrowstyle="-|>", color="#0F172A", lw=1.4,
                                connectionstyle="arc3,rad=0.15", mutation_scale=11), zorder=4)

    plt.tight_layout(pad=0.25)
    out = FIG_DIR / "fig_springer_dag_v2.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def compute_live_mcnemar_and_summaries():
    summaries, recs = {}, {}
    for ds in ["hotpotqa", "2wikimultihopqa", "musique"]:
        for ret in ["bm25", "minilm", "bge"]:
            for sys_name in ["ircot_controlled", "erag_adaptive"]:
                cdir = EXP_DIR / ds / "test" / sys_name / ret
                with open(cdir / "metrics_summary.json", "r", encoding="utf-8") as f:
                    summaries[(ds, ret, sys_name)] = json.load(f)
                with open(cdir / "predictions.jsonl", "r", encoding="utf-8") as f:
                    recs[(ds, ret, sys_name)] = [json.loads(l) for l in f if l.strip()]

    pvals = {}
    for ds in ["hotpotqa", "2wikimultihopqa", "musique"]:
        for ret in ["bm25", "minilm", "bge"]:
            er = {r["question_id"]: r["em"] for r in recs[(ds, ret, "erag_adaptive")]}
            ir = {r["question_id"]: r["em"] for r in recs[(ds, ret, "ircot_controlled")]}
            qids = sorted(set(er) & set(ir))
            b = sum(1 for q in qids if er[q] == 1 and ir[q] == 0)
            c = sum(1 for q in qids if er[q] == 0 and ir[q] == 1)
            nd = b + c
            if nd == 0:
                pv = 1.0
            elif nd < 25:
                pv = float(stats.binomtest(b, nd, 0.5).pvalue)
            else:
                pv = float(stats.chi2.sf(((abs(b - c) - 1.0) ** 2) / nd, df=1))
            pvals[(ds, ret)] = pv
    return summaries, recs, pvals


def make_results_v2(data, pvals):
    """Fig. 3: Publication bar charts with live McNemar significance stars (* p<0.05, ** p<0.01) & All-Gold diamonds."""
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.55))
    labels = ["HP\nBM25+", "HP\nMini", "HP\nBGE", "2W\nBM25+", "2W\nMini", "2W\nBGE", "MQ\nBM25+", "MQ\nMini", "MQ\nBGE"]
    keys = [
        ("hotpotqa", "bm25"), ("hotpotqa", "minilm"), ("hotpotqa", "bge"),
        ("2wikimultihopqa", "bm25"), ("2wikimultihopqa", "minilm"), ("2wikimultihopqa", "bge"),
        ("musique", "bm25"), ("musique", "minilm"), ("musique", "bge"),
    ]
    x = np.arange(len(keys))
    w = 0.36

    # (a) Exact Match + significance stars
    ax = axes[0]
    ir_em = [data[(d, r, "ircot_controlled")]["exact_match"] for d, r in keys]
    er_em = [data[(d, r, "erag_adaptive")]["exact_match"] for d, r in keys]
    ax.bar(x - w / 2, ir_em, w, label="IRCoT-Controlled", color="#93C5FD", edgecolor="#1E40AF", lw=0.6)
    b2 = ax.bar(x + w / 2, er_em, w, label="E-RAG Adaptive", color="#1E3A8A", edgecolor="#0F172A", lw=0.6)
    for idx, (rect, k) in enumerate(zip(b2, keys)):
        pv = pvals[k]
        star = "**" if pv < 0.01 else ("*" if pv < 0.05 else "")
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.01,
                f"{rect.get_height():.2f}{star}", ha="center", va="bottom",
                fontsize=6.2, fontweight="bold", color="#0F172A")
    ax.set_title("(a) Exact Match Accuracy (* p<0.05, ** p<0.01)", fontweight="bold", pad=6)
    ax.set_ylabel("Normalized Exact Match")
    ax.set_ylim(0.0, 0.64)

    # (b) Evidence Recall + All-Gold Overlay Diamonds
    ax = axes[1]
    ir_ev = [data[(d, r, "ircot_controlled")]["evidence_recall"] for d, r in keys]
    er_ev = [data[(d, r, "erag_adaptive")]["evidence_recall"] for d, r in keys]
    ir_ag = [data[(d, r, "ircot_controlled")]["all_gold_recall"] for d, r in keys]
    er_ag = [data[(d, r, "erag_adaptive")]["all_gold_recall"] for d, r in keys]
    ax.bar(x - w / 2, ir_ev, w, label="IRCoT EvRec", color="#93C5FD", edgecolor="#1E40AF", lw=0.6)
    b2 = ax.bar(x + w / 2, er_ev, w, label="E-RAG EvRec", color="#0F766E", edgecolor="#064E3B", lw=0.6)
    ax.scatter(x - w / 2, ir_ag, marker="v", s=20, color="#DC2626", zorder=4, label="IRCoT AllGold")
    ax.scatter(x + w / 2, er_ag, marker="D", s=20, color="#F59E0B", edgecolor="#78350F", lw=0.5, zorder=5, label="E-RAG AllGold")
    for rect in b2:
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.012,
                f"{rect.get_height():.2f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#064E3B")
    ax.set_title("(b) Evidence Recall & Complete All-Gold", fontweight="bold", pad=6)
    ax.set_ylabel("Score (Higher Better)")
    ax.set_ylim(0.05, 1.09)

    # (c) Calibration ECE (Lower Better)
    ax = axes[2]
    ir_ece = [data[(d, r, "ircot_controlled")]["ece_10bin"] for d, r in keys]
    er_ece = [data[(d, r, "erag_adaptive")]["ece_10bin"] for d, r in keys]
    ax.bar(x - w / 2, ir_ece, w, label="IRCoT-Controlled", color="#FCA5A5", edgecolor="#991B1B", lw=0.6)
    b2 = ax.bar(x + w / 2, er_ece, w, label="E-RAG Adaptive", color="#1E3A8A", edgecolor="#0F172A", lw=0.6)
    for rect in b2:
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.008,
                f"{rect.get_height():.2f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#0F172A", rotation=90)
    ax.set_title("(c) 10-Bin ECE (Lower Better; -38% to -55%)", fontweight="bold", pad=6)
    ax.set_ylabel("Expected Calibration Error")
    ax.set_ylim(0.0, 0.45)

    for idx_a, ax in enumerate(axes):
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=6.6)
        ax.grid(axis="y", ls="--", alpha=0.35)
        ax.axvline(2.5, color="#CBD5E1", ls=":", lw=1.0)
        ax.axvline(5.5, color="#CBD5E1", ls=":", lw=1.0)
        if idx_a == 1:
            ax.legend(loc="lower left", fontsize=6.0, ncol=2, frameon=True, framealpha=0.92)
        else:
            ax.legend(loc="upper right", fontsize=6.5, frameon=True, framealpha=0.92)

    plt.tight_layout(w_pad=1.3)
    out = FIG_DIR / "fig_springer_results_v2.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def make_pareto_reliability_v2(data, recs):
    """Fig. 4: 2x2 Springer panel: (a) Selective EM, (b) Full Pareto incl. Static $1.008 Prototype, (c) Hops, (d) Calibration."""
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 6.8))

    # (a) Selective EM vs Coverage
    ax = axes[0, 0]
    cov_levels = np.linspace(0.20, 1.00, 17)
    for ds, ds_lbl, col_er, col_ir in [
        ("hotpotqa", "HotpotQA BGE", "#1E3A8A", "#93C5FD"),
        ("musique", "MuSiQue BGE", "#0F766E", "#6EE7B7"),
    ]:
        er_recs = recs[(ds, "bge", "erag_adaptive")]
        ir_recs = recs[(ds, "bge", "ircot_controlled")]
        er_sorted = sorted(er_recs, key=lambda r: r.get("raw_epistemic_confidence", r.get("confidence_for_calibration", 0.0)), reverse=True)
        ir_sorted = sorted(ir_recs, key=lambda r: r.get("confidence_for_calibration", 0.0), reverse=True)
        er_ems = [np.mean([x["em"] for x in er_sorted[:max(1, int(round(c * len(er_sorted))))]]) for c in cov_levels]
        ir_ems = [np.mean([x["em"] for x in ir_sorted[:max(1, int(round(c * len(ir_sorted))))]]) for c in cov_levels]
        ax.plot(cov_levels * 100, er_ems, "-o", ms=3.0, lw=1.6, color=col_er, label=f"E-RAG ({ds_lbl})")
        ax.plot(cov_levels * 100, ir_ems, "--s", ms=2.6, lw=1.3, color=col_ir, label=f"IRCoT ({ds_lbl})")
    ax.set_title("(a) Selective Risk-Coverage Curve (BGE)", fontweight="bold", pad=6)
    ax.set_xlabel("Answer Coverage (%)")
    ax.set_ylabel("Selective Exact Match")
    ax.set_ylim(0.22, 0.68)
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=7.0, frameon=True)

    # (b) Complete Cost vs EM Pareto Frontier (including static prototype $1.008 -> Adaptive $0.486!)
    ax = axes[0, 1]
    ds_markers = {"hotpotqa": "o", "2wikimultihopqa": "^", "musique": "D"}
    ds_names = {"hotpotqa": "HotpotQA", "2wikimultihopqa": "2WikiQA", "musique": "MuSiQue"}
    for ds in ["hotpotqa", "2wikimultihopqa", "musique"]:
        for i, ret in enumerate(["bm25", "minilm", "bge"]):
            m_ir = data[(ds, ret, "ircot_controlled")]
            m_er = data[(ds, ret, "erag_adaptive")]
            ax.scatter(m_ir["cost_per_1k_usd"], m_ir["exact_match"], marker=ds_markers[ds], s=36,
                       color="#93C5FD", edgecolor="#1E40AF", zorder=3, label=f"IRCoT {ds_names[ds]}" if i == 0 else None)
            ax.scatter(m_er["cost_per_1k_usd"], m_er["exact_match"], marker=ds_markers[ds], s=48,
                       color="#1E3A8A", edgecolor="#0F172A", zorder=4, label=f"E-RAG {ds_names[ds]}" if i == 0 else None)
            ax.plot([m_ir["cost_per_1k_usd"], m_er["cost_per_1k_usd"]], [m_ir["exact_match"], m_er["exact_match"]],
                    color="#CBD5E1", lw=0.9, zorder=1)
    # Add real historical baselines from cost_effectiveness_matrix_test400.csv (HotpotQA BGE Test-400)
    with open(COST_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["system"] == "E-RAG-Reference":
                rx, ry = float(row["cost_per_1k_usd"]), float(row["em"])
                ax.scatter(rx, ry, marker="*", s=110, color="#DC2626", edgecolor="#7F1D1D", zorder=5, label="Static E-RAG-Ref ($1.01)")
                # Highlight -51.8% savings arrow to Phase 9 E-RAG Adaptive HotpotQA BGE
                px, py = data[("hotpotqa", "bge", "erag_adaptive")]["cost_per_1k_usd"], data[("hotpotqa", "bge", "erag_adaptive")]["exact_match"]
                ax.annotate("-51.8% cost\n+6.0 EM", xy=(px + 0.015, py - 0.005), xytext=(rx - 0.16, ry + 0.045),
                            arrowprops=dict(arrowstyle="-|>", color="#DC2626", ls="--", lw=1.1),
                            fontsize=6.6, fontweight="bold", color="#991B1B", ha="center")
    ax.set_title("(b) Cost ($/1k) vs. Exact Match Pareto Transition", fontweight="bold", pad=6)
    ax.set_xlabel("API Cost per 1,000 Queries (USD)")
    ax.set_ylabel("Exact Match")
    ax.set_xlim(0.22, 1.08)
    ax.set_ylim(0.15, 0.60)
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=6.1, ncol=2, frameon=True, framealpha=0.94)

    # (c) Dynamic Hop Allocation
    ax = axes[1, 0]
    ds_list = ["hotpotqa", "2wikimultihopqa", "musique"]
    ds_lbls = ["HotpotQA (BGE)", "2WikiQA (BGE)", "MuSiQue (BGE)"]
    hop_buckets = {0: [], 1: [], 2: [], "3+": []}
    for ds in ds_list:
        rr = recs[(ds, "bge", "erag_adaptive")]
        n = len(rr)
        hop_buckets[0].append(sum(1 for r in rr if r.get("total_hops", 0) == 0) / n * 100)
        hop_buckets[1].append(sum(1 for r in rr if r.get("total_hops", 0) == 1) / n * 100)
        hop_buckets[2].append(sum(1 for r in rr if r.get("total_hops", 0) == 2) / n * 100)
        hop_buckets["3+"].append(sum(1 for r in rr if r.get("total_hops", 0) >= 3) / n * 100)
    x_pos = np.arange(3)
    bottom = np.zeros(3)
    for (hk, vals), col, lb in zip(hop_buckets.items(), ["#047857", "#34D399", "#1E3A8A", "#D97706"], ["Hop 0 (Fast Exit)", "Hop 1", "Hop 2", "Hop 3-4"]):
        va = np.array(vals)
        ax.bar(x_pos, va, bottom=bottom, width=0.50, color=col, edgecolor="white", lw=0.7, label=lb)
        for xi, v, b in zip(x_pos, va, bottom):
            if v >= 7.5:
                ax.text(xi, b + v / 2, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=7.2, fontweight="bold")
        bottom += va
    ax.set_title("(c) Query-Conditioned Adaptive Hop Allocation", fontweight="bold", pad=6)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(ds_lbls)
    ax.set_ylabel("Share of Queries (%)")
    ax.set_ylim(0, 125)
    ax.legend(loc="upper center", ncol=2, fontsize=6.6, frameon=True)

    # (d) Pooled 10-bin Calibration Reliability (HotpotQA & MuSiQue N=1,200 each)
    ax = axes[1, 1]
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, label="Perfect Calibration")
    for ds, dlbl, col_er, col_ir in [
        ("hotpotqa", "HotpotQA", "#1E3A8A", "#EF4444"),
        ("musique", "MuSiQue", "#0F766E", "#F97316"),
    ]:
        all_er = [r for ret in ["bm25", "minilm", "bge"] for r in recs[(ds, ret, "erag_adaptive")]]
        all_ir = [r for ret in ["bm25", "minilm", "bge"] for r in recs[(ds, ret, "ircot_controlled")]]
        bins = np.linspace(0.0, 1.0, 11)
        for arr, lbl, col, ls, mk in [(all_er, f"E-RAG {dlbl}", col_er, "-", "o"), (all_ir, f"IRCoT {dlbl}", col_ir, ":", "s")]:
            bx, by = [], []
            for bi in range(10):
                lo, hi = bins[bi], bins[bi + 1]
                sub = [x for x in arr if (lo <= x["confidence_for_calibration"] <= hi if bi == 9 else lo <= x["confidence_for_calibration"] < hi)]
                if len(sub) >= 10:
                    bx.append(np.mean([x["confidence_for_calibration"] for x in sub]))
                    by.append(np.mean([x["em"] for x in sub]))
            ax.plot(bx, by, ls=ls, marker=mk, ms=3.5, lw=1.5, color=col, label=lbl)
    ax.set_title("(d) 10-Bin Reliability Diagram (Pooled N=1,200/DS)", fontweight="bold", pad=6)
    ax.set_xlabel("Reported Confidence")
    ax.set_ylabel("Empirical Exact Match")
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 0.72)
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=6.4, ncol=2, frameon=True)

    plt.tight_layout(h_pad=1.6, w_pad=1.4)
    out = FIG_DIR / "fig_springer_pareto_reliability_v2.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    make_arch_v2()
    make_dag_v2()
    data, recs, pvals = compute_live_mcnemar_and_summaries()
    make_results_v2(data, pvals)
    make_pareto_reliability_v2(data, recs)
