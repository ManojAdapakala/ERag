import json
import os
import csv
import collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

OUT_DIR = r"d:\erag\research\paper\figures"
PHASE9_DIR = r"d:\erag\research\experiments\erag_adaptive\phase9_test_frozen"
LATENCY_CSV = r"d:\erag\research\cost\latency_breakdown.csv"

os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def make_fig_dag_worked_example():
    """Figure 3.2: Worked Epistemic DAG trace from HotpotQA BGE Test-400 (ID 5a83172455429954d2e2ec14)."""
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    # Header banner
    ax.add_patch(FancyBboxPatch((0.2, 4.42), 10.1, 0.62, boxstyle="round,pad=0.06,rounding_size=0.08",
                                facecolor="#EEF4FF", edgecolor="#1E40AF", linewidth=1.4))
    ax.text(5.25, 4.82,
            "Worked Trace (HotpotQA BGE Test-400, ID: 5a83172455429954d2e2ec14):  \"Whose brother was a king of the East-Saxons?\"",
            ha="center", va="center", fontsize=10, fontweight="bold", color="#0F172A")
    ax.text(5.25, 4.56,
            "Gold Answer: \"S\u00e6ward\"  |  Total Hops: 1  |  NLI Pairs: 10  |  Output Reason: answered (EM = 1.0)  |  Final Conf: 0.7937",
            ha="center", va="center", fontsize=8.8, color="#334155")

    # Evidence boxes (Left column)
    evs = [
        (0.3, 3.10, 3.35, 0.95, "#ECFDF5", "#047857",
         "Evidence E1 (Sexred#a809489bb489)\n\"Sexred, or Sexr\u00e6d, (d. 626?), was a\nking of the East-Saxons.\""),
        (0.3, 1.78, 3.35, 0.95, "#ECFDF5", "#047857",
         "Evidence E2 (S\u00e6ward of Essex#1f66...)\nRetrieving missing bridge entity\n\"Sexred\" at Adaptive Hop 1."),
        (0.3, 0.42, 3.35, 0.95, "#F0F9FF", "#0369A1",
         "Joint Synthesis Passage (joint_c2)\n\"Sexred + S\u00e6ward of Essex\"\nComposed cross-paragraph context."),
    ]
    for x, y, w, h, fc, ec, txt in evs:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.08",
                                    facecolor=fc, edgecolor=ec, linewidth=1.3))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.3, color="#0F172A")

    # Atomic & Answer Claims (Middle-Right)
    claims = [
        (4.45, 3.10, 3.65, 0.95, "#EFF6FF", "#1D4ED8",
         "Claim c0 [atomic]\n\"Sexred was a king of the East-Saxons.\"\nc0=0.50 | logit=+1.796 | eff=0.858 [SUP]"),
        (4.45, 1.78, 3.65, 0.95, "#EFF6FF", "#1D4ED8",
         "Claim c1 [atomic]\n\"S\u00e6ward was the brother of Sexred.\"\nc0=0.50 | logit=+1.788 | eff=0.857 [SUP]"),
        (4.45, 0.42, 3.65, 0.95, "#FEF3C7", "#B45309",
         "Claim c2 [final_answer]\n\"S\u00e6ward was the brother of a king...\"\nc0=0.50 | logit=+1.347 | eff=0.794 [SUP]"),
    ]
    for x, y, w, h, fc, ec, txt in claims:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.08",
                                    facecolor=fc, edgecolor=ec, linewidth=1.5))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.0, color="#0F172A")

    # Support arrows (Evidence -> Claims)
    arrow_kw = dict(arrowstyle="-|>", lw=1.6, color="#047857")
    ax.annotate("", xy=(4.42, 3.58), xytext=(3.68, 3.58), arrowprops=arrow_kw)
    ax.text(4.05, 3.74, "SUPPORTS\nw=0.998", ha="center", va="bottom", fontsize=7.4, color="#065F46", fontweight="bold")

    ax.annotate("", xy=(4.42, 2.26), xytext=(3.68, 2.26), arrowprops=arrow_kw)
    ax.text(4.05, 2.42, "SUPPORTS\nw=0.994", ha="center", va="bottom", fontsize=7.4, color="#065F46", fontweight="bold")

    ax.annotate("", xy=(4.42, 0.90), xytext=(3.68, 0.90),
                arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#0369A1"))
    ax.text(4.05, 1.06, "JOINT\nw=0.749", ha="center", va="bottom", fontsize=7.4, color="#0369A1", fontweight="bold")

    # Dependency edges & Decision panel (Far Right)
    ax.add_patch(FancyBboxPatch((8.65, 0.85), 1.68, 3.15, boxstyle="round,pad=0.05,rounding_size=0.08",
                                facecolor="#F8FAFC", edgecolor="#475569", linewidth=1.3))
    ax.text(9.49, 3.84, "Weakest-Link\n& Decision Gate", ha="center", va="top", fontsize=9.0, fontweight="bold", color="#0F172A")
    ax.plot([8.78, 10.20], [3.32, 3.32], color="#CBD5E1", lw=1.0)
    ax.text(9.49, 2.12,
            "Parent Min Eff:\nmin(c0, c1) = 0.857\n\nFinal Answer Conf:\neff(c2) = 0.794\n\nContradiction: None\n-> COMMIT:\n\"S\u00e6ward\"",
            ha="center", va="center", fontsize=8.0, color="#1E293B", linespacing=1.32)

    # Dependency arrows
    dep_kw = dict(arrowstyle="-|>", lw=1.3, color="#B45309", linestyle="--", connectionstyle="arc3,rad=0.22")
    ax.annotate("", xy=(8.14, 3.55), xytext=(8.14, 1.15), arrowprops=dep_kw)
    ax.annotate("", xy=(8.14, 2.25), xytext=(8.14, 0.95),
                arrowprops=dict(arrowstyle="-|>", lw=1.3, color="#B45309", linestyle="--", connectionstyle="arc3,rad=-0.22"))
    ax.text(8.42, 2.75, "DEPENDS_ON", rotation=90, va="center", ha="center", fontsize=7.6, color="#B45309", fontweight="bold")
    ax.annotate("", xy=(8.62, 1.85), xytext=(8.14, 0.85),
                arrowprops=dict(arrowstyle="-|>", lw=1.5, color="#1E293B"))

    fig.savefig(os.path.join(OUT_DIR, "fig_dag_worked_example.png"))
    plt.close(fig)


def make_fig_subtype_breakdown():
    """Figure 4.2: Multi-Hop Question Subtype EM and Evidence Recall under BGE across all 3 datasets."""
    datasets = [("hotpotqa", "HotpotQA (BGE, N=400)"),
                ("2wikimultihopqa", "2WikiMultiHopQA (BGE, N=400)"),
                ("musique", "MuSiQue (BGE, N=400)")]
    subtypes = ["bridge", "comparison", "compositional", "direct"]
    labels = ["Bridge", "Comparison", "Compositional", "Direct"]

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.0), sharey=True)
    x = np.arange(len(subtypes))
    w = 0.27

    for ax, (ds, title) in zip(axes, datasets):
        rows = [json.loads(l) for l in open(os.path.join(PHASE9_DIR, ds, "test", "erag_adaptive", "bge", "predictions.jsonl"), encoding="utf-8")]
        irc_rows = [json.loads(l) for l in open(os.path.join(PHASE9_DIR, ds, "test", "ircot_controlled", "bge", "predictions.jsonl"), encoding="utf-8")]

        erag_em, irc_em, erag_evr, counts = [], [], [], []
        for st in subtypes:
            idx = [i for i, r in enumerate(rows) if r.get("query_profile", {}).get("reasoning_type") == st]
            counts.append(len(idx))
            erag_em.append(np.mean([rows[i]["em"] for i in idx]))
            irc_em.append(np.mean([irc_rows[i]["em"] for i in idx]))
            erag_evr.append(np.mean([rows[i]["evidence_recall"] for i in idx]))

        b1 = ax.bar(x - w, irc_em, w, label="IRCoT-Ctrl EM", color="#94A3B8", edgecolor="#334155", linewidth=0.6)
        b2 = ax.bar(x, erag_em, w, label="E-RAG Adapt EM", color="#1D4ED8", edgecolor="#1E3A8A", linewidth=0.6)
        b3 = ax.bar(x + w, erag_evr, w, label="E-RAG EvRecall", color="#059669", edgecolor="#065F46", linewidth=0.6)

        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}",
                        ha="center", va="bottom", fontsize=6.8, rotation=90)

        ax.set_xticks(x)
        ax.set_xticklabels([f"{lbl}\n(n={c})" for lbl, c in zip(labels, counts)], fontsize=8.2)
        ax.set_title(title, fontsize=10.5)
        ax.set_ylim(0, 1.15)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Score (0.0 - 1.0)")
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(OUT_DIR, "fig_subtype_breakdown.png"))
    plt.close(fig)


def make_fig_calibration_reliability():
    """Figure 4.4: 10-bin reliability diagrams comparing IRCoT vs E-RAG Adaptive across pooled Test-400 (BGE & All Retrievers)."""
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), sharey=True)
    datasets = [("hotpotqa", "HotpotQA (Pooled N=1,200)"),
                ("2wikimultihopqa", "2WikiMultiHopQA (Pooled N=1,200)"),
                ("musique", "MuSiQue (Pooled N=1,200)")]
    bins = np.linspace(0.0, 1.0, 11)

    for ax, (ds, title) in zip(axes, datasets):
        ax.plot([0, 1], [0, 1], "k--", lw=1.1, label="Perfect Calibration")
        for sys_name, label, col, marker in [
            ("ircot_controlled", "IRCoT-Ctrl", "#DC2626", "s"),
            ("erag_adaptive", "E-RAG Adaptive", "#1D4ED8", "o"),
        ]:
            confs, ems = [], []
            for ret in ("bm25", "minilm", "bge"):
                path = os.path.join(PHASE9_DIR, ds, "test", sys_name, ret, "predictions.jsonl")
                for line in open(path, encoding="utf-8"):
                    r = json.loads(line)
                    confs.append(float(r.get("confidence_for_calibration", 0.0)))
                    ems.append(float(r.get("em", 0.0)))
            confs = np.array(confs)
            ems = np.array(ems)
            bx, by, bsz = [], [], []
            ece = 0.0
            for lo, hi in zip(bins[:-1], bins[1:]):
                if hi == 1.0:
                    m = (confs >= lo) & (confs <= hi)
                else:
                    m = (confs >= lo) & (confs < hi)
                if np.any(m):
                    mc = float(np.mean(confs[m]))
                    ma = float(np.mean(ems[m]))
                    bx.append(mc)
                    by.append(ma)
                    bsz.append(int(np.sum(m)))
                    ece += (np.sum(m) / len(confs)) * abs(ma - mc)
            ax.plot(bx, by, marker=marker, lw=1.9, markersize=5.5, color=col, label=f"{label} (ECE={ece:.3f})")

        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Reported Confidence")
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper left", fontsize=8.0, frameon=True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Empirical Exact Match")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_calibration_reliability.png"))
    plt.close(fig)


def make_fig_latency_and_outcomes():
    """Figure 4.5: Dual-panel (A) Component Latency Breakdown & (B) Phase 9 Output/Stopping Reasons across BGE."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.1, 1.0]})

    # Panel A: Component Latency Breakdown from latency_breakdown.csv (exclude Total summary row)
    comps, pcts, means = [], [], []
    with open(LATENCY_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cname = row["Component"].strip()
            if "total" in cname.lower():
                continue
            comps.append(cname.replace("Verification", "Verif.").replace("Consensus Sampling", "Consensus"))
            pcts.append(float(row["Percent of Total Runtime"]))
            means.append(float(row["Mean Latency (ms)"]))
    order = np.argsort(pcts)
    comps = [comps[i] for i in order]
    pcts = [pcts[i] for i in order]
    means = [means[i] for i in order]
    colors = ["#DC2626" if p > 40 else "#0284C7" if p > 10 else "#64748B" for p in pcts]

    y = np.arange(len(comps))
    bars = ax1.barh(y, pcts, color=colors, edgecolor="#1E293B", linewidth=0.6)
    ax1.set_yticks(y)
    ax1.set_yticklabels(comps, fontsize=8.5)
    ax1.set_xlabel("Share of Mean End-to-End Runtime (%)")
    ax1.set_title("(a) Runtime Bottleneck Profile (Mean = 2,691 ms)", fontsize=10.5)
    ax1.set_xlim(0, 78)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for bar, p, ms in zip(bars, pcts, means):
        ax1.text(p + 1.0, bar.get_y() + bar.get_height() / 2, f"{p:.1f}% ({ms:.0f} ms)",
                 va="center", fontsize=8.0, color="#0F172A")

    # Panel B: Output Reasons stacked bar for BGE across HotpotQA, 2Wiki, MuSiQue (N=400 each)
    ds_list = ["hotpotqa", "2wikimultihopqa", "musique"]
    ds_lbls = ["HotpotQA", "2WikiMultiHop", "MuSiQue"]
    cats = [
        ("answered_correct", "Answered (EM=1)", "#059669"),
        ("answered_wrong", "Answered (EM=0)", "#F59E0B"),
        ("abstained_low_conf", "Abstained (Low Conf.)", "#3B82F6"),
        ("abstained_contra", "Abstained (Contradiction/Ceil)", "#DC2626"),
    ]
    counts = {k: [] for k, _, _ in cats}
    for ds in ds_list:
        rows = [json.loads(l) for l in open(os.path.join(PHASE9_DIR, ds, "test", "erag_adaptive", "bge", "predictions.jsonl"), encoding="utf-8")]
        ac = sum(1 for r in rows if not r["abstained"] and r["em"] == 1.0)
        aw = sum(1 for r in rows if not r["abstained"] and r["em"] == 0.0)
        alc = sum(1 for r in rows if r["output_reason"] == "abstained_low_confidence")
        aot = len(rows) - ac - aw - alc
        counts["answered_correct"].append(100 * ac / len(rows))
        counts["answered_wrong"].append(100 * aw / len(rows))
        counts["abstained_low_conf"].append(100 * alc / len(rows))
        counts["abstained_contra"].append(100 * aot / len(rows))

    x2 = np.arange(len(ds_list))
    bottom = np.zeros(len(ds_list))
    for k, lbl, col in cats:
        vals = np.array(counts[k])
        ax2.bar(x2, vals, 0.55, bottom=bottom, label=lbl, color=col, edgecolor="white", linewidth=0.6)
        for xi, v, b in zip(x2, vals, bottom):
            if v >= 5.0:
                ax2.text(xi, b + v / 2, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=8.2, fontweight="bold")
        bottom += vals

    ax2.set_xticks(x2)
    ax2.set_xticklabels(ds_lbls, fontsize=9)
    ax2.set_ylabel("Percentage of Queries (N=400 / dataset)")
    ax2.set_ylim(0, 106)
    ax2.set_title("(b) Final Decision & Abstention Decomposition (BGE)", fontsize=10.5)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=8.0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_latency_and_outcomes.png"))
    plt.close(fig)


def make_fig_ingestion_retrieval_pipeline():
    """Figure 3.2: Data Ingestion, Normalization, Dual-Index Vector/Sparse Storage & Context Construction."""
    fig, ax = plt.subplots(figsize=(10.5, 4.3))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.3)
    ax.axis("off")

    ax.add_patch(FancyBboxPatch((0.2, 3.65), 10.1, 0.50, boxstyle="round,pad=0.05,rounding_size=0.08",
                                facecolor="#EFF6FF", edgecolor="#1E40AF", linewidth=1.3))
    ax.text(5.25, 3.90,
            "E-RAG Ingestion, Normalization, Dual-Backbone Indexing & Context Pipeline (datasets.py & retrieval/index.py)",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0F172A")

    boxes = [
        (0.25, 2.00, 1.85, 1.35, "#ECFDF5", "#047857",
         "1. Raw JSON Splits\nHotpotQA (10 para/Q)\n2Wiki (10 para/Q)\nMuSiQue (20 para/Q)\nSeed 13 Stratified"),
        (2.35, 2.00, 2.05, 1.35, "#F0F9FF", "#0369A1",
         "2. Dataset Adapters\nStrip gold_answer &\nis_supporting flags\nNormalizedParagraph\ncorpus_sha256()"),
        (4.65, 2.00, 2.15, 1.35, "#EEF2FF", "#3730A3",
         "3. Encoding & Index\nBM25Plus (\\w+ tok)\nMiniLM (384-d L2)\nBGE (768-d L2+prefix)\nFAISS IndexFlatIP"),
        (7.05, 2.00, 3.20, 1.35, "#FEF3C7", "#B45309",
         "4. Deduplication & Context Assembly\nQueryAnalyzer k0 in {1..4}\nSHA-256 Passage Hash Dedup\nTitle-Prefixed Ranked Pool (cap<=15)\nContext Window -> openai/gpt-oss-20b"),
        (0.25, 0.30, 4.75, 1.25, "#F8FAFC", "#475569",
         "NLI Sliding-Window Chunker (src/adaptive/evidence.py)\nsplit_sentences_conservative() -> Overlapping W=2 Windows\nAtomic Pairs + Joint Cross-Passage Concatenation (joint_c*)"),
        (5.30, 0.30, 4.95, 1.25, "#F8FAFC", "#475569",
         "Persistent Caching & Determinism Layer (src/llm/client.py & nli.py)\nSQLite SHA-256 LLM Cache (11,802 entries, <0.5 ms warm hit)\nMD5 NLI Memo Store (results/nli_memo.pkl, 12,996 pairs)"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.08",
                                    facecolor=fc, edgecolor=ec, linewidth=1.3))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.0, color="#0F172A", linespacing=1.28)

    kw = dict(arrowstyle="-|>", lw=1.6, color="#1E293B")
    ax.annotate("", xy=(2.32, 2.68), xytext=(2.12, 2.68), arrowprops=kw)
    ax.annotate("", xy=(4.62, 2.68), xytext=(4.42, 2.68), arrowprops=kw)
    ax.annotate("", xy=(7.02, 2.68), xytext=(6.82, 2.68), arrowprops=kw)
    ax.annotate("", xy=(8.20, 1.60), xytext=(8.20, 1.98), arrowprops=kw)
    ax.annotate("", xy=(3.10, 1.60), xytext=(5.70, 1.98), arrowprops=kw)

    fig.savefig(os.path.join(OUT_DIR, "fig_ingestion_retrieval_pipeline.png"))
    plt.close(fig)


def make_fig_controller_workflow():
    """Figure 3.4: Adaptive Budget Manager, Marginal-Utility Stopping & Abstention Control Flow."""
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.5)
    ax.axis("off")

    nodes = [
        (0.3, 3.30, 2.2, 0.90, "#EFF6FF", "#1D4ED8",
         "Hop t State Update\nLogit L_raw & eff(v_ans)\nCheck Parents via DAG"),
        (3.1, 3.30, 2.5, 0.90, "#FEF2F2", "#B91C1C",
         "Emergency Ceilings Check\nCalls<=12, Tok<=16384,\nHops<=4, NLI<=40, t<=45s"),
        (6.3, 3.30, 3.9, 0.90, "#ECFDF5", "#047857",
         "Fast-Path Sufficient Gate\neff >= 0.80 & missing_deps == False?\n-> EXIT ('sufficient_evidence_verified')"),
        (0.3, 1.70, 3.2, 0.95, "#FEF3C7", "#B45309",
         "Marginal-Utility ROI Gate (budget.py)\nUtility = dE / Cost >= 0.15\nAND dE >= 0.03 ?"),
        (4.1, 1.70, 3.0, 0.95, "#EEF2FF", "#3730A3",
         "Hop t+1 EIG Expansion\nPlan Bridge / Comparison Query\nFetch dyn_k & Incremental NLI"),
        (7.6, 1.70, 2.6, 0.95, "#F5F3FF", "#6D28D9",
         "Conditional SC Gate\neff in [0.35, 0.80] & Safe?\nk <= 5 Samples (T=0.7)"),
        (2.0, 0.25, 6.5, 0.90, "#F8FAFC", "#0F172A",
         "AnswerAbstentionController.decide(G) (src/adaptive/answer.py)\n1. Contradiction > 0.80 -> 'unknown' (veto) | 2. missing_deps -> 'unknown'\n3. eff < 0.40 -> 'unknown' (low_conf) | 4. Else -> Commit Answer"),
    ]
    for x, y, w, h, fc, ec, txt in nodes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.08",
                                    facecolor=fc, edgecolor=ec, linewidth=1.35))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.0, color="#0F172A", linespacing=1.25)

    kw = dict(arrowstyle="-|>", lw=1.5, color="#1E293B")
    ax.annotate("", xy=(3.08, 3.75), xytext=(2.52, 3.75), arrowprops=kw)
    ax.annotate("", xy=(6.28, 3.75), xytext=(5.62, 3.75), arrowprops=kw)
    ax.annotate("", xy=(1.90, 2.68), xytext=(7.20, 3.28), arrowprops=dict(arrowstyle="-|>", lw=1.3, color="#64748B", connectionstyle="arc3,rad=0.08"))
    ax.text(4.75, 2.96, "No (eff < 0.80)", fontsize=7.6, color="#475569", fontweight="bold",
            ha="center", va="center", bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.annotate("", xy=(4.08, 2.18), xytext=(3.52, 2.18), arrowprops=kw)
    ax.text(3.80, 2.38, "Yes", fontsize=7.6, color="#047857", fontweight="bold", ha="center", va="center")
    ax.annotate("", xy=(1.40, 3.28), xytext=(5.60, 2.68), arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#3730A3", linestyle="--", connectionstyle="arc3,rad=-0.12"))
    ax.annotate("", xy=(7.58, 2.18), xytext=(7.12, 2.18), arrowprops=kw)
    ax.annotate("", xy=(5.25, 1.18), xytext=(1.90, 1.68), arrowprops=kw)
    ax.text(3.35, 1.43, "Stop (Diminishing Returns)", fontsize=7.5, color="#B45309", fontweight="bold",
            ha="center", va="center", bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.annotate("", xy=(6.50, 1.18), xytext=(8.90, 1.68), arrowprops=kw)

    fig.savefig(os.path.join(OUT_DIR, "fig_controller_workflow.png"))
    plt.close(fig)


if __name__ == "__main__":
    make_fig_dag_worked_example()
    make_fig_subtype_breakdown()
    make_fig_calibration_reliability()
    make_fig_latency_and_outcomes()
    make_fig_ingestion_retrieval_pipeline()
    make_fig_controller_workflow()
    print("Generated 6 figures in", OUT_DIR)
