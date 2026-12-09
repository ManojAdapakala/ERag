"""
Builds an exact 8-page Springer LNCS-formatted Word (.docx) and PDF research paper
("E-RAG Adaptive") featuring humanized academic prose, redesigned Springer v2
diagrams, live-verified Phase 9 statistics, historical baseline comparisons,
and complete Springer LNCS bibliography.
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import stats
import pypdf

import docx
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

BASE_DIR = Path(r"D:\erag")
EXP_DIR = BASE_DIR / "research" / "experiments" / "erag_adaptive" / "phase9_test_frozen"
COST_CSV = BASE_DIR / "research" / "cost" / "cost_effectiveness_matrix_test400.csv"
FIG_DIR = BASE_DIR / "research" / "paper" / "figures"
OUT_DOCX = BASE_DIR / "research" / "paper" / "E-RAG_Adaptive_Springer_8Page.docx"
OUT_PDF = BASE_DIR / "research" / "paper" / "E-RAG_Adaptive_Springer_8Page.pdf"


# ---------------------------------------------------------------------------
# Springer LNCS XML & Typography Helpers
# ---------------------------------------------------------------------------
def set_cell_shading(cell, fill_hex: str):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=22, bottom=22, left=34, right=34):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for m, val in [('top', top), ('bottom', bottom), ('left', left), ('right', right)]:
        node = OxmlElement(f'w:{m}')
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)


def clear_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:bottom w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:insideH w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:insideV w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)


def set_row_border(row, top_sz=None, bottom_sz=None, color="111111"):
    for cell in row.cells:
        tcPr = cell._tc.get_or_add_tcPr()
        tcBorders = tcPr.find(qn('w:tcBorders'))
        if tcBorders is None:
            tcBorders = OxmlElement('w:tcBorders')
            tcPr.append(tcBorders)
        if top_sz is not None:
            el = parse_xml(f'<w:top {nsdecls("w")} w:val="single" w:sz="{top_sz}" w:space="0" w:color="{color}"/>')
            tcBorders.append(el)
        if bottom_sz is not None:
            el = parse_xml(f'<w:bottom {nsdecls("w")} w:val="single" w:sz="{bottom_sz}" w:space="0" w:color="{color}"/>')
            tcBorders.append(el)


def prevent_row_split(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement('w:cantSplit'))


def repeat_header_row(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement('w:tblHeader'))


def add_page_number_field(run):
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls('w'))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls('w'))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls('w'))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls('w'))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def add_formatted_runs(p, text: str, font_name="Times New Roman", font_pt=10.0, base_italic=False):
    token_re = re.compile(r'(\*\*.*?\*\*|`[^`]+`|\_\{[^}]+\}|\^\{[^}]+\})')
    parts = token_re.split(text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            r = p.add_run(part[2:-2])
            r.bold = True
            r.italic = base_italic
            r.font.name = font_name
            r.font.size = Pt(font_pt)
        elif part.startswith("`") and part.endswith("`"):
            r = p.add_run(part[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(max(font_pt - 0.9, 6.6))
        elif part.startswith("_{") and part.endswith("}"):
            r = p.add_run(part[2:-1])
            r.italic = base_italic
            r.font.subscript = True
            r.font.name = font_name
            r.font.size = Pt(font_pt)
        elif part.startswith("^{") and part.endswith("}"):
            r = p.add_run(part[2:-1])
            r.italic = base_italic
            r.font.superscript = True
            r.font.name = font_name
            r.font.size = Pt(font_pt)
        else:
            r = p.add_run(part)
            r.italic = base_italic
            r.font.name = font_name
            r.font.size = Pt(font_pt)


def add_body_p(doc, text="", indent=True, space_after=2.6, space_before=0.0, font_pt=9.9, ls=1.10, base_italic=False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = ls
    if indent:
        pf.first_line_indent = Cm(0.42)
    add_formatted_runs(p, text, font_pt=font_pt, base_italic=base_italic)
    return p


def add_h1(doc, num, title):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(9.0)
    pf.space_after = Pt(3.0)
    pf.keep_with_next = True
    txt = f"{num}   {title}" if num else title
    r = p.add_run(txt)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(11.5)
    r.font.color.rgb = RGBColor(0x11, 0x11, 0x11)
    return p


def add_h2(doc, num, title):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(6.0)
    pf.space_after = Pt(2.0)
    pf.keep_with_next = True
    r = p.add_run(f"{num}   {title}")
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(10.0)
    r.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)
    return p


def add_equation(doc, eq_str: str, eq_num: str):
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    clear_table_borders(tbl)
    prevent_row_split(tbl.rows[0])
    c0, c1 = tbl.rows[0].cells
    c0.width = Cm(14.3)
    c1.width = Cm(1.3)
    p0 = c0.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_before = Pt(1.8)
    p0.paragraph_format.space_after = Pt(1.8)
    add_formatted_runs(p0, eq_str, font_pt=9.5, base_italic=True)

    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.space_before = Pt(1.8)
    p1.paragraph_format.space_after = Pt(1.8)
    r1 = p1.add_run(f"({eq_num})")
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(9.5)


def add_algorithm_box(doc):
    tbl = doc.add_table(rows=2, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    clear_table_borders(tbl)

    r0 = tbl.rows[0]
    prevent_row_split(r0)
    set_row_border(r0, top_sz=10, bottom_sz=6, color="111111")
    c0 = r0.cells[0]
    c0.width = Cm(15.6)
    set_cell_margins(c0, top=24, bottom=24, left=45, right=45)
    set_cell_shading(c0, "F2F4F8")
    p0 = c0.paragraphs[0]
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(0)
    p0.paragraph_format.keep_with_next = True
    add_formatted_runs(p0, "**Algorithm 1.** Closed-Loop E-RAG Adaptive Epistemic Verification and Budget Control", font_pt=8.4)

    r1 = tbl.rows[1]
    prevent_row_split(r1)
    set_row_border(r1, bottom_sz=10, color="111111")
    c1 = r1.cells[0]
    c1.width = Cm(15.6)
    set_cell_margins(c1, top=28, bottom=28, left=48, right=48)
    p1 = c1.paragraphs[0]
    p1.paragraph_format.space_before = Pt(0)
    p1.paragraph_format.space_after = Pt(0)
    p1.paragraph_format.line_spacing = 1.07
    algo_lines = (
        "**Input:** Question q; Normalized Index R; NLI Verifier M_{NLI}; Ceilings B_{ceil}; Thresholds (θ_{fast}, θ_{abs}, θ_{con}, γ_{min}).\n"
        "1: Profile Q_{prof} ← `QueryAnalyzer`(q); allocate soft operating budget B₀ and dynamic top-k₀ ∈ {1,2,3,4}.\n"
        "2: **Hop 0:** Retrieve deduplicated pool P₀ ← R.search(q, k₀); synthesize draft A₀ (`T=0.0`); decompose into DAG G = (C, E).\n"
        "3: Verify G is acyclic via DFS; link any orphaned bridge premises automatically behind prior ancestor claims.\n"
        "4: **for** hop t = 0, 1, ..., B_{ceil}.max_hops **do**\n"
        "5:     Score unseen (cᵢ, p) pairs via Dual-Granularity M_{NLI} (win-2 + neutral win-1 rescue + `joint_c*` pairs).\n"
        "6:     Apply entity/numeral match, sentence-local negation boundary, and same-passage background masking.\n"
        "7:     Update belief logits zᵢ (Eq. 2), sigmoid conf(cᵢ), and weakest-link eff(cᵢ) (Eq. 3) to obtain state Sₜ.\n"
        "8:     **if** Sₜ.contradiction_risk ≥ θ_{con} **then return** `'unknown'` (entity-grounded contradiction veto).\n"
        "9:     **if** Sₜ.dep_complete ∧ Sₜ.eff(A) ≥ θ_{fast} **then return** Aₜ (**Hop-0 / Early Fast Exit**).\n"
        "10:    **if** ΔU = E[Δeff]/ΔCost < γ_{min} ∨ B_{ceil} reached **then break** (`diminishing_returns`).\n"
        "11:    Formulate EIG bridge probe (or deterministic entity fallback) targeting c* = argmin eff(c); expand pool P_{t+1}.\n"
        "12: **if** 0.35 ≤ Sₜ.eff(A) ≤ 0.80 ∧ B_{ceil} permits **then** run Conditional Self-Consistency (`T=0.7`, 1..5 samples).\n"
        "13: **return** Aₜ **if** Sₜ.eff(A) ≥ θ_{abs} ∧ Sₜ.dep_complete **else** `'unknown'` (`abstained_low_confidence`)."
    )
    add_formatted_runs(p1, algo_lines, font_pt=8.1)


def add_caption(doc, label: str, text: str, is_table=True):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    if is_table:
        pf.space_before = Pt(5.0)
        pf.space_after = Pt(2.0)
        pf.keep_with_next = True
    else:
        pf.space_before = Pt(1.8)
        pf.space_after = Pt(4.5)
    pf.line_spacing = 1.04
    add_formatted_runs(p, f"**{label}** {text}", font_pt=8.5)
    return p


def add_springer_table(doc, headers, rows, col_widths_cm=None, bold_rows=None, align_cols=None, group_breaks=None, font_pt=7.2, keep_all_together=True):
    bold_rows = bold_rows or set()
    group_breaks = group_breaks or set()
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    clear_table_borders(tbl)

    hdr_row = tbl.rows[0]
    repeat_header_row(hdr_row)
    prevent_row_split(hdr_row)
    set_row_border(hdr_row, top_sz=10, bottom_sz=6, color="111111")
    for j, h in enumerate(headers):
        cell = hdr_row.cells[j]
        set_cell_shading(cell, "F2F4F8")
        set_cell_margins(cell, top=26, bottom=26, left=30, right=30)
        if col_widths_cm:
            cell.width = Cm(col_widths_cm[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = align_cols[j] if align_cols else (WD_ALIGN_PARAGRAPH.LEFT if j < 2 else WD_ALIGN_PARAGRAPH.CENTER)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.keep_with_next = True
        r = p.add_run(h)
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_pt)

    for i, row_vals in enumerate(rows):
        row = tbl.rows[i + 1]
        prevent_row_split(row)
        is_last = (i == len(rows) - 1)
        if is_last:
            set_row_border(row, bottom_sz=10, color="111111")
        elif i in group_breaks:
            set_row_border(row, bottom_sz=4, color="999999")

        is_erag = (i in bold_rows)
        keep_next = keep_all_together and (not is_last)
        for j, val in enumerate(row_vals):
            cell = row.cells[j]
            if is_erag:
                set_cell_shading(cell, "F8FAFC")
            set_cell_margins(cell, top=22, bottom=22, left=30, right=30)
            if col_widths_cm:
                cell.width = Cm(col_widths_cm[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = align_cols[j] if align_cols else (WD_ALIGN_PARAGRAPH.LEFT if j < 2 else WD_ALIGN_PARAGRAPH.CENTER)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            if keep_next:
                p.paragraph_format.keep_with_next = True
            add_formatted_runs(p, str(val), font_pt=font_pt)
    return tbl


# ---------------------------------------------------------------------------
# Live Verification Loader Across All 7,200 Frozen Executions
# ---------------------------------------------------------------------------
def gather_phase9_live():
    datasets = ["hotpotqa", "2wikimultihopqa", "musique"]
    retrievers = ["bm25", "minilm", "bge"]
    summaries, recs = {}, {}
    for ds in datasets:
        for ret in retrievers:
            for sys_name in ["ircot_controlled", "erag_adaptive"]:
                cdir = EXP_DIR / ds / "test" / sys_name / ret
                with open(cdir / "metrics_summary.json", "r", encoding="utf-8") as f:
                    summaries[(ds, ret, sys_name)] = json.load(f)
                with open(cdir / "predictions.jsonl", "r", encoding="utf-8") as f:
                    recs[(ds, ret, sys_name)] = [json.loads(l) for l in f if l.strip()]

    # Live matched-coverage and paired significance computations
    sig_rows = []
    rng = np.random.RandomState(13)
    for ds in datasets:
        for ret in retrievers:
            er_list = recs[(ds, ret, "erag_adaptive")]
            ir_list = recs[(ds, ret, "ircot_controlled")]
            er = {r["question_id"]: r for r in er_list}
            ir = {r["question_id"]: r for r in ir_list}
            qids = sorted(set(er) & set(ir))
            em_e = np.array([er[q]["em"] for q in qids])
            em_i = np.array([ir[q]["em"] for q in qids])
            f1_e = np.array([er[q]["f1"] for q in qids])
            f1_i = np.array([ir[q]["f1"] for q in qids])
            rc_e = np.array([er[q]["evidence_recall"] for q in qids])
            rc_i = np.array([ir[q]["evidence_recall"] for q in qids])

            b = sum(1 for a, bv in zip(em_e, em_i) if a == 1 and bv == 0)
            c = sum(1 for a, bv in zip(em_e, em_i) if a == 0 and bv == 1)
            nd = b + c
            if nd == 0:
                pval = 1.0
            elif nd < 25:
                pval = float(stats.binomtest(b, nd, 0.5).pvalue)
            else:
                pval = float(stats.chi2.sf(((abs(b - c) - 1.0) ** 2) / nd, df=1))

            def boot(diff_arr):
                bs = np.empty(10000)
                n = len(diff_arr)
                for k in range(10000):
                    idx = rng.randint(0, n, size=n)
                    bs[k] = np.mean(diff_arr[idx])
                return float(np.mean(diff_arr)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

            dem, dem_l, dem_h = boot(em_e - em_i)
            df1, df1_l, df1_h = boot(f1_e - f1_i)
            drc, drc_l, drc_h = boot(rc_e - rc_i)

            # Live matched coverage at IRCoT's answered count
            ir_ans = sum(1 for r in ir_list if not r.get("abstained", False))
            er_ranked = sorted(
                er_list,
                key=lambda r: (0 if r.get("abstained", False) else 1, r.get("raw_epistemic_confidence", r.get("confidence_for_calibration", 0.0))),
                reverse=True,
            )
            er_at_ir = float(np.mean([x["em"] for x in er_ranked[:ir_ans]])) if ir_ans else 0.0

            sig_rows.append({
                "ds": ds, "ret": ret,
                "dem": dem, "dem_ci": (dem_l, dem_h), "wins": b, "losses": c, "p": pval,
                "df1": df1, "df1_ci": (df1_l, df1_h),
                "drc": drc, "drc_ci": (drc_l, drc_h),
                "er_at_ir": er_at_ir,
                "brier_ir": summaries[(ds, ret, "ircot_controlled")]["brier_score"],
                "brier_er": summaries[(ds, ret, "erag_adaptive")]["brier_score"],
            })

    # Live BGE subtype table from predictions.jsonl
    subtype_rows = []
    for ds, dlbl in [("hotpotqa", "HotpotQA"), ("2wikimultihopqa", "2WikiQA"), ("musique", "MuSiQue")]:
        er_b = recs[(ds, "bge", "erag_adaptive")]
        ir_b = {r["question_id"]: r for r in recs[(ds, "bge", "ircot_controlled")]}
        for st, st_lbl in [("bridge", "Bridge"), ("comparison", "Comparison"), ("compositional", "Compositional"), ("direct", "Direct")]:
            sub_e = [r for r in er_b if (r.get("query_profile", {}) or {}).get("reasoning_type") == st]
            if not sub_e:
                continue
            sub_i = [ir_b[r["question_id"]] for r in sub_e]
            n = len(sub_e)
            em_i = float(np.mean([r["em"] for r in sub_i]))
            em_e = float(np.mean([r["em"] for r in sub_e]))
            ev_e = float(np.mean([r["evidence_recall"] for r in sub_e]))
            ag_e = float(np.mean([1.0 if r.get("all_gold", False) else 0.0 for r in sub_e]))
            h0 = sum(1 for r in sub_e if r.get("total_hops", 0) == 0) / n * 100
            h2p = sum(1 for r in sub_e if r.get("total_hops", 0) >= 2) / n * 100
            subtype_rows.append([
                dlbl if st == "bridge" else "", st_lbl, str(n),
                f"{em_i:.3f}", f"**{em_e:.3f}**" if em_e >= em_i else f"{em_e:.3f}",
                f"{ev_e:.3f}", f"{ag_e:.3f}", f"{h0:.1f}% / {h2p:.1f}%"
            ])

    # Historical cost_effectiveness_matrix_test400.csv rows
    cost_rows = []
    if COST_CSV.exists():
        with open(COST_CSV, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                cost_rows.append(row)

    return summaries, sig_rows, subtype_rows, cost_rows


# ---------------------------------------------------------------------------
# Main 8-Page Document Assembly
# ---------------------------------------------------------------------------
def build_docx(font_pt=9.7, ls=1.08, space_after=2.5, fig_w_cm=15.0):
    summaries, sig_rows, subtype_rows, cost_rows = gather_phase9_live()

    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.30)
    sec.bottom_margin = Cm(2.30)
    sec.left_margin = Cm(2.70)
    sec.right_margin = Cm(2.70)
    sec.header_distance = Cm(1.10)
    sec.footer_distance = Cm(1.10)
    sec.different_first_page_header_footer = True

    # Running Header (Pages 2-8)
    hdr = sec.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r_h = hdr.add_run("S. S. Kar et al.: E-RAG Adaptive for Calibrated Multi-Hop QA\t")
    r_h.font.name = "Times New Roman"
    r_h.font.size = Pt(8.5)
    r_h.font.color.rgb = RGBColor(0x44, 0x44, 0x44)
    hdr.paragraph_format.tab_stops.add_tab_stop(Cm(15.6), WD_ALIGN_PARAGRAPH.RIGHT)
    r_pg = hdr.add_run()
    r_pg.font.name = "Times New Roman"
    r_pg.font.size = Pt(8.5)
    add_page_number_field(r_pg)

    ftr1 = sec.first_page_footer.paragraphs[0]
    ftr1.alignment = WD_ALIGN_PARAGRAPH.LEFT
    rf1 = ftr1.add_run("Prepared in Springer Lecture Notes in Computer Science (LNCS) format — GITA Autonomous College, Bhubaneswar.")
    rf1.italic = True
    rf1.font.name = "Times New Roman"
    rf1.font.size = Pt(8.0)
    rf1.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    def bp(txt, indent=True, sa=space_after, sb=0.0):
        return add_body_p(doc, txt, indent=indent, space_after=sa, space_before=sb, font_pt=font_pt, ls=ls)

    # ---- TITLE & AUTHORS ----
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(2)
    p_title.paragraph_format.space_after = Pt(6)
    p_title.paragraph_format.line_spacing = 1.12
    rt = p_title.add_run(
        "Adaptive Epistemic Retrieval-Augmented Generation:\n"
        "Calibrated Multi-Hop Reasoning via Weakest-Link Belief Graphs and Marginal-Utility Budgeting"
    )
    rt.bold = True
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(13.8)

    p_auth = doc.add_paragraph()
    p_auth.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_auth.paragraph_format.space_after = Pt(2.5)
    ra = p_auth.add_run("Soumya Swarup Kar  •  Saumojit Santra  •  Temburu Akhil  •  Adapakala Manoj")
    ra.bold = True
    ra.font.name = "Times New Roman"
    ra.font.size = Pt(10.2)

    p_aff = doc.add_paragraph()
    p_aff.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_aff.paragraph_format.space_after = Pt(8.0)
    p_aff.paragraph_format.line_spacing = 1.10
    raff = p_aff.add_run(
        "Department of Computer Science & Engineering - AI & AIML\n"
        "GITA Autonomous College, Bhubaneswar, Odisha, India"
    )
    raff.font.name = "Times New Roman"
    raff.font.size = Pt(8.9)

    # ---- ABSTRACT & KEYWORDS ----
    p_abs = doc.add_paragraph()
    p_abs.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_abs.paragraph_format.left_indent = Cm(0.80)
    p_abs.paragraph_format.right_indent = Cm(0.80)
    p_abs.paragraph_format.space_after = Pt(3.5)
    p_abs.paragraph_format.line_spacing = 1.07
    add_formatted_runs(
        p_abs,
        "**Abstract.** Multi-hop question answering frequently breaks conventional Retrieval-Augmented Generation (RAG) pipelines "
        "whenever key bridge facts live in documents hidden beyond initial surface queries. While iterative approaches such as IRCoT "
        "expand passage pools step by step, they implicitly trust unverified intermediate drafts and respond with uniform overconfidence "
        "even when supporting evidence is missing. Conversely, early static verification pipelines expend excessive compute repeating "
        "consensus sampling on trivial lookups. We introduce **Adaptive Epistemic RAG (E-RAG Adaptive)**, a closed-loop neuro-symbolic "
        "framework treating candidate drafts as structured Directed Acyclic Graphs (DAGs) of atomic claims checked locally by a "
        "DeBERTa-v3 Natural Language Inference (NLI) cross-encoder. Rather than discarding split multi-document premises or triggering "
        "spurious contradiction vetoes on distractor prose, E-RAG pairs dual-granularity window scoring and cross-passage joint synthesis "
        "with entity-local negation guards, weakest-link topological confidence propagation, and marginal-utility budget governance. "
        "Following an audit that exposed legacy 256-token reasoning truncation (**Finding F-07**) and abstention calibration bugs, we freeze "
        "all 46 codebase files under SHA-256 checksums and benchmark 7,200 queries across HotpotQA, 2WikiMultiHopQA, and MuSiQue over "
        "BM25+, MiniLM, and BGE. Compared against an unbiased, token-remediated IRCoT-Controlled baseline, E-RAG boosts Evidence Recall "
        "by **+8.5 to +26.3 percentage points** (9/9 cells strictly positive under 95% CIs), lowers Expected Calibration Error by **38%–55%** "
        "across all 18 cells, and achieves statistically significant Exact Match gains across MuSiQue (p = 0.0020–0.0174), HotpotQA dense "
        "retrievers (p = 0.0060–0.0231), and 2WikiMultiHopQA BM25+ (p = 0.0007) while halving API spend versus static verification.",
        font_pt=8.9
    )

    p_kw = doc.add_paragraph()
    p_kw.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_kw.paragraph_format.left_indent = Cm(0.80)
    p_kw.paragraph_format.right_indent = Cm(0.80)
    p_kw.paragraph_format.space_after = Pt(6.5)
    add_formatted_runs(
        p_kw,
        "**Keywords:** Multi-Hop Question Answering · Retrieval-Augmented Generation · Epistemic Belief Graphs · NLI Verification · Calibration · Selective Abstention.",
        font_pt=8.8
    )

    # =========================================================================
    # 1. INTRODUCTION
    # =========================================================================
    add_h1(doc, "1", "Introduction")
    bp(
        "Asking a generative language model an encyclopedic question seems deceptively simple until the answer depends on "
        "connecting two quiet facts scattered across separate articles. In open-domain Retrieval-Augmented Generation (RAG) [1, 2], "
        "single-pass retrieve-then-read pipelines fetch documents matching only the surface wording of the initial question. When an "
        "intermediate bridge entity—such as identifying which East-Saxon monarch co-reigned alongside a minor historical figure—remains "
        "buried inside another page, static search misses the crucial context and the generator happily fabricates a fluent answer from stale "
        "parametric weights.",
        indent=False
    )
    bp(
        "Iterative pipelines like Interleaved Retrieval Chain-of-Thought (IRCoT) [6] address this blind spot by alternating between "
        "authoring incremental reasoning sentences and issuing follow-up retrieval queries. Yet when we began deploying and auditing "
        "iterative baselines on commodity CPU workstations paired with hosted reasoning endpoints (`openai/gpt-oss-20b`), three "
        "practical obstacles surfaced immediately. First, hosted reasoning models count internal chain-of-thought scratchpad tokens against "
        "shared generation caps; under legacy scripts specifying `step_max_tokens=256`, our audit (**Finding F-07**) revealed that models "
        "silently exhausted their token allowance before emitting follow-up search terms. Second, even with truncation removed, standard "
        "iterative readers lack an independent fact-checking arbiter: an early hallucinated entity steers every subsequent hop astray, while "
        "final answers emerge at implicit maximal certainty regardless of broken evidence chains. Third, naive self-verification prototypes "
        "swing to the opposite extreme—running uniform `k=5` consensus sampling on every easy question ($1.008 per 1,000 queries) and firing "
        "false contradiction vetoes whenever unrelated Wikipedia sentences happen to sit nearby."
    )
    bp(
        "These empirical tensions motivated **E-RAG Adaptive**. Rather than treating a draft response as an atomic string or spending identical "
        "compute on every question, E-RAG operates as a closed-loop neuro-symbolic state machine. A zero-cost `QueryAnalyzer` profiles "
        "question structure to size initial retrieval depth (`k₀ ∈ {1..4}`) and allocate soft compute tiers; candidate answers are decomposed "
        "into cycle-checked Directed Acyclic Graphs (DAGs) scored locally on CPU via `DeBERTa-v3` cross-encoder Natural Language Inference [21, 22]; "
        "split premises across distinct articles are rescued through joint cross-passage concatenation while distractor contradictions are "
        "scoped strictly by entity and sentence negation boundaries; weakest-link propagation bounds final confidence monotonically by the "
        "least-verified prerequisite; and a marginal-utility budget gate decides dynamically whether to exit fast at Hop 0, fetch targeted "
        "bridge evidence, invoke conditional self-consistency, or abstain cleanly as `'unknown'`."
    )
    bp(
        "Crucially, to ensure clean experimental integrity without post-hoc tuning, we locked all 46 codebase modules, configuration bounds, "
        "and 196 automated regression assertions under SHA-256 checksums before running 7,200 held-out evaluations spanning HotpotQA [3], "
        "2WikiMultiHopQA [4], and MuSiQue [5] across BM25+ [9], all-MiniLM-L6-v2 [10], and BAAI/bge-base-en-v1.5 [11]."
    )

    # =========================================================================
    # 2. RELATED WORK
    # =========================================================================
    add_h1(doc, "2", "Related Work")
    bp(
        "Classical sparse lexical retrieval such as Okapi BM25 [8] and its length-normalized lower-bounded extension BM25+ [9] "
        "remain formidable baselines in multi-hop QA because they preserve exact sensitivity to rare proper nouns, dates, and identifiers "
        "at sub-millisecond latency. Neural bi-encoders including DPR [7], MiniLM [10], and BGE [11] indexed over FAISS exact inner-product "
        "search (`IndexFlatIP`) [12] overcome lexical paraphrase gaps via normalized cosine similarity, while end-to-end pretraining frameworks "
        "such as REALM [13] and Atlas [14] co-adapt retriever and reader weights jointly. Nonetheless, single-pass systems condition retrieval "
        "exclusively on initial question tokens and miss implicit second- and third-hop bridges.",
        indent=False
    )
    bp(
        "Interactive multi-step frameworks weave search dynamically into reasoning traces. Self-Ask [15] exposes explicit sub-questions to narrow "
        "the compositionality gap, ReAct [16] interleaves free-form thought steps with environment lookup actions, and IRCoT [6] uses generated "
        "Chain-of-Thought steps directly as dense or sparse retrieval probes. Recent active methods—most notably FLARE [17], which triggers "
        "retrieval whenever next-token log-probabilities dip, and Self-RAG [18], which fine-tunes reflection critique tokens directly inside a "
        "Llama backbone—integrate generation-time adaptivity. However, hosted inference endpoints frequently omit raw token logprob vectors "
        "and preclude task-specific fine-tuning, motivating black-box model-agnostic verification."
    )
    bp(
        "In parallel, automated fact verification benchmarks like FEVER [19] and atomic precision frameworks like FActScore [20] established "
        "that fine-grained claim decomposition paired with NLI cross-encoders [21, 22] captures factual slip-ups masked by long-form fluency. "
        "Yet unweighted log-odds scoring over noisy Wikipedia paragraphs triggers false contradiction vetoes while failing multi-document premise "
        "joins, and unscaled Self-Consistency [23] ignores evidentiary grounding. Grounded in neural calibration theory [24] and selective "
        "classification risk-coverage guarantees [25], E-RAG Adaptive unifies external cross-encoder NLI, acyclic weakest-link dependency graphs, "
        "and marginal-utility compute control within an auditable open framework."
    )

    # =========================================================================
    # 3. METHODOLOGY: THE E-RAG ADAPTIVE ARCHITECTURE
    # =========================================================================
    add_h1(doc, "3", "Methodology: The E-RAG Adaptive Architecture")
    bp(
        "Figure 1 illustrates our four-stage feedback architecture connecting lightweight query profiling, leakage-free isolated passage "
        "retrieval, integrity-guarded epistemic DAG construction, dual-granularity NLI verification, and marginal-utility control. Rather than "
        "deploying heavy external vector clusters or LLM-based verifiers, every indexing and NLI operation executes locally inside 1.87 GB peak RAM.",
        indent=False
    )

    p_fig1 = doc.add_paragraph()
    p_fig1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_fig1.paragraph_format.space_before = Pt(2.0)
    p_fig1.paragraph_format.space_after = Pt(1.5)
    p_fig1.add_run().add_picture(str(FIG_DIR / "fig_springer_arch_v2.png"), width=Cm(fig_w_cm))
    add_caption(
        doc, "Fig. 1.",
        "Four-stage closed-loop E-RAG Adaptive architecture integrating zero-API query profiling, leakage-free isolated retrieval, "
        "dual-granularity and joint cross-passage NLI verification, weakest-link DAG propagation, conditional SC, and marginal-utility gating.",
        is_table=False
    )

    add_h2(doc, "3.1", "Query Profiling, Isolated Ingestion, and Epistemic DAG Integrity")
    bp(
        "Before touching remote APIs or neural verifiers, `QueryAnalyzer` parses each incoming question sub-millisecond using regex proper-noun "
        "extraction, 24 relational bridge stems (`directed by`, `successor`, `located in`), and 22 comparison markers (`same`, `both`, `older`) "
        "to assign reasoning typology (`direct`, `comparison`, `bridge`, `compositional`), bridge risk r_{b}, and ambiguity a_{q}. Dynamic initial "
        "retrieval depth k₀ ∈ {1,2,3,4} avoids wasting tokens on atomic lookups (k₀=1) while expanding recall for complex comparisons (k₀=4), "
        "simultaneously sizing soft operating quotas (`low`, `medium`, `high`) via initial uncertainty U₀ = min(1.0, 0.45·r_{b} + 0.35·a_{q} + 0.20·min(1.0, (hops-1)/2)).",
        indent=False
    )
    bp(
        "During ingestion normalization (`src/adaptive/datasets.py`), adapter classes strip every gold answer and `is_supporting` flag prior to "
        "indexing and hash permitted candidate passages via SHA-256 (`corpus_sha256()`), assigning unique `(dataset:qid:pIdx)` keys that prevent "
        "title collisions (such as duplicate article titles present across 1,293 MuSiQue questions). Conditioned on pool `P₀` and deterministic "
        "draft `A₀` (`T=0.0`), the claim decomposer extracts acyclic DAG `G=(C, E)` validated by DFS cycle rejection. Engineering audits led us "
        "to bake four protective guards directly into claim construction: stripping extraneous `'Answer:'` meta-prefixes that caused self-"
        "contradictions, appending terminal periods required for sharp DeBERTa-v3 entailment scoring, blocking unintended negative claims or "
        "silent entity swaps (`Baltimore Co.` vs. `Anne Arundel Co.`), and linking orphaned bridge claims behind preceding ancestors."
    )

    add_h2(doc, "3.2", "Dual-Granularity, Cross-Passage Synthesis & Weakest-Link Propagation")
    bp(
        "Locally hosted `cross-encoder/nli-deberta-v3-base` evaluates sliding two-sentence evidence windows (`w₂`, prefixed with passage title and "
        "capped at 512 tokens) in batches of 16 on CPU, persisting results via MD5 pair memoization (`results/nli_memo.pkl`). Our Phase 7 audits "
        "uncovered two frequent verification failures: long distracting clauses diluted entailment scores inside `w₂` windows (dropping true scores "
        "from `0.99` to `0.40`), while valid composite conclusions split across paragraphs scored as neutral when each passage was checked alone. "
        "To resolve both cleanly, E-RAG runs **Neutral-Only Single-Sentence Rescue** (`w₁`, retaining `w₂` contradiction maxima intact) and "
        "**Joint Cross-Passage Concatenation** (`joint_c*`), pairing top supporting windows across distinct passage titles whenever dependencies stay neutral.",
        indent=False
    )
    bp(
        "Equally critical, `EvidenceEvaluator` prevents noisy false contradictions via three precision filters before any penalty alters node belief: "
        "(1) entity presence checks retaining numeric identifiers (`10` in `10 Hudson Yards`); (2) sentence-local negation scoping confirming negation "
        "cues sit inside the same sentence naming the claim subject; and (3) same-passage coherence masking secondary conflict clauses whenever an "
        "adjacent window in the same article strongly entails the claim. Starting from neutral prior c₀ = 0.50 (L₀ = 0.0) with weights "
        "w_{s} = 1.8, w_{c} = 2.5, and clip = 6.0 (`configs/adaptive.yaml`), node logits update and propagate strictly along topological ancestors:"
    )
    add_equation(doc, "L_{raw}(cᵢ) = clip( logit(c₀) + w_{s}·∑_{(e,i)∈SUP} p_{ent}(e,i) − w_{c}·∑_{(e,i)∈CON} p_{con}^{eff}(e,i),  −6.0,  +6.0 )", "1")
    add_equation(doc, "conf(cᵢ) = σ(L_{raw}(cᵢ)) = 1 / (1 + exp(−L_{raw}(cᵢ))),    eff(cᵢ) = min( conf(cᵢ), min_{u∈Parents(cᵢ)} eff(u) )", "2")
    bp(
        "Weakest-link propagation ensures final answer confidence eff(A) = min_{c∈Critical} eff(c) never exceeds its least-verified dependency, "
        "generating an explicit 6-variable state Sₜ (`answer_confidence`, `evidence_sufficiency`, `dependency_completeness`, `contradiction_risk`, "
        "`claim_confidence`, and `unresolved_requirements`). Figure 2 depicts this mechanism live on frozen HotpotQA trace `5a83172455429954d2e2ec14`, "
        "showing how Adaptive Hop 1 bridge discovery paired with cross-passage `joint_c2` lifts eff(c₂) = 0.7937 to commit exact answer `'Sæward'`."
    )

    p_fig2 = doc.add_paragraph()
    p_fig2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_fig2.paragraph_format.space_before = Pt(2.0)
    p_fig2.paragraph_format.space_after = Pt(1.5)
    p_fig2.add_run().add_picture(str(FIG_DIR / "fig_springer_dag_v2.png"), width=Cm(fig_w_cm))
    add_caption(
        doc, "Fig. 2.",
        "Verified execution trace on frozen HotpotQA BGE item `5a83172455429954d2e2ec14`, illustrating Hop 1 bridge retrieval, "
        "`joint_c2` cross-passage synthesis (`w=0.749`), dependency edges (`Parents(c2)={c0,c1}`), and weakest-link commit.",
        is_table=False
    )

    add_h2(doc, "3.3", "Marginal-Utility Control, Conditional SC, and Hard Ceilings")
    bp(
        "Unlike earlier E-RAG prototypes requiring mandatory 2..5 sampling trajectories per query, E-RAG Adaptive accounts the greedy T=0.0 "
        "draft separately, unlocking **1-completion Hop-0 fast exits** whenever all critical parents and answer claims satisfy eff ≥ θ_{fast} = 0.80 "
        "(saving >50% API spend on straightforward factoids). When evidence remains incomplete, `AdaptiveRetrievalController` launches targeted EIG "
        "bridge queries (falling back deterministically to unresolved entity-predicate stems) provided marginal return clears utility thresholds:",
        indent=False
    )
    add_equation(doc, "ΔU = Δeff / (NormOpCost + ε) ≥ γ_{min} = 0.15    AND    Δeff ≥ 0.03", "3")
    bp(
        "Conditional Self-Consistency (T=0.7, 1..5 samples) activates solely within the intermediate uncertainty window [0.35, 0.80] and skips "
        "zero-support or contradicted states entirely. Centralized `EmergencyCeilings` inside `AdaptiveBudgetManager` guarantee hard safety bounds across "
        "10 operational dimensions (`Algorithm 1` and `Table 1`), while `AnswerAbstentionController` abstains safely whenever contradiction risk reaches "
        "θ_{con}=0.80, dependencies remain unlinked, or eff(A) < θ_{abs}=0.40."
    )
    add_algorithm_box(doc)

    add_caption(doc, "Table 1.", "Immutable Phase 8 frozen configuration parameters and emergency safety limits (`configs/adaptive.yaml`, 46-file SHA-256 freeze).")
    t1_headers = ["Subsystem", "Frozen Configuration Keys", "Locked Values & Operational Role"]
    t1_rows = [
        ["Generator & Cache", "model / effort / temp / SQLite SHA-256", "`gpt-oss-20b` (`$0.15/1M` in, `$0.60/1M` out) / effort `low` / `T=0.0` / `cache.sqlite`"],
        ["NLI Cross-Encoder", "nli.model / windows / θ_{s}, θ_{c} / memo", "`nli-deberta-v3-base` (184M CPU) / win-2 (+win-1 + `joint_c*`) / `0.50, 0.50` / `nli_memo.pkl`"],
        ["Belief & Gate Thresholds", "w_{s}, w_{c}, clip / θ_{fast,gap,abs,con}", "`1.8, 2.5, 6.0` / Hop-0 `0.80`, Bridge gap `0.60`, Abstain `0.40`, Contradiction veto `0.80`"],
        ["Utility & Hard Ceilings", "γ_{min}, Δeff / calls, tok, hops, pool, ret, nli, wall", "`0.15, 0.03` / `max 12 calls`, `16,384 tok`, `4 hops`, `15 docs`, `6 ret`, `40 NLI`, `45.0 s`"],
        ["IRCoT-Controlled Parity", "k / max_steps / step_max_tok / pool_cap", "`3 / 4 / 768` (retry `1024`, F-07 remediated) / `T=0.0` / `cap=12` / shared reader prompt"],
    ]
    add_springer_table(doc, t1_headers, t1_rows, col_widths_cm=[2.85, 4.35, 8.40], align_cols=[WD_ALIGN_PARAGRAPH.LEFT]*3, font_pt=7.2)

    # =========================================================================
    # 4. EXPERIMENTAL PROTOCOL AND DIAGNOSTIC AUDITS
    # =========================================================================
    add_h1(doc, "4", "Experimental Protocol and Pre-Freeze Diagnostics")
    bp(
        "**Host Hardware & Controlled Baseline Parity.** All CPU retrieval, FAISS exact cosine indexing (`IndexFlatIP`), and DeBERTa-v3 verification "
        "executed sequentially on commodity workstation hardware (Intel Core i5-1035G1 @ 1.00 GHz, 4 cores / 8 threads, 8.0 GB DDR4 RAM, Windows 11; "
        "simultaneous working set peaked at `1,866.1 MB`). Both E-RAG Adaptive and IRCoT-Controlled shared identical Groq generation endpoints, SQLite "
        "cache (`11,802` stored completions, `<0.5 ms` warm hit), and zero-leakage per-question distractor pools across HotpotQA (`10 paras/Q`, Dev-100 "
        "seed 42 / Test-400 continuity), 2WikiMultiHopQA (`10 paras/Q`, Dev-100 / Test-400 stratified seed 13 holdout), and MuSiQue Answerable (`20 paras/Q`, "
        "seed 13 holdout). Critically, besides resolving Finding F-07 (`step_max_tokens = 256 -> 768`), we patched a baseline measurement bug that previously "
        "logged `confidence_for_calibration = 1.0` even when IRCoT emitted `'unknown'`—an artifact that artificially forced baseline `AUROC = 0.500`.",
        indent=False
    )
    bp(
        "**Pre-Freeze Dev Diagnostics & Static Prototype Comparison (Table 2).** Before freezing code, staged experiments on isolated HotpotQA BGE "
        "development slices confirmed why every adaptive guard matters. Simply adding terminal punctuation normalization and `'Answer:'` meta-claim "
        "stripping (`Exp A`) raised Dev-30 EM from `0.467` to `0.500`; activating single-sentence neutral NLI rescue (`Exp B`) lifted EM to `0.567` "
        "(`F1 0.690`); and adding sentence-local negation boundary scoping (`Exp C`) boosted coverage to `0.833` while cutting Dev-30 API spend down "
        "to `$0.445/1k`—resolving 13 of 18 audited over-abstentions without weakening false-presupposition safety vetoes (`5adffb46`). Table 2 likewise "
        "benchmarks Phase 9 E-RAG Adaptive against historical Test-400 systems from `cost_effectiveness_matrix_test400.csv`: closed-book generation reaches "
        "just `0.200` EM, static single-pass RAG reaches `0.405` EM (`EvRec 0.744`), and unbudgeted static E-RAG-Reference burns `14.22` calls (`$1.008/1k`) "
        "for `0.4525` EM—whereas Phase 9 E-RAG Adaptive attains **0.5125 EM** while cutting API spend by **51.8% ($0.486/1k)**."
    )

    add_caption(doc, "Table 2.", "Historical Test-400 baseline progression (HotpotQA BGE) alongside Phase 7 isolated Dev-30 remediation audits (`Exp A -> AB -> ABC`).")
    t2_headers = ["Experiment / System Configuration", "Scope / Split", "EM", "F1", "EvRec", "Cov.", "ECE", "Calls", "Cost / 1k"]
    t2_rows = []
    # Load real historical baselines cleanly
    keep_hist = {"Closed-Book LLM": "Closed-Book (`gpt-oss-20b`)", "Standard RAG": "Standard Single-Pass RAG (k=3)", "E-RAG-Balanced": "Early Static E-RAG-Balanced", "E-RAG-Reference": "Early Static E-RAG-Ref (k=5 SC)"}
    for row in cost_rows:
        if row["system"] in keep_hist:
            t2_rows.append([
                keep_hist[row["system"]], "Test-400",
                f"{float(row['em']):.4f}", f"{float(row['f1']):.4f}", f"{float(row['gold_recall']):.3f}",
                f"{float(row['coverage']):.2f}", f"{float(row['ece']):.3f}", f"{float(row['mean_llm_calls']):.2f}",
                f"${float(row['cost_per_1k_usd']):.3f}"
            ])
    er_hp_bge = summaries[("hotpotqa", "bge", "erag_adaptive")]
    t2_rows.append([
        "**E-RAG Adaptive (Phase 9 Frozen)**", "**Test-400**",
        f"**{er_hp_bge['exact_match']:.4f}**", f"**{er_hp_bge['token_f1']:.4f}**", f"**{er_hp_bge['evidence_recall']:.3f}**",
        f"**{er_hp_bge['coverage']:.2f}**", f"**{er_hp_bge['ece_10bin']:.3f}**", f"**{er_hp_bge['mean_llm_calls']:.2f}**",
        f"**${er_hp_bge['cost_per_1k_usd']:.3f}**"
    ])
    t2_rows.extend([
        ["Phase 7 v7 Pre-Fix Baseline", "Dev-30 BGE", "0.4667", "0.5846", "0.883", "0.70", "0.141", "2.93", "$0.487"],
        ["+ Exp A (`.` norm. + meta-strip)", "Dev-30 BGE", "0.5000", "0.6402", "0.883", "0.77", "0.204", "2.93", "$0.480"],
        ["+ Exp AB (win-1 neutral NLI rescue)", "Dev-30 BGE", "0.5667", "0.6902", "0.883", "0.80", "0.189", "2.83", "$0.467"],
        ["+ Exp ABC (sentence-local neg. scope)", "Dev-30 BGE", "**0.5667**", "**0.6902**", "0.883", "**0.83**", "0.194", "**2.73**", "**$0.445**"],
    ])
    add_springer_table(doc, t2_headers, t2_rows,
                       col_widths_cm=[4.25, 1.45, 1.15, 1.15, 1.10, 0.95, 1.05, 1.00, 1.25],
                       bold_rows={4, 8}, group_breaks={4}, font_pt=7.0)

    # =========================================================================
    # 5. EMPIRICAL RESULTS AND STATISTICAL ANALYSIS (PHASE 9)
    # =========================================================================
    add_h1(doc, "5", "Empirical Results and Statistical Analysis (Phase 9)")
    bp(
        "**Complete 18-Cell Benchmark Performance (Table 3, Fig. 3).** Sealing 46 artifacts in `research/freeze/freeze_manifest.json` (`196/196` "
        "tests passing), Phase 9 executed 7,200 strictly held-out evaluations across 18 `(dataset × retriever × system)` cells. E-RAG Adaptive "
        "outperforms IRCoT-Controlled on **8 of 9 Exact Match comparisons** (`+4.00` to `+8.75` pts, trailing trivially by `-0.25` pts on `2Wiki BGE`) "
        "and surpasses IRCoT on **Token F1 in all 9 settings** (`+1.59` to `+10.28` pts). More strikingly, multi-document evidence grounding leaps "
        "by **+8.50 to +26.27 percentage points in Evidence Recall** (climbing to `0.971` on 2Wiki BGE) and by **+15.5 to +42.8 points in complete "
        "All-Gold support** (jumping from `0.450` to `0.878` on 2Wiki BM25+ and from `0.135` to `0.480` on MuSiQue BM25+). Equally consistent across "
        "all 18 cells, 10-bin Expected Calibration Error drops by **38% to 55%** relative to IRCoT.",
        indent=False
    )

    add_caption(doc, "Table 3.", "Complete 18-cell frozen Test-400 accuracy, retrieval grounding, calibration, and cost matrix (`N=400` per cell; bold marks cell winner).")
    t3_headers = ["Dataset", "Ret.", "Sys.", "EM", "F1", "EvRec", "AllGold", "Cov.", "SelEM", "ECE", "AUROC", "Calls", "NLI", "Cost/1k", "Lat(s)"]
    t3_rows = []
    t3_bold, t3_breaks = set(), set()
    ds_map = {"hotpotqa": "HotpotQA", "2wikimultihopqa": "2WikiQA", "musique": "MuSiQue"}
    ret_map = {"bm25": "BM25+", "minilm": "MiniLM", "bge": "BGE"}
    ir_idx = 0
    for ds in ["hotpotqa", "2wikimultihopqa", "musique"]:
        for ret in ["bm25", "minilm", "bge"]:
            ir = summaries[(ds, ret, "ircot_controlled")]
            er = summaries[(ds, ret, "erag_adaptive")]
            def fmt(v_ir, v_er, hi=True, d=3):
                si, se = f"{v_ir:.{d}f}", f"{v_er:.{d}f}"
                if (hi and v_ir > v_er + 1e-9) or (not hi and v_ir < v_er - 1e-9):
                    si = f"**{si}**"
                elif (hi and v_er > v_ir + 1e-9) or (not hi and v_er < v_ir - 1e-9):
                    se = f"**{se}**"
                return si, se
            emi, eme = fmt(ir["exact_match"], er["exact_match"], d=4)
            f1i, f1e = fmt(ir["token_f1"], er["token_f1"], d=4)
            evi, eve = fmt(ir["evidence_recall"], er["evidence_recall"])
            agi, age = fmt(ir["all_gold_recall"], er["all_gold_recall"])
            sei, see = fmt(ir["selective_em"], er["selective_em"])
            eci, ece = fmt(ir["ece_10bin"], er["ece_10bin"], hi=False)
            aui, aue = fmt(ir["auroc"], er["auroc"])
            t3_rows.append([ds_map[ds], ret_map[ret], "IRCoT", emi, f1i, evi, agi, f"{ir['coverage']:.2f}", sei, eci, aui, f"{ir['mean_llm_calls']:.2f}", "0.0", f"${ir['cost_per_1k_usd']:.3f}", f"{ir['mean_latency_ms']/1000:.2f}"])
            t3_rows.append(["", "", "E-RAG", eme, f1e, eve, age, f"{er['coverage']:.2f}", see, ece, aue, f"{er['mean_llm_calls']:.2f}", f"{er['mean_nli_ops']:.1f}", f"${er['cost_per_1k_usd']:.3f}", f"{er['mean_latency_ms']/1000:.2f}"])
            t3_bold.add(ir_idx + 1)
            t3_breaks.add(ir_idx + 1)
            ir_idx += 2
    add_springer_table(doc, t3_headers, t3_rows,
                       col_widths_cm=[1.30, 0.85, 0.86, 0.98, 0.98, 0.90, 0.92, 0.72, 0.90, 0.90, 0.90, 0.82, 0.76, 1.00, 0.88],
                       bold_rows=t3_bold, group_breaks=t3_breaks, font_pt=6.8, keep_all_together=False)

    p_fig3 = doc.add_paragraph()
    p_fig3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_fig3.paragraph_format.space_before = Pt(3.0)
    p_fig3.paragraph_format.space_after = Pt(1.5)
    p_fig3.add_run().add_picture(str(FIG_DIR / "fig_springer_results_v2.png"), width=Cm(fig_w_cm))
    add_caption(
        doc, "Fig. 3.",
        "Phase 9 frozen Test-400 results across all 9 dataset–retriever combinations: (a) Exact Match with McNemar significance stars "
        "(`* p<0.05`, `** p<0.01`), (b) Evidence Recall bars alongside All-Gold diamond/triangle markers, and (c) 10-bin ECE reductions.",
        is_table=False
    )

    bp(
        "**Statistical Significance & Subtype Dynamics (Tables 4–5, Fig. 4).** Exact two-sided McNemar tests [26] and 10,000-sample paired "
        "bootstrap intervals (`Table 4`) confirm statistically significant Exact Match superiority (`p < 0.05`) in **6 of 9 configurations**: "
        "HotpotQA MiniLM (`p=0.0060`), HotpotQA BGE (`p=0.0231`), 2Wiki BM25+ (`p=0.0007`, 68 vs. 33 wins), and all three MuSiQue backbones "
        "(`p=0.0020–0.0174`), while 95% Evidence Recall CIs sit strictly above zero in **all 9 pairings**. Notice in `Table 5` how E-RAG adapts "
        "effort transparently to question structure on BGE: zero-hop fast exits resolve `57.5%` of Direct queries and `46.8%` of Comparisons on "
        "HotpotQA (`51.2%` overall at `0.620 EM`), whereas harder Compositional chains automatically scale into 2+ hops on `81.0%` of 2Wiki and "
        "`63.1%` of MuSiQue compositional inputs. Moreover, running E-RAG over lightweight sparse BM25+ on 2Wiki (`0.4150` EM, `0.944` EvRec) "
        "virtually ties dense BGE IRCoT (`0.4225` EM), showing iterative EIG retrieval bridges sparse retriever deficits.",
        sb=2.0
    )

    add_caption(doc, "Table 4.", "Paired McNemar significance tests, 10,000-sample bootstrap 95% CIs (E-RAG − IRCoT), matched-coverage `@IR-Cov`, and Brier reduction (`N=400`).")
    t4_headers = ["Dataset / Ret.", "Δ EM [95% CI]", "Wins", "McNemar p", "Δ EvRec [95% CI]", "IR SelEM", "ER@IR-Cov", "Brier (IR->ER)"]
    t4_rows = []
    for s in sig_rows:
        ds, ret = s["ds"], s["ret"]
        ir = summaries[(ds, ret, "ircot_controlled")]
        ptxt = f"**{s['p']:.4f}**" if s["p"] < 0.05 else f"{s['p']:.4f}"
        t4_rows.append([
            f"{ds_map[ds]} {ret_map[ret]}",
            f"{s['dem']:+.3f} [{s['dem_ci'][0]:+.3f},{s['dem_ci'][1]:+.3f}]",
            f"{s['wins']}/{s['losses']}", ptxt,
            f"**{s['drc']:+.3f}** [{s['drc_ci'][0]:+.2f},{s['drc_ci'][1]:+.2f}]",
            f"{ir['selective_em']:.3f}", f"**{s['er_at_ir']:.3f}**" if s["er_at_ir"] > ir["selective_em"] else f"{s['er_at_ir']:.3f}",
            f"{s['brier_ir']:.3f}->**{s['brier_er']:.3f}**"
        ])
    add_springer_table(doc, t4_headers, t4_rows,
                       col_widths_cm=[2.05, 2.55, 0.95, 1.30, 2.40, 1.25, 1.40, 2.15],
                       group_breaks={2, 5}, font_pt=7.0)

    add_caption(doc, "Table 5.", "Question reasoning-subtype accuracy and adaptive Hop-0 / Hop-2+ compute allocation on Test-400 (BGE backbone).")
    t5_headers = ["Dataset", "QueryProfile Subtype", "N", "IRCoT EM", "E-RAG EM", "E-RAG EvRec", "E-RAG AllGold", "Hop-0 / Hop-2+"]
    add_springer_table(doc, t5_headers, subtype_rows,
                       col_widths_cm=[1.50, 2.55, 0.70, 1.35, 1.35, 1.50, 1.55, 2.25],
                       group_breaks={3, 7}, font_pt=7.0)

    p_fig4 = doc.add_paragraph()
    p_fig4.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_fig4.paragraph_format.space_before = Pt(3.0)
    p_fig4.paragraph_format.space_after = Pt(1.5)
    p_fig4.add_run().add_picture(str(FIG_DIR / "fig_springer_pareto_reliability_v2.png"), width=Cm(fig_w_cm))
    add_caption(
        doc, "Fig. 4.",
        "Dynamics & calibration diagnostics: (a) Selective EM across coverage percentiles (BGE), (b) EM-vs-Cost Pareto shift from unbudgeted "
        "`Static E-RAG-Ref ($1.01)` to `E-RAG Adaptive ($0.486)`, (c) Dynamic Hop-0..4 allocation, and (d) Pooled 10-bin reliability calibration.",
        is_table=False
    )

    # =========================================================================
    # 6. DISCUSSION, ERROR ANALYSIS & REPRODUCIBILITY
    # =========================================================================
    add_h1(doc, "6", "Discussion, Limitations, and Reproducibility")
    bp(
        "**Why Recall Gains Narrow Slightly on Raw 2Wiki BGE Exact Match.** Inspecting the seeming puzzle on 2WikiMultiHopQA BGE—where E-RAG "
        "captures `97.1%` Evidence Recall (`92.8%` All-Gold vs. `55.3%` for IRCoT) yet ties IRCoT at `0.4200` EM—reveals an instructive "
        "precision–recall boundary. Auditing saved `draft_answer` fields inside `predictions.jsonl` shows that E-RAG's initial drafts already "
        "contained the exact gold answer on `52.0%–57.3%` of queries (`+15` to `+19` pts above IRCoT), and abstaining blocked genuinely bad "
        "hallucinations on MuSiQue (`12.2%–16.0%` abstained draft EM). However, on 2Wiki's intricate genealogical and noble-title hops, "
        "`42` valid drafts (`10.5%` raw EM) were conservatively withheld when `DeBERTa-v3` hesitated on unstated biographical aliases (`Prince` vs. "
        "`Prince Rogers Nelson`). Bridging implicit gazetteer aliases before NLI scoring offers immediate headroom.",
        indent=False
    )
    bp(
        "**Granularity Sensitivity, Logit Saturation & CPU Latency.** A related insight emerges from normalized string grading: substantial non-EM "
        "misses involve factually sound strings (`110 acres` vs. `110`, `Paul Thomas Mann` vs. `Thomas Mann`, or Unicode non-breaking hyphens "
        "`U+2011`), which explains why Token F1 rises universally in all 9 cells. Qualitatively, `Table 6` illustrates how our precision "
        "remediations cure formatting/window false negatives (`5ae113de`, `5add2dae`, `5adde99b`) while strictly retaining false-presupposition "
        "contradiction halts (`5adffb46`). Regarding calibration (`Fig. 4d`), unweighted additive logit accumulation (`Eq. 1`) cleanly "
        "separates ungrounded `0.0/0.5` states from verified chains—cutting full-set ECE by 38%–55%—yet repeated passage matches cluster answered "
        "confidences inside `[0.85, 0.998]`, saturating intra-answer `Selective AUROC`. Finally, profiling (`1,866.1 MB` peak RAM) attributes "
        "`59.7%` of mean wall-clock runtime (`1,605.9 ms`) to CPU DeBERTa cross-encoding versus just `0.1%` (`4.0 ms`) to DAG propagation—indicating "
        "straightforward acceleration via ONNX/GPU batching."
    )
    bp(
        "**Scope & Reproducibility Disclosure.** All 46 locked codebase/YAML digests, 7,200 full `predictions.jsonl` telemetry logs, bootstrap/McNemar "
        "scripts, and 196 passing `pytest` assertions are preserved verbatim with zero post-freeze edits. HotpotQA Test-400 functioned as an "
        "established development-continuity benchmark, whereas 2WikiMultiHopQA and MuSiQue Test-400 cohorts remained strictly unseen until Phase 9; "
        "external unstructured PDF/OCR connectors and external persistent vector servers sit outside the Phase 8 scope."
    )

    add_caption(doc, "Table 6.", "Representative audited dev and frozen execution traces illustrating verification precision and contradiction safety.")
    t6_headers = ["Query ID (Slice)", "Draft / Gold", "Audited Mechanism", "Observed Outcome & Verification Impact"]
    t6_rows = [
        ["5a831724 (HP BGE)", "`Sæward` / `Sæward`", "Hop-1 + `joint_c2` concat", "Split passages joined (`w=0.749`) -> `eff=0.794`, **EM=1.0**"],
        ["5ae113de (HP dev)", "`110 acres` / `110`", "Punctuation normalization", "Adding terminal `.` lifted `p_ent` `0.402 -> 0.990`; `F1=0.67`"],
        ["5add2dae (HP dev)", "`W. R. Grace Bldg.`", "Dual-Granularity Win-1", "`10 Hudson Yards` win-2 `0.402` rescued via win-1 `0.992`; **EM=1.0**"],
        ["5adde99b (HP dev)", "`45th Inf. Div.`", "Meta-claim wrapper strip", "Stripped `'Answer: ...'` wrapper (`CON=0.995`) -> **EM=1.0**"],
        ["5adffb46 (HP BM25)", "`unknown` (abstained)", "False-presupposition veto", "Refuted false premise on Harrison UK #1 single; **faithfully abstained**"],
    ]
    add_springer_table(doc, t6_headers, t6_rows, col_widths_cm=[2.65, 2.35, 3.15, 7.45], align_cols=[WD_ALIGN_PARAGRAPH.LEFT]*4, font_pt=7.0)

    # =========================================================================
    # 7. CONCLUSION
    # =========================================================================
    add_h1(doc, "7", "Conclusion")
    bp(
        "We presented **E-RAG Adaptive**, framing multi-hop QA as closed-loop reasoning over a cycle-free Epistemic Dependency DAG evaluated "
        "through dual-granularity cross-encoder NLI, entity-scoped contradiction filtering, weakest-link belief propagation, and marginal-utility "
        "budget control. Evaluated under an immutable 46-file SHA-256 freeze across 7,200 held-out Test-400 queries against an unbiased, "
        "token-remediated IRCoT-Controlled comparator, E-RAG improves multi-document Evidence Recall by +8.5 to +26.3 percentage points across all "
        "nine dataset–retriever settings, establishes statistically significant Exact Match gains across MuSiQue, HotpotQA dense retrievers, and "
        "2Wiki BM25+, slashes Expected Calibration Error by 38%–55%, and halves API expenditure relative to early static verification prototypes. "
        "Future engineering will integrate ONNX FP16 NLI batching alongside isotonic calibration trained over non-additive DAG telemetry features.",
        indent=False
    )

    # =========================================================================
    # REFERENCES (Complete Springer LNCS list of citations used)
    # =========================================================================
    add_h1(doc, "", "References")
    refs = [
        "Lewis, P., et al.: Retrieval-augmented generation for knowledge-intensive NLP tasks. In: NeurIPS, vol. 33, pp. 9459–9474 (2020)",
        "Gao, Y., et al.: Retrieval-augmented generation for large language models: A survey. arXiv:2312.10997 (2023)",
        "Yang, Z., et al.: HotpotQA: A dataset for diverse, explainable multi-hop question answering. In: EMNLP, pp. 2369–2380 (2018)",
        "Ho, X., Nguyen, A.-K. D., Sugawara, S., Aizawa, A.: Constructing a multi-hop QA dataset for comprehensive evaluation of reasoning steps. In: COLING, pp. 6609–6625 (2020)",
        "Trivedi, H., Balasubramanian, N., Khot, T., Sabharwal, A.: MuSiQue: Multihop questions via single-hop question composition. TACL 10, 539–554 (2022)",
        "Trivedi, H., Balasubramanian, N., Khot, T., Sabharwal, A.: Interleaving retrieval with chain-of-thought reasoning for knowledge-intensive multi-step questions. In: ACL, pp. 10014–10037 (2023)",
        "Karpukhin, V., et al.: Dense passage retrieval for open-domain question answering. In: EMNLP, pp. 6769–6781 (2020)",
        "Robertson, S., Zaragoza, H.: The probabilistic relevance framework: BM25 and beyond. Found. Trends Inf. Retr. 3(4), 333–389 (2009)",
        "Lv, Y., Zhai, C.: Lower-bounding term frequency normalization. In: Proc. 20th ACM CIKM, pp. 7–16 (2011)",
        "Wang, W., et al.: MiniLM: Deep self-attention distillation for task-agnostic compression of pre-trained transformers. In: NeurIPS, vol. 33, pp. 5776–5788 (2020)",
        "Xiao, S., Liu, Z., Zhang, P., Muennighoff, N.: C-Pack: Packed resources to advance general Chinese embeddings. In: ACM SIGIR, pp. 641–649 (2024)",
        "Johnson, J., Douze, M., Jegou, H.: Billion-scale similarity search with GPUs. IEEE Trans. Big Data 7(3), 535–547 (2021)",
        "Guu, K., Lee, K., Tung, Z., Pasupat, P., Chang, M.: REALM: Retrieval-augmented language model pre-training. In: ICML, pp. 3929–3938 (2020)",
        "Izacard, G., et al.: Atlas: Few-shot learning with retrieval augmented language models. J. Mach. Learn. Res. 24, 1–43 (2023)",
        "Press, O., et al.: Measuring and narrowing the compositionality gap in language models. In: Findings of EMNLP, pp. 5687–5711 (2023)",
        "Yao, S., et al.: ReAct: Synergizing reasoning and acting in language models. In: ICLR (2023)",
        "Jiang, Z., et al.: Active retrieval augmented generation. In: EMNLP, pp. 7969–7992 (2023)",
        "Asai, A., Wu, Z., Wang, Y., Sil, A., Hajishirzi, H.: Self-RAG: Learning to retrieve, generate, and critique through self-reflection. In: ICLR (2024)",
        "Thorne, J., Vlachos, A., Christodoulopoulos, C., Mittal, A.: FEVER: A large-scale dataset for fact extraction and verification. In: NAACL-HLT, pp. 809–819 (2018)",
        "Min, S., et al.: FActScore: Fine-grained atomic evaluation of factual precision in long form text generation. In: EMNLP, pp. 12076–12100 (2023)",
        "He, P., Gao, J., Chen, W.: DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training. In: ICLR (2023)",
        "Laurer, M., van Atteveldt, W., Casas, A., Welbers, K.: Less annotating, more classifying: Deep transfer learning and BERT-NLI. Political Analysis 32(1), 84–100 (2024)",
        "Wang, X., et al.: Self-consistency improves chain of thought reasoning in language models. In: ICLR (2023)",
        "Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q.: On calibration of modern neural networks. In: ICML, pp. 1321–1330 (2017)",
        "Geifman, Y., El-Yaniv, R.: Selective classification for deep neural networks. In: NeurIPS, vol. 30, pp. 4878–4887 (2017)",
        "McNemar, Q.: Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika 12(2), 153–157 (1947)",
    ]
    for idx, ref in enumerate(refs, 1):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pf = p.paragraph_format
        pf.left_indent = Cm(0.58)
        pf.first_line_indent = Cm(-0.58)
        pf.space_before = Pt(0)
        pf.space_after = Pt(1.4)
        pf.line_spacing = 1.05
        rn = p.add_run(f"{idx}.\t{ref}")
        rn.font.name = "Times New Roman"
        rn.font.size = Pt(8.5)

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    print(f"Saved docx to {OUT_DOCX}")


def export_pdf():
    ps_script = rf'''
$word = $null
$doc = $null
try {{
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $doc = $word.Documents.Open("{os.path.abspath(OUT_DOCX)}", $false, $true, $false)
    $doc.ExportAsFixedFormat("{os.path.abspath(OUT_PDF)}", 17)
}} finally {{
    if ($doc -ne $null) {{ $doc.Close($false) }}
    if ($word -ne $null) {{ $word.Quit() }}
}}
'''
    ps_file = OUT_DOCX.parent / "_export_springer_8p.ps1"
    with open(ps_file, "w", encoding="utf-8") as f:
        f.write(ps_script)
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_file)], check=True)
    ps_file.unlink(missing_ok=True)

    reader = pypdf.PdfReader(str(OUT_PDF))
    print(f"Exported PDF: {OUT_PDF} | TOTAL PAGES = {len(reader.pages)}")
    for i, pg in enumerate(reader.pages):
        lines = [x.strip() for x in (pg.extract_text() or "").splitlines() if x.strip()]
        head = lines[0][:55] if lines else ""
        print(f"  p{i+1:02d}: {len(lines):2d}L | imgs={len(pg.images)} | {head}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--font-pt", type=float, default=9.6)
    parser.add_argument("--ls", type=float, default=1.07)
    parser.add_argument("--space-after", type=float, default=2.4)
    parser.add_argument("--fig-w-cm", type=float, default=14.8)
    args = parser.parse_args()
    build_docx(font_pt=args.font_pt, ls=args.ls, space_after=args.space_after, fig_w_cm=args.fig_w_cm)
    export_pdf()
