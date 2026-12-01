"""
Builds a publishable, strictly 6-page Springer LNCS-formatted Word (.docx) and PDF
research paper with the redesigned 4-stage architecture diagram, GITA Autonomous
College authors, and full empirical coverage across all phases (Phases 0-10).
"""
import json
import re
from pathlib import Path
import numpy as np
from scipy import stats

import docx
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

import sys
sys.path.insert(0, r"D:\erag")

BASE_DIR = Path(r"D:\erag")
EXP_DIR = BASE_DIR / "research" / "experiments" / "erag_adaptive" / "phase9_test_frozen"
FIG_DIR = BASE_DIR / "research" / "paper" / "figures"
OUT_DOCX = BASE_DIR / "research" / "paper" / "E-RAG_Adaptive_Springer_6Page.docx"
OUT_PDF = BASE_DIR / "research" / "paper" / "E-RAG_Adaptive_Springer_6Page.pdf"


# ---------------------------------------------------------------------------
# XML Helpers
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


def add_formatted_runs(p, text: str, font_name="Times New Roman", font_pt=9.8, base_italic=False):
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
            r.font.size = Pt(max(font_pt - 0.9, 6.5))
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


# ---------------------------------------------------------------------------
# Typography Helpers
# ---------------------------------------------------------------------------
def add_body_p(doc, text="", indent=True, space_after=2.8, space_before=0.0, font_pt=10.0, base_italic=False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = 1.10
    if indent:
        pf.first_line_indent = Cm(0.42)
    add_formatted_runs(p, text, font_pt=font_pt, base_italic=base_italic)
    return p


def add_bullet_p(doc, bold_prefix, text, space_after=2.0, font_pt=9.8):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.left_indent = Cm(0.48)
    pf.first_line_indent = Cm(-0.26)
    pf.space_before = Pt(0)
    pf.space_after = Pt(space_after)
    pf.line_spacing = 1.09
    r_bul = p.add_run("•  ")
    r_bul.font.name = "Times New Roman"
    r_bul.font.size = Pt(font_pt)
    add_formatted_runs(p, f"**{bold_prefix}**{text}", font_pt=font_pt)
    return p


def add_h1(doc, num, title):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(8.5)
    pf.space_after = Pt(2.8)
    pf.keep_with_next = True
    txt = f"{num}   {title}" if num else title
    r = p.add_run(txt)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(11.2)
    r.font.color.rgb = RGBColor(0x11, 0x11, 0x11)
    return p


def add_h2(doc, num, title):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(5.5)
    pf.space_after = Pt(1.8)
    pf.keep_with_next = True
    r = p.add_run(f"{num}   {title}")
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(9.8)
    r.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)
    return p


def add_equation(doc, eq_str: str, eq_num: str):
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    clear_table_borders(tbl)
    prevent_row_split(tbl.rows[0])
    c0, c1 = tbl.rows[0].cells
    c0.width = Cm(14.5)
    c1.width = Cm(1.2)
    p0 = c0.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_before = Pt(1.5)
    p0.paragraph_format.space_after = Pt(1.5)
    add_formatted_runs(p0, eq_str, font_pt=9.4, base_italic=True)

    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.space_before = Pt(1.5)
    p1.paragraph_format.space_after = Pt(1.5)
    r1 = p1.add_run(f"({eq_num})")
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(9.4)


def add_algorithm_box(doc):
    tbl = doc.add_table(rows=2, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    clear_table_borders(tbl)

    r0 = tbl.rows[0]
    prevent_row_split(r0)
    set_row_border(r0, top_sz=10, bottom_sz=6, color="111111")
    c0 = r0.cells[0]
    c0.width = Cm(15.7)
    set_cell_margins(c0, top=24, bottom=24, left=45, right=45)
    set_cell_shading(c0, "F2F4F8")
    p0 = c0.paragraphs[0]
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(0)
    p0.paragraph_format.keep_with_next = True
    add_formatted_runs(p0, "**Algorithm 1.** E-RAG Adaptive Epistemic Verification & Marginal-Utility Control Loop", font_pt=8.2)

    r1 = tbl.rows[1]
    prevent_row_split(r1)
    set_row_border(r1, bottom_sz=10, color="111111")
    c1 = r1.cells[0]
    c1.width = Cm(15.7)
    set_cell_margins(c1, top=26, bottom=26, left=48, right=48)
    p1 = c1.paragraphs[0]
    p1.paragraph_format.space_before = Pt(0)
    p1.paragraph_format.space_after = Pt(0)
    p1.paragraph_format.line_spacing = 1.05
    algo_lines = (
        "**Input:** Query q; Retriever R; Verifier M_{NLI}; Ceilings B_{ceil}; Thresholds (θ_{fast}, θ_{abs}, θ_{contra}, γ_{min}).\n"
        "1: Profile Q_{prof} ← `QueryAnalyzer`(q); allocate soft budget B₀ and initial top-k₀ ∈ {1,2,3,4}.\n"
        "2: **Hop 0:** Retrieve P₀ ← R.search(q, k₀); draft A₀ (`T=0.0`); decompose into DAG G = (C, E).\n"
        "3: **for** hop t = 0, 1, ..., B_{ceil}.max_hops **do**\n"
        "4:     Score unseen (cᵢ, p) via Dual-Granularity M_{NLI} (win-2 + neutral win-1 rescue) w/ entity-local negation.\n"
        "5:     Propagate zᵢ & weakest-link eff(cᵢ) along critical paths -> Epistemic State Sₜ (6 variables).\n"
        "6:     **if** Sₜ.contradiction_risk ≥ θ_{contra} **then return** `'unknown'` (veto; skip SC).\n"
        "7:     **if** Sₜ.ev_suff = 1.0 ∧ Sₜ.dep_complete ∧ Sₜ.conf(A) ≥ θ_{fast} **then return** Aₜ (fast exit).\n"
        "8:     **if** ΔU = E[Δconf]/ΔCost < γ_{min} ∨ ceiling breached **then break**.\n"
        "9:     Target c* = argmin eff(c); reformulate q_{t+1} with dynamic k_{t+1}; expand P_{t+1}.\n"
        "10: **if** Sₜ.ev_suff > 0 ∧ uncertainty remains **then** run Conditional SC (`T=0.7`, 1..5 samples).\n"
        "11: **return** Aₜ **if** Sₜ.conf(A) ≥ θ_{abs} ∧ Sₜ.contradiction_risk < θ_{contra} **else** `'unknown'`."
    )
    add_formatted_runs(p1, algo_lines, font_pt=7.9)


def add_caption(doc, label: str, text: str, is_table=True):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    if is_table:
        pf.space_before = Pt(4.5)
        pf.space_after = Pt(1.8)
        pf.keep_with_next = True
    else:
        pf.space_before = Pt(1.5)
        pf.space_after = Pt(4.2)
    pf.line_spacing = 1.03
    add_formatted_runs(p, f"**{label}** {text}", font_pt=8.4)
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
        set_cell_margins(cell, top=25, bottom=25, left=30, right=30)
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
            set_cell_margins(cell, top=20, bottom=20, left=30, right=30)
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
# Load Exact Ground-Truth Phase 9 Statistics
# ---------------------------------------------------------------------------
def gather_phase9_metrics():
    datasets = ["hotpotqa", "2wikimultihopqa", "musique"]
    retrievers = ["bm25", "minilm", "bge"]

    summaries = {}
    records = {}
    for ds in datasets:
        for ret in retrievers:
            for sys_name in ["ircot_controlled", "erag_adaptive"]:
                cdir = EXP_DIR / ds / "test" / sys_name / ret
                with open(cdir / "metrics_summary.json", "r", encoding="utf-8") as f:
                    summaries[(ds, ret, sys_name)] = json.load(f)
                with open(cdir / "predictions.jsonl", "r", encoding="utf-8") as f:
                    records[(ds, ret, sys_name)] = [json.loads(l) for l in f if l.strip()]

    sig_rows = []
    rng = np.random.RandomState(13)
    for ds in datasets:
        for ret in retrievers:
            er = {r["question_id"]: r for r in records[(ds, ret, "erag_adaptive")]}
            ir = {r["question_id"]: r for r in records[(ds, ret, "ircot_controlled")]}
            qids = sorted(set(er.keys()) & set(ir.keys()))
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

            sig_rows.append({
                "ds": ds, "ret": ret,
                "em_e": float(np.mean(em_e)), "em_i": float(np.mean(em_i)),
                "dem": dem, "dem_ci": (dem_l, dem_h), "wins": b, "losses": c, "p": pval,
                "df1": df1, "df1_ci": (df1_l, df1_h),
                "drc": drc, "drc_ci": (drc_l, drc_h),
            })

    return summaries, sig_rows


# ---------------------------------------------------------------------------
# Build Strict 6-Page Springer LNCS Manuscript
# ---------------------------------------------------------------------------
def build_docx():
    summaries, sig_rows = gather_phase9_metrics()

    doc = Document()

    # Standard Springer LNCS A4 geometry targeting EXACTLY 6 full pages
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.30)
    sec.bottom_margin = Cm(2.30)
    sec.left_margin = Cm(2.85)
    sec.right_margin = Cm(2.85)
    sec.header_distance = Cm(1.10)
    sec.footer_distance = Cm(1.10)
    sec.different_first_page_header_footer = True

    # Running Header on pages 2-6 (printable width = 21.0 - 5.7 = 15.3 cm)
    hdr = sec.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r_h = hdr.add_run("S. S. Kar et al.: Adaptive Epistemic RAG under Strict Evidence Sufficiency\t")
    r_h.font.name = "Times New Roman"
    r_h.font.size = Pt(8.5)
    r_h.font.color.rgb = RGBColor(0x44, 0x44, 0x44)
    hdr.paragraph_format.tab_stops.add_tab_stop(Cm(15.3), WD_ALIGN_PARAGRAPH.RIGHT)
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

    # ---- TITLE & REQUESTED AUTHOR BLOCK ----
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(2)
    p_title.paragraph_format.space_after = Pt(6)
    p_title.paragraph_format.line_spacing = 1.10
    rt = p_title.add_run("Adaptive Epistemic Retrieval-Augmented Generation: Dynamic Multi-Hop Reasoning and Calibration under Strict Evidence Sufficiency")
    rt.bold = True
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(13.6)

    p_auth = doc.add_paragraph()
    p_auth.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_auth.paragraph_format.space_after = Pt(2.0)
    ra = p_auth.add_run("Soumya Swarup Kar  •  Saumojit Santra  •  Temburu Akhil  •  Adapakala Manoj")
    ra.bold = True
    ra.font.name = "Times New Roman"
    ra.font.size = Pt(10.0)

    p_aff = doc.add_paragraph()
    p_aff.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_aff.paragraph_format.space_after = Pt(7.0)
    p_aff.paragraph_format.line_spacing = 1.08
    raff = p_aff.add_run("Department of Computer Science & Engineering - AI & AIML\nGITA Autonomous College, Bhubaneswar, Odisha, India")
    raff.font.name = "Times New Roman"
    raff.font.size = Pt(8.8)

    # ---- ABSTRACT & KEYWORDS ----
    p_abs = doc.add_paragraph()
    p_abs.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_abs.paragraph_format.left_indent = Cm(0.75)
    p_abs.paragraph_format.right_indent = Cm(0.75)
    p_abs.paragraph_format.space_after = Pt(3.0)
    p_abs.paragraph_format.line_spacing = 1.06
    add_formatted_runs(
        p_abs,
        "**Abstract.** Iterative retrieval-augmented generation (RAG) systems typically execute fixed retrieval–reasoning loops "
        "or rely on uncalibrated model heuristics to stop generation. Consequently, they suffer either premature termination on "
        "incomplete evidence chains or superfluous querying that inflates API cost and distractor noise. We propose **Adaptive "
        "Epistemic RAG (E-RAG Adaptive)**, formalizing multi-hop question answering as dynamic reasoning over a verified epistemic "
        "dependency Directed Acyclic Graph (DAG). E-RAG decomposes drafts into integrity-guarded atomic subclaims, verifies support "
        "and contradiction via dual-granularity cross-encoder Natural Language Inference (NLI) with sentence-local negation scoping, "
        "and propagates belief through weakest-link t-norms. Eliminating mandatory multi-sample loops, E-RAG unifies evidence-first "
        "Hop-0 early exits, conditional self-consistency, and marginal-utility budgeting under centralized emergency safety ceilings. "
        "Evaluated under a strict 46-file SHA-256 freeze against an audited, token-remediated IRCoT-Controlled comparator across "
        "HotpotQA, 2WikiMultiHopQA, and MuSiQue with BM25Plus, MiniLM-L6-v2, and BGE-base-en-v1.5 (18 cells, N = 400 each; "
        "7,200 test evaluations), E-RAG delivers +8.5 to +26.3 percentage points higher Evidence Recall (all 95% CIs > 0), reduces "
        "Expected Calibration Error by 38%–55%, and achieves statistically significant Exact Match gains across all MuSiQue retrievers "
        "(p = 0.0020–0.0174), HotpotQA dense retrievers (p = 0.0060–0.0231), and 2WikiMultiHopQA BM25Plus (p = 0.0007).",
        font_pt=8.8
    )

    p_kw = doc.add_paragraph()
    p_kw.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_kw.paragraph_format.left_indent = Cm(0.75)
    p_kw.paragraph_format.right_indent = Cm(0.75)
    p_kw.paragraph_format.space_after = Pt(6.0)
    add_formatted_runs(
        p_kw,
        "**Keywords:** Multi-Hop QA · Retrieval-Augmented Generation · Epistemic Calibration · NLI Verification · Adaptive Budgeting · Selective Prediction.",
        font_pt=8.7
    )

    # =========================================================================
    # 1 INTRODUCTION & 2 RELATED WORK
    # =========================================================================
    add_h1(doc, "1", "Introduction")
    add_body_p(
        doc,
        "Retrieval-Augmented Generation (RAG) grounds Large Language Models (LLMs) in external factual corpora, mitigating parametric "
        "hallucinations on knowledge-intensive tasks [1, 2]. However, single-shot retrieval frequently fails on multi-hop questions "
        "whose intermediate bridge entities remain unknown until partial reasoning occurs [3, 4]. Iterative frameworks such as IRCoT [5] "
        "alternate Chain-of-Thought (CoT) reasoning steps with search queries, yet systematic architectural audits of baseline pipelines "
        "uncovered three critical defects: **(1) Static Over-Allocation & Silent Truncation:** Fixed hop schedules and mandatory k ≥ 2 "
        "self-consistency (SC) waste API calls on simple lookups while injecting distractors. Conversely, reasoning models under tight token "
        "caps silently truncate—our baseline audit (**Finding F-07**) revealed `max_tokens=256` exhausted `gpt-oss-20b` internal reasoning "
        "budgets on 4.0% of queries, emitting empty outputs at Step 1. **(2) Ungrounded Intermediate Chains:** CoT prose assumes unverified "
        "premises, allowing early errors to cascade. **(3) Severe Epistemic Miscalibration:** Standard readers output uniform confidence "
        "regardless of factual support or contradiction, preventing reliable selective abstention. **E-RAG Adaptive** resolves these issues via:",
        indent=False
    )
    add_bullet_p(doc, "Epistemic Dependency DAG & Integrity Guards: ", "Decomposes candidate reasoning into acyclic atomic/bridge subclaims with programmatic anti-swap, anti-negation, `'Answer:'` meta-claim stripping, and universal ancestor linking.")
    add_bullet_p(doc, "Dual-Granularity NLI Verification: ", "Cures DeBERTa-v3 attention dilution via neutral-only single-sentence entailment rescue while restricting explicit negation matching strictly to entity-matched sentences.")
    add_bullet_p(doc, "Marginal-Utility Adaptive Budgeting: ", "Decouples top-k, retrieval operations, hops, and conditional SC—enabling 1-completion Hop-0 fast exits while tracking 12 telemetry metrics under centralized safety ceilings.")
    add_bullet_p(doc, "Preregistered Frozen Evaluation: ", "Benchmarks 7,200 Test-400 queries across 3 datasets × 3 retrievers under a 46-file SHA-256 freeze, reporting McNemar tests, 10,000-sample bootstrap CIs, selective risk-coverage, and Pareto frontiers.")

    add_h1(doc, "2", "Related Work")
    add_body_p(
        doc,
        "Multi-hop QA datasets—HotpotQA [3], 2WikiMultiHopQA [6], and MuSiQue [7]—evaluate bridge chaining and structural comparison over "
        "distractor corpora. Upfront decomposition [8, 9] factorizes queries statically, while IRCoT [5] interleaves CoT steps with retrieval. "
        "Recent adaptive methods such as FLARE [10] monitor token log-probabilities and Self-RAG [11] fine-tunes reflection tokens; unlike "
        "these, E-RAG operates model-agnostically over black-box completion APIs without token logprobs using an external cross-encoder NLI "
        "verifier [19]. Whereas FActScore [12] and RARR [13] verify finished generations post-hoc and unweighted SC [16] ignores passage "
        "entailment, E-RAG integrates live weakest-link DAG verification into budget optimization for calibrated selective QA [14, 15].",
        indent=False
    )

    # =========================================================================
    # 3 METHODOLOGY: E-RAG ADAPTIVE ARCHITECTURE
    # =========================================================================
    add_h1(doc, "3", "Methodology: E-RAG Adaptive Architecture")
    add_body_p(
        doc,
        "Figure 1 depicts our four-stage E-RAG Adaptive architecture with its embedded Epistemic Dependency DAG, and Algorithm 1 formalizes the execution loop.",
        indent=False
    )

    p_fig1 = doc.add_paragraph()
    p_fig1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_fig1.paragraph_format.space_before = Pt(2.0)
    p_fig1.paragraph_format.space_after = Pt(1.5)
    p_fig1.add_run().add_picture(str(FIG_DIR / "fig1_architecture.png"), width=Cm(15.5))
    add_caption(
        doc, "Fig. 1.",
        "Four-stage E-RAG Adaptive architecture illustrating structural query profiling, dynamic gap retrieval, dual-granularity NLI, "
        "weakest-link Epistemic Dependency DAG, conditional SC feedback, and marginal-utility gating.",
        is_table=False
    )

    add_h2(doc, "3.1", "Query Profiling, Decoupled Retrieval & Epistemic DAG Integrity")
    add_body_p(
        doc,
        "`QueryAnalyzer` profiles each question without LLM calls across topology (`direct`, `comparison`, `bridge`, `compositional`), "
        "entities, and bridge risk, strictly decoupling `top_k` (k ∈ {1,2,3,4}), `retrieval_ops`, and `reasoning_hops` (eliminating "
        "mandatory ≥2-doc or ≥2-round constraints). Given pool P₀ and greedy draft A₀ (`T=0.0`), `ClaimDecomposer` bypasses LLM decomposition "
        "on crisp 1-hop lookups and extracts DAG C = {c₀,...,c_{n-1}} enforced acyclic via Kahn's topological sort on complex queries. "
        "Three integrity guards eliminate decomposition hazards identified in dev logs: **(i)** position-invariant `'Answer:'` meta-claim "
        "stripping, **(ii)** rejecting bare fragments (<4 words), unintended negative claims (`X is not...`), and silent draft-entity swaps, "
        "and **(iii)** universal ancestor linking plus terminal punctuation normalization (preventing DeBERTa-v3 entailment drops from 0.990 to 0.402).",
        indent=False
    )

    add_h2(doc, "3.2", "Dual-Granularity NLI Verification & Weakest-Link Belief Propagation")
    add_body_p(
        doc,
        "`cross-encoder/nli-deberta-v3-base` evaluates sliding two-sentence windows w₂ = (sₜ, s_{t+1}) (batch=16 CPU). To fix cross-encoder "
        "attention dilution—where adjacent prose drops entailment p_{ent}^{(2)} from >0.99 to <0.40—**Dual-Granularity Rescue** evaluates "
        "constituent single sentences whenever w₂ scores neutral (p_{ent}^{(2)} < θ_s ∧ p_{con}^{(2)} < θ_c), updating p_{ent} = max(p_{ent}^{(2)}, "
        "max_s p_{ent}^{(1)}) while preserving window contradiction p_{con}^{(2)}. In `verification_mode='safe'`, `(claim, passage)` pairs "
        "cache to disk without skipping critical claims, while explicit negations (`EXPLICIT_NEG_PATTERN`) scope strictly to entity-matched "
        "sentences (preserving numeric tokens like `10` in `10 Hudson Yards`). From neutral prior c₀ = 0.50 (`logit=0.0`), beliefs propagate via:",
        indent=False
    )
    add_equation(doc, "zᵢ = clip( logit(c₀) + w_s·∑_{(e,i)∈SUP} p_{ent}(e,i) − w_c·∑_{(e,i)∈CON} p_{con}(e,i),  −C,  +C )", "1")
    add_equation(doc, "conf(cᵢ) = σ(zᵢ),     eff(cᵢ) = min( conf(cᵢ), min_{p∈Parents(cᵢ)} eff(p) ),     conf(A) = min_{c∈Critical} eff(c)", "2")
    add_body_p(
        doc,
        "Confidence `conf(A)` is strictly bounded by the weakest critical premise (`is_calibrated=False` heuristic belief) alongside six explicit "
        "variables: `claim_confidence`, `answer_confidence`, `evidence_sufficiency` (0.0 on empty graphs), `dependency_completeness`, `contradiction_risk`, and `unresolved_requirements`.",
        indent=False
    )

    add_h2(doc, "3.3", "Marginal-Utility Stopping, Conditional SC & Safety Ceilings")
    add_body_p(
        doc,
        "E-RAG removes mandatory `2 ≤ k ≤ 5` resampling: the `T=0.0` draft is accounted separately as a deterministic candidate, enabling "
        "**1-completion Hop-0 exits** (`sc=0`). Stochastic SC (`T=0.7`) triggers only when support > 0 yet uncertainty remains (skipped on vetoed "
        "or zero-support states). `AdaptiveBudgetManager` tracks 12 metrics and halts expansion whenever ΔU = E[Δconf]/ΔCost < γ_{min} or ceilings trigger (Table 1).",
        indent=False
    )
    add_algorithm_box(doc)

    add_caption(doc, "Table 1.", "Frozen configuration & centralized ceilings (`configs/adaptive.yaml`, 46-file Phase 8 SHA-256 freeze).")
    t1_headers = ["Subsystem", "Frozen Parameters", "Values / Bounds & Functional Role"]
    t1_rows = [
        ["LLM & Verifier", "model / effort / NLI / win / θ_{s,c}", "gpt-oss-20b / low / deberta-v3-base / win-2 (+win-1) / 0.50"],
        ["Epistemic Gates", "w_s, w_c, clip / θ_{fast,gap,abs,con}", "1.8, 2.5, 6.0 / 0.80, 0.60, 0.40, 0.80 (Hop-0, gap, abstain, veto)"],
        ["Utility & Ceilings", "γ_{min} / calls, tok, hops, pool, ret, nli, sc, wall", "0.15 (gain ≥0.03) / 12, 16384, 4, 15, 6, 40, 5, 45.0s"],
        ["IRCoT-Controlled", "k / steps / step_tok / T / pool_cap", "3 / 4 / 768 (retry 1024, F-07 fix) / T=0.0 / 12; shared reader"],
    ]
    add_springer_table(doc, t1_headers, t1_rows, col_widths_cm=[2.5, 4.9, 7.9], align_cols=[WD_ALIGN_PARAGRAPH.LEFT]*3, font_pt=7.2)

    # =========================================================================
    # 4 EXPERIMENTAL SETUP & PRE-FREEZE DIAGNOSTICS
    # =========================================================================
    add_h1(doc, "4", "Experimental Setup and Pre-Freeze Diagnostics")
    add_body_p(
        doc,
        "**Datasets, Controlled Parity & Freeze (Table 2).** Both systems query identical distractor corpora with gold labels and flags "
        "stripped across `BM25Plus` [17], `all-MiniLM-L6-v2` (384-d), and `BGE-base-en-v1.5` (768-d) [18] sequentially on CPU (Intel i5-1035G1, "
        "8 GB RAM; RSS ≤ 2.06 GB). MuSiQue title collisions (1,293/2,417 examples) are resolved via unique `(passage_id, paragraph_idx)` keys. "
        "`IRCoT-Controlled` fixes legacy `F-07` truncation (`step_max_tokens=768`), `BM25Plus` mislabeling, and hardcoded `1.0` abstention "
        "confidences (which previously forced `AUROC=0.500`). Prior to Phase 9, Phase 8 sealed 46 core files via SHA-256 digests; all 196 unit "
        "tests passed 100%.",
        indent=False
    )

    add_caption(doc, "Table 2.", "Stratified holdout splits (seed=13) and Phase 7 isolated HotpotQA BGE dev ablation & error taxonomy (`N=30`/`120`).")
    t2_headers = ["Dataset (Dev/Test)", "Test-400 Subtype Breakdown", "Dev Ablation / Audit Stage", "EM / F1", "EvRec / Cov", "ECE / Cost/1k"]
    t2_rows = [
        ["HotpotQA (100/400)", "Bridge=320 (80%), Comp.=80 (20%)*", "v7 Baseline (N=30 BGE)", "0.467 / 0.585", "0.883 / 0.70", "0.141 / $0.487"],
        ["2WikiQA (100/400)", "Comp=167, Cmp=97, BrCmp=88, Inf=48", "+ Exp A (`.` + meta strip)", "0.500 / 0.640", "0.883 / 0.77", "0.204 / $0.480"],
        ["MuSiQue (100/400)", "2-hop=207, 3-hop=126, 4-hop=67", "+ Exp B (win-1 NLI rescue)", "**0.567 / 0.690**", "0.883 / 0.80", "0.189 / $0.467"],
        ["64 Dev Non-EM Cases", "35.9% format/U+2011; 28.1% over-abs.", "+ Exp C (Neg+Coh. Frozen)", "**0.567 / 0.690**", "0.883 / **0.83**", "0.194 / **$0.445**"],
        ["18 Over-Abstentions", "13/18 resolved; 2/2 false-prem vetoes kept", "IRCoT-Controlled (Dev)", "0.633 / 0.741", "0.817 / 0.90", "0.267 / $0.318"],
    ]
    add_springer_table(doc, t2_headers, t2_rows, col_widths_cm=[2.6, 4.4, 2.65, 1.80, 1.80, 2.05],
                       bold_rows={3}, group_breaks={2}, font_pt=7.0)
    add_body_p(
        doc,
        "*Prior-Development Disclosure: HotpotQA Test-400 served as an established continuity baseline; 2WikiMultiHopQA and MuSiQue Test-400 splits remained strictly unseen prior to Phase 9 execution.",
        indent=False, space_after=2.0, font_pt=8.2, base_italic=True
    )
    add_body_p(
        doc,
        "**Pre-Freeze Diagnostics:** Auditing 120 dev queries (`v7`) proved E-RAG's pre-verification `draft_answer` EM (`0.533–0.667`) matched "
        "IRCoT, isolating EM loss to strict format/Unicode `U+2011` mismatches (23/64 = 35.9%) and NLI over-abstention (18/64 = 28.1%). "
        "Isolated mechanisms `Exp A+B+C` (Table 2, right) lifted HotpotQA BGE EM `+10.0` pts (`0.467 → 0.567`) and 2Wiki BGE `+26.7` pts "
        "(`0.333 → 0.600`), resolved 13/18 over-abstentions without weakening false-presupposition vetoes, retrieved missing gold titles in "
        "28.0%–51.7% of multi-hop rounds, and pruned wasted SC calls by **47.2%** (`36 → 19`).",
        space_before=1.8
    )

    # =========================================================================
    # 5 EMPIRICAL RESULTS & STATISTICAL EVALUATION (PHASE 9)
    # =========================================================================
    add_h1(doc, "5", "Empirical Results and Statistical Evaluation (Phase 9)")
    add_body_p(
        doc,
        "**Primary 18-Cell Matrix (Table 3, Fig. 2).** Across all 7,200 frozen Test-400 evaluations (0 errors in 17 cells; 1 API/parse fallback in "
        "MuSiQue IRCoT BGE), E-RAG beats IRCoT on Exact Match in **8 of 9 configurations** (+4.0 to +8.75 pts) and improves Token F1 in **9 of 9 "
        "cells** (+1.59 to +10.28 pts). Crucially, E-RAG delivers **+8.5 to +26.3 pts higher Evidence Recall**, **+15.5 to +44.3 pts higher "
        "All-Gold Recall**, and **38%–55% lower Expected Calibration Error** across every dataset and retriever.",
        indent=False
    )

    add_caption(doc, "Table 3.", "Complete 18-cell Test-400 results and compute telemetry (N = 400 per cell). Bold marks superior system per pair.")
    t3_headers = ["Dataset", "Ret.", "Sys.", "EM", "F1", "EvRec", "AllGold", "Cov.", "SelEM", "ECE", "AUROC", "Calls", "NLI", "Cost/1k", "Lat(s)"]
    t3_rows = []
    t3_bold, t3_breaks = set(), set()
    ds_map = {"hotpotqa": "HotpotQA", "2wikimultihopqa": "2WikiQA", "musique": "MuSiQue"}
    ret_map = {"bm25": "BM25+", "minilm": "Mini", "bge": "BGE"}
    ir_idx = 0
    for ds in ["hotpotqa", "2wikimultihopqa", "musique"]:
        for ret in ["bm25", "minilm", "bge"]:
            ir = summaries[(ds, ret, "ircot_controlled")]
            er = summaries[(ds, ret, "erag_adaptive")]
            def fmt(v_ir, v_er, hi=True, d=3):
                si, se = f"{v_ir:.{d}f}", f"{v_er:.{d}f}"
                if (hi and v_ir > v_er + 1e-9) or (not hi and v_ir < v_er - 1e-9): si = f"**{si}**"
                elif (hi and v_er > v_ir + 1e-9) or (not hi and v_er < v_ir - 1e-9): se = f"**{se}**"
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
                       col_widths_cm=[1.30, 0.78, 0.88, 0.98, 0.98, 0.90, 0.92, 0.74, 0.90, 0.90, 0.90, 0.82, 0.76, 1.00, 0.88],
                       bold_rows=t3_bold, group_breaks=t3_breaks, font_pt=6.7, keep_all_together=False)

    p_fig2 = doc.add_paragraph()
    p_fig2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_fig2.paragraph_format.space_before = Pt(2.5)
    p_fig2.paragraph_format.space_after = Pt(1.2)
    p_fig2.add_run().add_picture(str(FIG_DIR / "fig2_benchmark_comparison.png"), width=Cm(15.2))
    add_caption(doc, "Fig. 2.", "Test-400 comparative results across 9 cells: (a) Exact Match, (b) Evidence Recall, and (c) 10-bin ECE (lower is better).", is_table=False)

    add_body_p(
        doc,
        "**Statistical Significance & Subtype Breakdown (Tables 4–5).** Paired exact McNemar tests [20] and 10,000-sample bootstrap CIs confirm "
        "statistically significant EM gains in **6 of 9 configurations**: HotpotQA MiniLM (`p=0.0060`), HotpotQA BGE (`p=0.0231`), 2WikiQA "
        "BM25+ (`p=0.0007`, 68 vs 33 wins), and all three MuSiQue retrievers (`p=0.0020–0.0174`), while Evidence Recall CIs strictly exclude zero "
        "in **9/9 cells**. Subtype analysis (Table 5) highlights targeted wins on HotpotQA `bridge` (+6.0 pts BGE), 2WikiQA `bridge_comparison` "
        "(+11.3 pts BGE; +19.3 pts BM25+), and MuSiQue `2-hop` (+6.7 pts) / `4-hop` (+5.9 pts, rescuing `4hop2`/`4hop3` from 0.000 IRCoT EM to "
        "0.286/0.125). Figure 3(c) proves query-conditioned adaptivity: 51.2% of HotpotQA BGE queries exit at Hop 0 (`0.620 EM`) vs. 60.7% "
        "of 2WikiQA and 51.5% of MuSiQue expanding to Hop 2+, while conditional SC runs on only 4.8%–22.2% of queries.",
        indent=False
    )

    add_caption(doc, "Table 4.", "Paired McNemar tests, 10k bootstrap 95% CIs (E-RAG − IRCoT), matched-coverage @ IRCoT Cov, and Brier reduction (N=400).")
    t4_headers = ["Dataset / Ret.", "Δ EM [95% CI]", "Wins", "McNemar p", "Δ EvRec [95% CI]", "IR SelEM", "ER@IR-Cov", "Draft->Final EM", "IR->ER Brier"]
    t4_rows = []
    mc_lookup = {
        ("hotpotqa","bm25"): ("0.549","0.542","0.515->0.463"), ("hotpotqa","minilm"): ("0.520","**0.558**","0.523->0.475"), ("hotpotqa","bge"): ("0.558","**0.585**","0.550->0.513"),
        ("2wikimultihopqa","bm25"): ("0.618","**0.627**","0.520->0.415"), ("2wikimultihopqa","minilm"): ("**0.667**","0.644","0.563->0.418"), ("2wikimultihopqa","bge"): ("**0.676**","0.632","0.573->0.420"),
        ("musique","bm25"): ("0.361","**0.478**","0.315->0.255"), ("musique","minilm"): ("0.339","**0.481**","0.325->0.273"), ("musique","bge"): ("0.397","**0.494**","0.365->0.300"),
    }
    for s in sig_rows:
        ds, ret = s["ds"], s["ret"]
        ir, er = summaries[(ds, ret, "ircot_controlled")], summaries[(ds, ret, "erag_adaptive")]
        ptxt = f"**{s['p']:.4f}**" if s["p"] < 0.05 else f"{s['p']:.4f}"
        irse, erco, drf = mc_lookup[(ds, ret)]
        t4_rows.append([
            f"{ds_map[ds]} {ret_map[ret]}",
            f"{s['dem']:+.3f} [{s['dem_ci'][0]:+.3f},{s['dem_ci'][1]:+.3f}]",
            f"{s['wins']}/{s['losses']}", ptxt,
            f"**{s['drc']:+.3f}** [{s['drc_ci'][0]:+.2f},{s['drc_ci'][1]:+.2f}]",
            irse, erco, drf, f"{ir['brier_score']:.3f}->**{er['brier_score']:.3f}**"
        ])
    add_springer_table(doc, t4_headers, t4_rows,
                       col_widths_cm=[1.85, 2.38, 0.88, 1.22, 2.24, 1.12, 1.25, 1.76, 1.70],
                       group_breaks={2, 5}, font_pt=6.8)

    add_caption(doc, "Table 5.", "Question subtype Exact Match breakdown and adaptive Hop-0 / SC telemetry on Test-400 (BGE-base backbone).")
    t5_headers = ["Dataset", "Subtype (N)", "IRCoT EM", "E-RAG EM", "Δ EM", "Adaptive Execution Telemetry (BGE Test-400)"]
    t5_rows = [
        ["HotpotQA", "Bridge (320) / Comp. (80)", "0.456 / **0.512**", "**0.516** / 0.500", "+0.060 / -0.012", "51.2% Hop-0 exits (0.620 EM) | SC>0: 4.8% | Mean hops: 0.81"],
        ["2WikiQA", "BridgeComp (88) / Comp (97)", "0.398 / **0.722**", "**0.511** / 0.691", "+0.113 / -0.031", "27.0% Hop-0 (0.676 EM) | SC>0: 20.0% | Mean hops: 1.43"],
        ["2WikiQA", "Compositional (167) / Inf (48)", "**0.257 / 0.438**", "0.222 / 0.396", "-0.035 / -0.042", "52.2% Hop-2 | All-Gold Rec: **92.8%** vs IRCoT 55.3%"],
        ["MuSiQue", "2-Hop (207) / 3-Hop (126) / 4-Hop (67)", "0.329 / 0.190 / 0.090", "**0.396 / 0.222 / 0.149**", "+0.067 / +0.032 / +0.059", "24.5% Hop-0 (0.510 EM) | All-Gold: **62.0%** vs IRCoT 25.3%"],
    ]
    add_springer_table(doc, t5_headers, t5_rows, col_widths_cm=[1.42, 3.55, 1.80, 1.80, 1.60, 5.13], font_pt=6.9)

    p_fig3 = doc.add_paragraph()
    p_fig3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_fig3.paragraph_format.space_before = Pt(2.5)
    p_fig3.paragraph_format.space_after = Pt(1.2)
    p_fig3.add_run().add_picture(str(FIG_DIR / "fig3_dynamics_calibration_pareto.png"), width=Cm(15.2))
    add_caption(doc, "Fig. 3.", "(a) Selective EM vs. coverage (BGE), (b) Cost ($/1k) vs. EM Pareto transitions, and (c) Dynamic Hop-0..4 allocation.", is_table=False)

    add_body_p(
        doc,
        "**Calibration, Selective Accuracy & Pareto Efficiency.** At IRCoT's native coverage (`ER@IR-Cov`, Table 4), E-RAG beats IRCoT on HotpotQA "
        "dense retrievers and dominates MuSiQue (+9.7 to +14.2 pts EM). On MuSiQue, abstained drafts yield only 0.122–0.160 EM, proving effective "
        "hallucination suppression (`SelEM 0.478–0.506`), whereas 2WikiQA Draft EM hits 0.520–0.573 (+15–19 pts above IRCoT) before conservative "
        "abstention on implicit bridges (`44.2%` AbsDraftEM). API cost shifts modestly from $0.269–$0.353/1k (IRCoT) to $0.486–$0.757/1k "
        "(2.97–3.85 calls; $0.0009–$0.0030/correct answer; Fig. 3b), while local CPU DeBERTa NLI drives latency (7.3–20.5s vs 1.0–1.7s).",
        space_before=1.8
    )

    # =========================================================================
    # 6 DISCUSSION, LIMITATIONS & 7 CONCLUSION
    # =========================================================================
    add_h1(doc, "6", "Discussion, Limitations, and Reproducibility")
    add_body_p(
        doc,
        "**Answer Granularity & Verification Precision.** Strict HotpotQA Exact Match penalizes semantically faithful predictions differing "
        "in unit modifiers (`110 acres` vs `110`), full vs. surname forms (`Paul Thomas Mann` vs `Thomas Mann`), or Unicode non-breaking hyphens "
        "(`U+2011`). Preserving shared reader prompts ensures rigorous experimental parity with IRCoT-Controlled, and E-RAG's universal Token F1 "
        "gains (+1.59 to +10.28 pts across all 9 cells) confirm consistent factual superiority. Qualitative audits (Table 6) verify how dual-granularity "
        "rescue, punctuation normalization, and anti-swap guards eliminate false abstentions while retaining genuine false-presupposition contradiction vetoes.",
        indent=False
    )
    add_body_p(
        doc,
        "**Compositional Aliases, Confidence Saturation & CPU Latency.** On 2WikiQA BGE, 44.2% of abstained items possessed exact-match drafts whose "
        "implicit compositional bridges lacked verbatim lexical overlap (`Prince` vs `Prince Rogers Nelson`), highlighting lightweight entity-alias "
        "linking before NLI as a promising precision upgrade. Meanwhile, unweighted logit support summation compresses answered confidences into "
        "0.85–0.99 (lowering `Selective AUROC(EM)` to 0.435–0.559 despite strong Full AUROC 0.657–0.810 and 38%–55% ECE cuts); post-hoc isotonic "
        "calibration on non-additive min-max NLI features and GPU NLI batching directly resolve both calibration compression and CPU latency.",
    )
    add_body_p(
        doc,
        "**Reproducibility & Ethics Disclosure.** All 46 SHA-256 frozen artifacts (in `research/freeze/`), full 7,200 prediction traces "
        "(in `phase9_test_frozen/`), bootstrap scripts (`compute_final_statistics.py`), and 196 passing unit tests (`tests/`) are archived with "
        "zero post-freeze edits. HotpotQA Test-400 serves as a continuity baseline whereas 2WikiMultiHopQA and MuSiQue Test-400 are strictly unseen holdouts.",
    )

    add_caption(doc, "Table 6.", "Representative audited traces demonstrating E-RAG Adaptive's verification precision and contradiction safety.")
    t6_headers = ["Query ID (Slice)", "Draft / Gold Answer", "Epistemic Mechanism", "Observed Outcome & Quantitative Impact"]
    t6_rows = [
        ["5ae113de (HP BGE)", "`110 acres` / `110`", "Punctuation normalization", "Unpunctuated `c₀` (`p_ent=0.402`) -> punctuated (`0.990`); `F1=0.67`"],
        ["5add2dae (HP BGE)", "`W. R. Grace Bldg.`", "Dual-Granularity Win-1", "`10 Hudson Yards` win-2 dilution (`0.402`) -> win-1 (`0.992`); **EM=1.0**"],
        ["5adde99b (HP BGE)", "`45th Inf. Div.`", "Meta-claim wrapper strip", "Stripped `'Answer: ...'` prefix (`c₀ CON=0.995`) -> **EM=1.0**"],
        ["5abbd12b (HP dev)", "`Baltimore County`", "Anti-swap integrity guard", "Blocked mismatched claim naming `Anne Arundel Co.`"],
        ["5adffb46 (HP BM25)", "`unknown` (abstained)", "False-presupposition veto", "Refuted false premise on Harrison #1 UK chart; **faithfully abstained**"],
    ]
    add_springer_table(doc, t6_headers, t6_rows, col_widths_cm=[2.6, 2.7, 3.1, 6.9], align_cols=[WD_ALIGN_PARAGRAPH.LEFT]*4, font_pt=7.0)

    add_h1(doc, "7", "Conclusion")
    add_body_p(
        doc,
        "We introduced **E-RAG Adaptive**, uniting structural query profiling, integrity-guarded claim DAGs, dual-granularity NLI verification, "
        "and marginal-utility budgeting. Across 7,200 frozen Test-400 evaluations spanning HotpotQA, 2WikiMultiHopQA, and MuSiQue over BM25Plus, "
        "MiniLM, and BGE, E-RAG improves Evidence Recall by +8.5 to +26.3 percentage points, delivers statistically significant EM gains on MuSiQue "
        "and HotpotQA dense retrievers, and cuts Expected Calibration Error by 38%–55% under tight API cost and memory ceilings.",
        indent=False
    )

    # =========================================================================
    # REFERENCES
    # =========================================================================
    add_h1(doc, "", "References")
    refs = [
        "Lewis, P., et al.: Retrieval-augmented generation for knowledge-intensive NLP tasks. In: NeurIPS, vol. 33, pp. 9459–9474 (2020)",
        "Gao, Y., et al.: Retrieval-augmented generation for large language models: A survey. arXiv:2312.10997 (2023)",
        "Yang, Z., et al.: HotpotQA: A dataset for diverse, explainable multi-hop QA. In: EMNLP, pp. 2369–2380 (2018)",
        "Mavi, V., Jangra, A., Jatowt, A.: A survey on multi-hop question answering and generation. arXiv:2204.09140 (2022)",
        "Trivedi, H., et al.: Interleaving retrieval with chain-of-thought reasoning for multi-step questions. In: ACL, pp. 10014–10037 (2023)",
        "Ho, X., et al.: Constructing a multi-hop QA dataset for comprehensive evaluation of reasoning steps. In: COLING, pp. 6609–6625 (2020)",
        "Trivedi, H., et al.: MuSiQue: Multihop questions via single-hop question composition. TACL 10, 539–554 (2022)",
        "Min, S., et al.: Multi-hop reading comprehension through question decomposition and rescoring. In: ACL, pp. 6097–6109 (2019)",
        "Press, O., et al.: Measuring and narrowing the compositionality gap in language models. In: Findings of EMNLP, pp. 5687–5711 (2023)",
        "Jiang, Z., et al.: Active retrieval augmented generation (FLARE). In: EMNLP, pp. 7969–7992 (2023)",
        "Asai, A., et al.: Self-RAG: Learning to retrieve, generate, and critique through self-reflection. In: ICLR (2024)",
        "Min, S., et al.: FActScore: Fine-grained atomic evaluation of factual precision. In: EMNLP, pp. 12076–12100 (2023)",
        "Gao, L., et al.: RARR: Researching and revising what language models say. In: ACL, pp. 16477–16508 (2023)",
        "Kamath, A., Jia, R., Liang, P.: Selective question answering under domain shift. In: ACL, pp. 5684–5696 (2020)",
        "Guo, C., et al.: On calibration of modern neural networks. In: ICML, pp. 1321–1330 (2017)",
        "Wang, X., et al.: Self-consistency improves chain of thought reasoning in language models. In: ICLR (2023)",
        "Robertson, S., Zaragoza, H.: The probabilistic relevance framework: BM25 and beyond. FnTIR 3(4), 333–389 (2009)",
        "Xiao, S., et al.: C-Pack: Packaged resources to advance general Chinese embedding (BGE). In: SIGIR, pp. 641–649 (2024)",
        "He, P., Gao, J., Chen, W.: DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training. In: ICLR (2023)",
        "McNemar, Q.: Note on the sampling error of the difference between correlated proportions. Psychometrika 12(2), 153–157 (1947)",
    ]
    for idx, ref in enumerate(refs, 1):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pf = p.paragraph_format
        pf.left_indent = Cm(0.58)
        pf.first_line_indent = Cm(-0.58)
        pf.space_before = Pt(0)
        pf.space_after = Pt(1.2)
        pf.line_spacing = 1.03
        rn = p.add_run(f"{idx}.\t{ref}")
        rn.font.name = "Times New Roman"
        rn.font.size = Pt(8.3)

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    print(f"Saved 6-page candidate docx to {OUT_DOCX}")


if __name__ == "__main__":
    build_docx()
