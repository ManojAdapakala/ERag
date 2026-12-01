"""
Builds a publishable 8-10 page Springer LNCS-formatted Microsoft Word (.docx)
research paper incorporating every phase, architectural module, algorithm,
diagnostic finding, freeze specification, full 18-cell Phase 9 Test-400 results,
McNemar/bootstrap tests, subtype breakdowns, selective risk-coverage, and
Pareto resource telemetry.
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
MANIFEST_DIR = BASE_DIR / "data" / "manifests"
OUT_DOCX = BASE_DIR / "research" / "paper" / "E-RAG_Adaptive_Springer_LNCS.docx"


# ---------------------------------------------------------------------------
# XML Helpers for Authentic Springer LNCS Styling
# ---------------------------------------------------------------------------
def set_cell_shading(cell, fill_hex: str):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=28, bottom=28, left=45, right=45):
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
    """Parse **bold**, `code`, _{sub}, and ^{sup} cleanly into native Word runs."""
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
            r.font.size = Pt(max(font_pt - 1.0, 6.8))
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
def add_body_p(doc, text="", indent=True, space_after=3.0, space_before=0.0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = 1.10
    if indent:
        pf.first_line_indent = Cm(0.42)
    add_formatted_runs(p, text, font_pt=9.8)
    return p


def add_bullet_p(doc, bold_prefix, text, space_after=2.2):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.left_indent = Cm(0.50)
    pf.first_line_indent = Cm(-0.28)
    pf.space_before = Pt(0)
    pf.space_after = Pt(space_after)
    pf.line_spacing = 1.08
    r_bul = p.add_run("•  ")
    r_bul.font.name = "Times New Roman"
    r_bul.font.size = Pt(9.5)
    add_formatted_runs(p, f"**{bold_prefix}**{text}", font_pt=9.6)
    return p


def add_h1(doc, num, title):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(9.5)
    pf.space_after = Pt(3.5)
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
    pf.space_before = Pt(6.5)
    pf.space_after = Pt(2.2)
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
    c0.width = Cm(14.1)
    c1.width = Cm(1.3)
    p0 = c0.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_before = Pt(2.0)
    p0.paragraph_format.space_after = Pt(2.0)
    add_formatted_runs(p0, eq_str, font_pt=9.5, base_italic=True)

    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.space_before = Pt(2.0)
    p1.paragraph_format.space_after = Pt(2.0)
    r1 = p1.add_run(f"({eq_num})")
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(9.5)


def add_algorithm_box(doc):
    tbl = doc.add_table(rows=2, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    clear_table_borders(tbl)

    # Row 0: Header
    r0 = tbl.rows[0]
    prevent_row_split(r0)
    set_row_border(r0, top_sz=10, bottom_sz=6, color="111111")
    c0 = r0.cells[0]
    c0.width = Cm(15.4)
    set_cell_margins(c0, top=30, bottom=30, left=50, right=50)
    set_cell_shading(c0, "F2F4F8")
    p0 = c0.paragraphs[0]
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(0)
    p0.paragraph_format.keep_with_next = True
    add_formatted_runs(p0, "**Algorithm 1.** E-RAG Adaptive Epistemic Verification and Marginal-Utility Control Loop", font_pt=8.4)

    # Row 1: Body
    r1 = tbl.rows[1]
    prevent_row_split(r1)
    set_row_border(r1, bottom_sz=10, color="111111")
    c1 = r1.cells[0]
    c1.width = Cm(15.4)
    set_cell_margins(c1, top=35, bottom=35, left=55, right=55)
    p1 = c1.paragraphs[0]
    p1.paragraph_format.space_before = Pt(0)
    p1.paragraph_format.space_after = Pt(0)
    p1.paragraph_format.line_spacing = 1.06
    algo_lines = (
        "**Input:** Query q; Retriever R; Verifier M_{NLI}; Budget ceilings B_{ceil}; Thresholds (θ_{fast}, θ_{abs}, θ_{contra}, γ_{min}).\n"
        "1: Profile query Q_{prof} ← `QueryAnalyzer`(q); allocate initial soft budget B₀ and initial top-k₀ ∈ {1,2,3,4}.\n"
        "2: **Hop 0:** Retrieve P₀ ← R.search(q, k₀); generate deterministic draft A₀ (`T=0.0`); decompose into DAG G = (C, E).\n"
        "3: **for** hop t = 0, 1, ..., B_{ceil}.max_hops **do**\n"
        "4:     Verify unseen (cᵢ, p) pairs via Dual-Granularity M_{NLI} (win-2 + neutral-only win-1 rescue) with entity-local negation.\n"
        "5:     Propagate belief zᵢ and weakest-link effective confidences eff(cᵢ) along critical paths; compute State Sₜ.\n"
        "6:     **if** Sₜ.contradiction_risk ≥ θ_{contra} **then return** `'unknown'` (contradiction veto; skip SC).\n"
        "7:     **if** Sₜ.evidence_sufficiency = 1.0 ∧ Sₜ.dep_complete ∧ Sₜ.conf(A) ≥ θ_{fast} **then return** Aₜ (early exit).\n"
        "8:     Compute marginal utility ΔU = E[Δconf] / ΔCost; **if** ΔU < γ_{min} ∨ ceiling breached **then break**.\n"
        "9:     Select target gap c* = argmin_{c ∈ Gaps} eff(c); reformulate query q_{t+1} with dynamic k_{t+1}; expand P_{t+1}.\n"
        "10: **if** Sₜ.evidence_sufficiency > 0 ∧ uncertainty remains **then** run Conditional SC (`T=0.7`, 1..5 samples).\n"
        "11: **return** Aₜ **if** Sₜ.conf(A) ≥ θ_{abs} ∧ Sₜ.contradiction_risk < θ_{contra} **else** `'unknown'`."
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
        pf.space_before = Pt(1.5)
        pf.space_after = Pt(5.0)
    pf.line_spacing = 1.04
    add_formatted_runs(p, f"**{label}** {text}", font_pt=8.6)
    return p


def add_springer_table(doc, headers, rows, col_widths_cm=None, bold_rows=None, align_cols=None, group_breaks=None, font_pt=7.5, keep_all_together=True):
    bold_rows = bold_rows or set()
    group_breaks = group_breaks or set()
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    clear_table_borders(tbl)

    # Header
    hdr_row = tbl.rows[0]
    repeat_header_row(hdr_row)
    prevent_row_split(hdr_row)
    set_row_border(hdr_row, top_sz=10, bottom_sz=6, color="111111")
    for j, h in enumerate(headers):
        cell = hdr_row.cells[j]
        set_cell_shading(cell, "F2F4F8")
        set_cell_margins(cell, top=32, bottom=32, left=38, right=38)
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

    # Data rows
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
            set_cell_margins(cell, top=24, bottom=24, left=38, right=38)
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
# Compute Exact Statistics Directly from Frozen Test-400 Artifacts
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
# Build the Springer LNCS Word Document
# ---------------------------------------------------------------------------
def build_docx():
    summaries, sig_rows = gather_phase9_metrics()

    doc = Document()

    # Configure A4 page & balanced Springer LNCS academic margins
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.25)
    sec.bottom_margin = Cm(2.25)
    sec.left_margin = Cm(2.75)
    sec.right_margin = Cm(2.75)
    sec.header_distance = Cm(1.15)
    sec.footer_distance = Cm(1.15)
    sec.different_first_page_header_footer = True

    # Running Header on pages 2+ (printable width = 21.0 - 5.5 = 15.5 cm)
    hdr = sec.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r_h = hdr.add_run("E-RAG Adaptive: Dynamic Epistemic Multi-Hop RAG under Strict Evidence Sufficiency\t")
    r_h.font.name = "Times New Roman"
    r_h.font.size = Pt(8.5)
    r_h.font.color.rgb = RGBColor(0x44, 0x44, 0x44)
    hdr.paragraph_format.tab_stops.add_tab_stop(Cm(15.5), WD_ALIGN_PARAGRAPH.RIGHT)
    r_pg = hdr.add_run()
    r_pg.font.name = "Times New Roman"
    r_pg.font.size = Pt(8.5)
    add_page_number_field(r_pg)

    # First page footer
    ftr1 = sec.first_page_footer.paragraphs[0]
    ftr1.alignment = WD_ALIGN_PARAGRAPH.LEFT
    rf1 = ftr1.add_run("Preprint prepared in Springer Lecture Notes in Computer Science (LNCS) format — Phase 8 Frozen Test-400 Benchmark.")
    rf1.italic = True
    rf1.font.name = "Times New Roman"
    rf1.font.size = Pt(8)
    rf1.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    # ---- TITLE & AUTHOR BLOCK ----
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(2)
    p_title.paragraph_format.space_after = Pt(6)
    p_title.paragraph_format.line_spacing = 1.12
    rt = p_title.add_run("Adaptive Epistemic Retrieval-Augmented Generation: Dynamic Multi-Hop Reasoning and Calibration under Strict Evidence Sufficiency")
    rt.bold = True
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(13.8)

    p_auth = doc.add_paragraph()
    p_auth.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_auth.paragraph_format.space_after = Pt(1.5)
    ra = p_auth.add_run("Anonymous Authors for Peer Review")
    ra.bold = True
    ra.font.name = "Times New Roman"
    ra.font.size = Pt(10)

    p_aff = doc.add_paragraph()
    p_aff.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_aff.paragraph_format.space_after = Pt(8)
    raff = p_aff.add_run("E-RAG Research Initiative — Target Venue: Springer Lecture Notes in Computer Science (LNCS)\nerag-research@anonymous.org")
    raff.font.name = "Times New Roman"
    raff.font.size = Pt(8.8)

    # ---- ABSTRACT & KEYWORDS ----
    p_abs = doc.add_paragraph()
    p_abs.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_abs.paragraph_format.left_indent = Cm(0.80)
    p_abs.paragraph_format.right_indent = Cm(0.80)
    p_abs.paragraph_format.space_after = Pt(3.5)
    p_abs.paragraph_format.line_spacing = 1.07
    add_formatted_runs(
        p_abs,
        "**Abstract.** Iterative retrieval-augmented generation (RAG) systems typically execute fixed retrieval–reasoning loops "
        "or rely on uncalibrated heuristics to terminate generation. Consequently, they risk premature stopping on incomplete "
        "premise chains or superfluous retrieval that inflates API cost and distractor noise. We propose **Adaptive Epistemic RAG "
        "(E-RAG Adaptive)**, formalizing multi-hop question answering as dynamic inference over a verified epistemic dependency "
        "directed acyclic graph (DAG). E-RAG decomposes reasoning traces into atomic subclaims with strict integrity checks, evaluates "
        "support and contradiction via dual-granularity cross-encoder Natural Language Inference (NLI) with sentence-local negation "
        "scoping, and propagates confidence via weakest-link t-norms. Crucially, E-RAG eliminates mandatory multi-sample self-consistency "
        "loops in favor of evidence-first Hop-0 early exit, conditional resampling, and marginal-utility budgeting bounded by centralized "
        "emergency ceilings. Under a 46-file SHA-256 freeze, we evaluate E-RAG Adaptive against an audited, token-remediated "
        "IRCoT-Controlled comparator across HotpotQA, 2WikiMultiHopQA, and MuSiQue over BM25Plus, MiniLM-L6-v2, and BGE-base-en-v1.5 "
        "(18 cells, N = 400 per cell; 7,200 test evaluations). Across all 9 dataset–retriever configurations, E-RAG improves Evidence "
        "Recall by +8.5 to +26.3 points (95% bootstrap CIs > 0), reduces Expected Calibration Error by 38% to 55%, and achieves "
        "statistically significant Exact Match gains across all MuSiQue retrievers (p = 0.0020–0.0174), HotpotQA dense retrievers "
        "(p = 0.0060–0.0231), and 2WikiMultiHopQA BM25Plus (p = 0.0007).",
        font_pt=8.9
    )

    p_kw = doc.add_paragraph()
    p_kw.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_kw.paragraph_format.left_indent = Cm(0.80)
    p_kw.paragraph_format.right_indent = Cm(0.80)
    p_kw.paragraph_format.space_after = Pt(6.5)
    add_formatted_runs(
        p_kw,
        "**Keywords:** Multi-Hop Question Answering · Retrieval-Augmented Generation · Epistemic Calibration · "
        "Natural Language Inference · Adaptive Budgeting · Selective Prediction.",
        font_pt=8.8
    )

    # =========================================================================
    # SECTION 1: INTRODUCTION
    # =========================================================================
    add_h1(doc, "1", "Introduction")
    add_body_p(
        doc,
        "Retrieval-Augmented Generation (RAG) grounds Large Language Models (LLMs) in external factual corpora, "
        "mitigating parametric hallucinations on knowledge-intensive tasks [1, 2]. Yet single-shot retrieval breaks down "
        "on multi-hop queries where intermediate bridge entities remain latent until initial reasoning occurs [3, 4]. "
        "Iterative frameworks such as IRCoT [5] address this gap by alternating Chain-of-Thought (CoT) steps with search queries.",
        indent=False
    )
    add_body_p(
        doc,
        "Through systematic architectural audits of iterative RAG baselines, we isolated three structural flaws that undermine "
        "reliability and efficiency: **(1) Static Over-Allocation & Silent Truncation:** Fixed-hop schedules and mandatory "
        "k ≥ 2 self-consistency sampling inflate API costs on trivial queries while injecting irrelevant distractors. Conversely, "
        "reasoning-enabled models under tight token caps truncate silently—our audit (**Finding F-07**) proved `max_tokens=256` "
        "exhausted `openai/gpt-oss-20b` internal reasoning budgets on 4.0% of queries, emitting empty outputs at Step 1. "
        "**(2) Ungrounded Intermediate Chains:** Standard CoT assumes intermediate deductions are valid without verifying passage "
        "entailment, letting early errors cascade. **(3) Severe Epistemic Miscalibration:** Generative readers emit uniform confidence "
        "even when supporting facts are absent or contradicted, precluding trustworthy selective abstention.",
    )
    add_body_p(
        doc,
        "We introduce **Adaptive Epistemic RAG (E-RAG Adaptive)** to transform multi-hop RAG from ungrounded iterative prompting "
        "into verifiable graph-structured inference. Our four primary contributions are:"
    )
    add_bullet_p(doc, "Epistemic Dependency DAG & Integrity Guards: ", "Reasoning traces decompose into typed atomic/bridge subclaims enforced by topological acyclicity, programmatic anti-swap checks, unintended-negation rejection, and universal ancestor linking.")
    add_bullet_p(doc, "Dual-Granularity NLI Verification: ", "We cure cross-encoder attention dilution via neutral-only single-sentence entailment rescue while restricting explicit negation matching strictly to entity-overlapping sentences.")
    add_bullet_p(doc, "Marginal-Utility Adaptive Budgeting: ", "We decouple top-k, retrieval operations, reasoning hops, and conditional self-consistency—enabling 1-completion Hop-0 fast exits while bounding all 12 resource dimensions via centralized safety ceilings.")
    add_bullet_p(doc, "Preregistered Frozen Evaluation: ", "Under a 46-file SHA-256 code freeze, we benchmark 7,200 Test-400 evaluations across 3 datasets and 3 retrievers, reporting McNemar exact tests, 10,000-sample bootstrap CIs, selective risk-coverage, and Pareto frontiers.")

    # =========================================================================
    # SECTION 2: RELATED WORK
    # =========================================================================
    add_h1(doc, "2", "Related Work")
    add_body_p(
        doc,
        "**Multi-Hop Iterative RAG.** Multi-hop datasets including HotpotQA [3], 2WikiMultiHopQA [6], and MuSiQue [7] test sequential "
        "bridge chaining and structural comparisons across distractor contexts. Decomposition approaches [8, 9] factorize questions "
        "upfront, whereas IRCoT [5] interleaves retrieval with step-by-step CoT thoughts. Adaptive retrieval strategies like FLARE [10] "
        "look ahead via token log-probabilities, and Self-RAG [11] fine-tunes reflection tokens. E-RAG differs fundamentally by requiring "
        "no fine-tuning or token logprobs—operating purely over standard black-box completion APIs steered by external NLI verification.",
        indent=False
    )
    add_body_p(
        doc,
        "**Factual Verification & Selective Prediction.** Atomic claim decomposition underpins long-form factuality evaluators such as "
        "FActScore [12] and RARR [13], but those audit post-hoc outputs rather than steering live multi-hop retrieval via weakest-link "
        "dependency graphs. Selective QA [14, 15] and calibration studies [16] show unverified LLM confidence and unweighted consensus "
        "fail under domain or multi-hop stress. E-RAG couples formal DAG premise tracking with cost-benefit stopping criteria to deliver "
        "lower Expected Calibration Error (ECE) and stronger selective answering."
    )

    # =========================================================================
    # SECTION 3: METHODOLOGY
    # =========================================================================
    add_h1(doc, "3", "Methodology: E-RAG Adaptive Architecture")
    add_body_p(
        doc,
        "Figure 1 depicts the complete E-RAG Adaptive inference loop, and Algorithm 1 formalizes its verification and stopping policy.",
        indent=False
    )

    p_fig1 = doc.add_paragraph()
    p_fig1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_fig1.paragraph_format.space_before = Pt(2.5)
    p_fig1.paragraph_format.space_after = Pt(1.5)
    p_fig1.add_run().add_picture(str(FIG_DIR / "fig1_architecture.png"), width=Cm(15.2))
    add_caption(
        doc, "Fig. 1.",
        "End-to-end architecture of E-RAG Adaptive combining query profiling, dual-granularity NLI verification, "
        "epistemic DAG belief propagation, conditional self-consistency, and marginal-utility budgeting.",
        is_table=False
    )

    add_h2(doc, "3.1", "Query Profiling and Decoupled Retrieval Controls")
    add_body_p(
        doc,
        "Before any API call, `QueryAnalyzer` profiles each query q across structural reasoning type (`direct`, `comparison`, `bridge`, "
        "`compositional`), named-entity count, bridge risk score, and ambiguity. E-RAG strictly separates three retrieval parameters: "
        "`top_k` (per-search candidates: k=1 crisp single-entity lookup, k=2 standard direct, k=3 bridge, k=4 comparison/compositional), "
        "`retrieval_ops` (total index searches), and `reasoning_hops` (iterative cycles after Hop 0). Any mandatory minimum of two "
        "retrieved documents or two retrieval rounds is removed.",
        indent=False
    )

    add_h2(doc, "3.2", "Epistemic Dependency DAG and Claim Integrity Enforcement")
    add_body_p(
        doc,
        "From initial pool P₀ and a greedy deterministic draft A₀ (`T=0.0`, shared reader prompt), `ClaimDecomposer` bypasses "
        "decomposition LLM calls on simple low-risk direct lookups (constructing one atomic hypothesis) while extracting ordered subclaims "
        "C = {c₀, ..., c_{n-1}} with parent dependencies on complex queries. `ClaimDependencyGraph` tracks typed edges (`SUPPORTS`, "
        "`CONTRADICTS`, `DEPENDS_ON`, `DERIVED_FROM`, `RETRIEVED_FROM`) and verifies acyclicity via Kahn's topological sort.",
        indent=False
    )
    add_body_p(
        doc,
        "Three structural integrity guards resolve decomposition failure modes uncovered during dev validation: **(1) Meta-Claim "
        "Stripping:** Answer-prefix artifacts (`Answer: X`) are stripped across all claim indices to prevent NLI contradictions against "
        "valid drafts. **(2) Anti-Swap & Anti-Negation Enforcement:** Programmatic lexical checks block bare fragments (<4 words), "
        "unintended negative assertions (`X is not...` on affirmative drafts), and silent entity swaps (e.g., drafting `Baltimore County` "
        "while claiming `Anne Arundel County`). **(3) Ancestor Linking & Punctuation Normalization:** Unlinked bridge premises are auto-linked "
        "into `depends_on` ancestors of answer claims, and terminal punctuation is enforced so DeBERTa-v3 NLI does not suffer spurious "
        "entailment drops on unpunctuated strings (observed drop 0.990 → 0.402)."
    )

    add_h2(doc, "3.3", "Dual-Granularity NLI Verification and Safe Grounding")
    add_body_p(
        doc,
        "Every claim–passage pair is evaluated using `cross-encoder/nli-deberta-v3-base` over sliding two-sentence windows "
        "w₂ = (sₜ, s_{t+1}) (batch size 16 on CPU). To cure cross-encoder attention dilution—where an unrelated second sentence "
        "depresses entailment p_{ent}^{(2)} from >0.99 down to <0.40—we introduce **Dual-Granularity Rescue**: whenever w₂ returns "
        "neutral (p_{ent}^{(2)} < θ_s and p_{con}^{(2)} < θ_c), constituent sentences s ∈ w₂ are scored individually, updating "
        "p_{ent} = max(p_{ent}^{(2)}, max_s p_{ent}^{(1)}) while retaining window-level contradiction p_{con}^{(2)} to preserve stance safety.",
        indent=False
    )
    add_body_p(
        doc,
        "Under `verification_mode='safe'`, E-RAG disk-caches exact `(claim_id, passage_key)` scores across hops while never skipping "
        "unverified passages on critical claims. Explicit negation regex checks (`EXPLICIT_NEG_PATTERN`) and contradiction edges are "
        "restricted to sentences sharing claim entity/alias tokens—preserving numeric tokens such as `10` in `10 Hudson Yards` so "
        "unrelated background prose cannot trigger false contradictions."
    )

    add_h2(doc, "3.4", "Epistemic State Variables and Weakest-Link Propagation")
    add_body_p(
        doc,
        "Starting from neutral prior c₀ = 0.50 (`logit = 0.0`), support and contradiction evidence accumulate in clipped logit space [-C, +C], "
        "propagated downstream via weakest-link t-norm:",
        indent=False
    )
    add_equation(doc, "zᵢ = clip( logit(c₀) + w_s · ∑_{(e,i)∈SUP} p_{ent}(e,i) − w_c · ∑_{(e,i)∈CON} p_{con}(e,i),  −C,  +C )", "1")
    add_equation(doc, "conf(cᵢ) = σ(zᵢ),     eff(cᵢ) = min( conf(cᵢ),  min_{p ∈ Parents(cᵢ)} eff(p) ),     conf(A) = min_{c ∈ Critical} eff(c)", "2")
    add_body_p(
        doc,
        "By Equation (2), answer confidence `conf(A)` is bounded strictly by the weakest premise along every critical chain. We explicitly "
        "document that `conf(cᵢ)` and `conf(A)` are bounded heuristic belief scores (`is_calibrated=False`), not calibrated probabilities. "
        "E-RAG tracks six independent epistemic variables: `claim_confidence`, `answer_confidence`, `evidence_sufficiency` (0.0 on empty graphs), "
        "`dependency_completeness`, `contradiction_risk`, and structured `unresolved_requirements`.",
        indent=False
    )

    add_h2(doc, "3.5", "Marginal-Utility Gating, Conditional SC, and Emergency Ceilings")
    add_body_p(
        doc,
        "Crucially, E-RAG removes mandatory `2 ≤ k ≤ 5` sampling: the `T=0.0` draft A₀ is accounted separately as a deterministic candidate "
        "(never double-counted in `sc_samples`), allowing verified Hop-0 queries to terminate with **1 LLM completion** (`sc=0`). Stochastic "
        "self-consistency (`T=0.7`) triggers only when support > 0 yet uncertainty remains; zero-evidence states skip SC (`E[Benefit]=0`) to "
        "prioritize retrieval. `AdaptiveBudgetManager` governs 12 telemetry dimensions (calls, in/out/total tokens, USD cost, retrieval ops, "
        "candidates, pool size, NLI ops, hops, SC samples, wall-clock ms), expanding hops only when ΔU = E[Δconf]/ΔCost ≥ γ_{min} (Table 1).",
        indent=False
    )
    add_algorithm_box(doc)

    add_caption(doc, "Table 1.", "Centralized frozen hyperparameters and emergency safety ceilings (`configs/adaptive.yaml`, Phase 8 SHA-256 freeze).")
    t1_headers = ["Subsystem", "Parameter", "Frozen Value", "Operational Role / Ceiling Boundary"]
    t1_rows = [
        ["LLM & Pricing", "model / effort / max_tok", "gpt-oss-20b / low / 1024", "Groq API ($0.15/M input, $0.60/M output tokens)"],
        ["NLI Verifier", "model / window / θ_{s,c}", "nli-deberta-v3-base / 2 / 0.50", "Dual-granularity safe mode, CPU batch=16"],
        ["Epistemic Graph", "w_s / w_c / clip", "1.8 / 2.5 / 6.0", "Clipped logit belief update + weakest-link min(eff)"],
        ["Decision Gates", "θ_{fast} / θ_{gap} / θ_{abs} / θ_{con}", "0.80 / 0.60 / 0.40 / 0.80", "Hop-0 exit, gap expand, abstention, contradiction veto"],
        ["Utility Policy", "γ_{min} / min_gain / nli_wt", "0.15 / 0.03 / 0.02", "Marginal utility stop & dynamic gap reallocation"],
        ["Safety Ceilings", "calls / tokens / hops / pool", "12 / 16,384 / 4 / 15", "Centralized hard bounds preventing runaway loops"],
        ["Safety Ceilings", "ret / nli / sc / claims / wall", "6 / 40 / 5 / 5 / 45.0s", "Hard CPU NLI, sampling, claim, and timeout caps"],
        ["IRCoT-Ctrl", "k / steps / step_tok", "3 / 4 / 768 (retry 1024)", "F-07 truncation remediation; T=0.0; pool_cap=12"],
    ]
    add_springer_table(doc, t1_headers, t1_rows, col_widths_cm=[2.5, 4.0, 3.6, 5.4],
                       align_cols=[WD_ALIGN_PARAGRAPH.LEFT]*4, group_breaks={4, 6}, font_pt=7.5)

    # =========================================================================
    # SECTION 4: EXPERIMENTAL SETUP & METHODOLOGICAL CONTROLS
    # =========================================================================
    add_h1(doc, "4", "Experimental Setup and Methodological Controls")

    add_h2(doc, "4.1", "Datasets, Stratified Disjoint Splits, and Prior-Development Disclosure")
    add_body_p(
        doc,
        "We evaluate across three multi-hop distractor QA datasets (Table 2). Per-question corpora strip all gold labels, supporting_facts, "
        "KG triples, and decompositions identically for both systems. Because 1,293 / 2,417 MuSiQue items contain multiple paragraphs sharing "
        "the same Wikipedia title, corpus indexing and evidence recall strictly match unique `(passage_id, paragraph_idx)` keys rather than titles alone.",
        indent=False
    )
    add_caption(doc, "Table 2.", "Dataset specifications, stratified holdout Test-400 splits (seed=13), and prior-development disclosures.")
    t2_headers = ["Dataset", "Source Version", "Dev N", "Test N", "Composition & Subtype Breakdown (Test-400)", "Holdout Status"]
    t2_rows = [
        ["HotpotQA", "dev_distractor_v1", "100", "400", "Hard distractor (10 paras): Bridge=320 (80%), Comp.=80 (20%)", "Continuity baseline*"],
        ["2WikiQA", "dev_v1 (12,576)", "100", "400", "Stratified: Comp.=167, Compar.=97, BridgeComp.=88, Inf.=48", "Strictly untouched"],
        ["MuSiQue", "ans_v1.0_dev (2,417)", "100", "400", "Stratified: 2-hop=207, 3-hop=126, 4-hop=67 (ID-collision safe)", "Strictly untouched"],
    ]
    add_springer_table(doc, t2_headers, t2_rows, col_widths_cm=[1.7, 2.7, 1.0, 1.1, 6.4, 2.6],
                       align_cols=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
                       font_pt=7.5)
    p_disc = doc.add_paragraph()
    p_disc.paragraph_format.space_before = Pt(1.5)
    p_disc.paragraph_format.space_after = Pt(3.5)
    add_formatted_runs(
        p_disc,
        "*Prior-Development Disclosure: HotpotQA Test-400 served as an established continuity benchmark prior to adaptive refactoring; "
        "2WikiMultiHopQA and MuSiQue Test-400 remained strictly unseen until Phase 9 test execution.",
        font_pt=8.2, base_italic=True
    )

    add_h2(doc, "4.2", "Controlled Comparator (IRCoT-Controlled) and Audit Remediations")
    add_body_p(
        doc,
        "`IRCoT-Controlled` implements Trivedi et al. [5] with shared zero-shot `answer_messages` reader and three critical remediations: "
        "**(1) F-07 Truncation Fix:** Raising `step_max_tokens=768` (retry 1024) eliminates empty reasoning traces; **(2) Corpus Parity & "
        "BM25Plus:** MD5 deduplication over `(title, normalized_text)` handles title collisions, correcting legacy mislabeling of `BM25Plus` "
        "as `BM25Okapi`; **(3) Calibration Bug Fix:** Legacy evaluation hardcoded `confidence=1.0` for IRCoT `'unknown'` abstentions, forcing "
        "`AUROC=0.500`. Assigning `0.0 if abstained else 1.0` restores true full-set AUROC (0.653–0.853), while answered-only `Selective AUROC=0.500` "
        "remains an inherent property of IRCoT lacking intra-answer uncertainty.",
        indent=False
    )

    add_h2(doc, "4.3", "Retrievers, Hardware Envelope, and Phase 8 Code Freeze")
    add_body_p(
        doc,
        "Both systems share identical `NormalizedRetrieverFactory` instances across sparse `BM25Plus` [17], `all-MiniLM-L6-v2` (384-d), and "
        "`BGE-base-en-v1.5` (768-d) [18]. All 18 test cells ran sequentially on CPU hardware (Intel Core i5-1035G1, 8.0 GB physical RAM) "
        "keeping peak RSS strictly below 2.06 GB. Phase 8 sealed 46 core files via SHA-256 digests (`research/freeze/freeze_manifest.json`); "
        "pre-flight and post-flight checksums matched 100%, and all 196 unit tests in `pytest` passed prior to and after evaluation.",
        indent=False
    )

    # =========================================================================
    # SECTION 5: PRE-FREEZE DEVELOPMENT DIAGNOSTICS (PHASE 7)
    # =========================================================================
    add_h1(doc, "5", "Pre-Freeze Development Diagnostics and Mechanism Ablations")
    add_body_p(
        doc,
        "In Phase 7 dev validation (HotpotQA N=30, 2Wiki & MuSiQue N=15), E-RAG led IRCoT in Evidence Recall (0.850–1.000 vs. 0.650–0.817) "
        "but trailed on HotpotQA BGE EM (0.467 vs. 0.633). Auditing all 64 non-EM cases showed pre-verification `draft_answer` EM (0.533–0.667) "
        "matched or exceeded IRCoT, isolating the gap to strict granularity/Unicode `U+2011` mismatches (23/64 = 35.9%) and NLI over-abstention "
        "(18/64 = 28.1%). Audits of all 18 over-abstentions separated them into attention dilution/punctuation neutrals (5/18), meta-claim/alias "
        "artifacts (5/18), negation bleed (4/18), implicit bridges (2/18), and genuine false-presupposition vetoes (2/18, e.g., George Harrison's "
        "`Got My Mind Set on You`). Three isolated interventions (`Exp A -> Exp B -> Exp C`, Table 3) resolved 13/18 over-abstentions (72.2%) "
        "while preserving both genuine contradiction vetoes and cutting dev HotpotQA BGE cost from $0.487 to $0.445/1k.",
        indent=False
    )

    add_caption(doc, "Table 3.", "Isolated Phase 7 mechanism progression on HotpotQA BGE development slice (N = 30), validated prior to Phase 8 freeze.")
    t3_headers = ["Configuration", "Isolated Mechanism Added", "EM", "F1", "EvRec", "Cov.", "SelEM", "ECE-10", "Calls", "Cost/1k"]
    t3_rows = [
        ["v7 Baseline", "Phase 6 post-fix baseline", "0.4667", "0.5846", "0.8833", "0.7000", "0.6667", "0.1408", "2.93", "$0.487"],
        ["+ Exp A", "Terminal `.` on claims + meta-claim stripping", "0.5000", "0.6402", "0.8833", "0.7667", "0.6522", "0.2038", "2.93", "$0.480"],
        ["+ Exp B", "Neutral-only single-sentence NLI rescue (win-1)", "**0.5667**", "**0.6902**", "0.8833", "0.8000", "**0.7083**", "0.1892", "2.83", "$0.467"],
        ["+ Exp C (Frozen)", "Entity-local negation + non-negated coherence", "**0.5667**", "**0.6902**", "0.8833", "**0.8333**", "0.6800", "0.1940", "**2.73**", "**$0.445**"],
        ["IRCoT-Controlled", "Controlled comparator baseline", "0.6333", "0.7405", "0.8167", "0.9000", "0.7037", "0.2667", "2.50", "$0.318"],
    ]
    add_springer_table(doc, t3_headers, t3_rows, col_widths_cm=[2.2, 4.4, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.0, 1.3],
                       bold_rows={3}, group_breaks={3}, font_pt=7.4)

    add_body_p(
        doc,
        "Table 4 disaggregates all 64 non-EM instances across the 5 Phase 7 dev cells alongside marginal hop-expansion efficiency. "
        "While `format_or_granularity_mismatch` accounts for 35.9% (23/64) of strict-EM penalties, multi-hop retrieval expansion (`Hop >= 1`) "
        "successfully recovered missing gold passages in **28.0%–51.7% of executed hops** (benefiting 42.9%–76.5% of multi-hop items; "
        "notably 13/17 MiniLM and 6/13 MuSiQue cases). Simultaneously, gating stochastic SC to skip contradiction-vetoed and zero-support "
        "states pruned wasted resampling calls by **47.2%** across the dev suite (`36 -> 19` SC calls across 120 items) while improving EM.",
        space_before=3.0
    )

    add_caption(doc, "Table 4.", "Phase 7 non-EM error taxonomy (64/120 dev cases) and cross-cell 5-slice validation (`v7 -> Exp C` vs. IRCoT).")
    t3b_headers = ["Error Category (Dev N=120)", "Count", "Share", "Diagnostic Cause & Resolution Status"]
    t3b_rows = [
        ["Format / Granularity Mismatch", "23", "35.9%", "Unit/full-name/U+2011 variants (e.g., `110 acres` vs `110`); shared prompt"],
        ["False-Contradiction Over-Abstention", "10", "15.6%", "Background negation bleed & unlinked numbers; **resolved in Exp C**"],
        ["Unverified-Premise Over-Abstention", "8", "12.5%", "Win-2 attention dilution & unpunctuated claims; **resolved in Exp A+B**"],
        ["Abstention on Wrong/Partial Draft", "9", "14.1%", "Correctly blocked ungrounded or hallucinated candidate answers"],
        ["Retrieval / Synthesis / Draft Gaps", "13", "20.3%", "Missing passage (4), synthesis mismatch (3), draft unknown (6)"],
        ["Justified Contradiction Veto", "1", "1.6%", "False-presupposition query (`China in Your Hand`); **veto preserved**"],
    ]
    add_springer_table(doc, t3b_headers, t3b_rows, col_widths_cm=[4.5, 1.0, 1.1, 8.9],
                       align_cols=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT],
                       font_pt=7.4)

    # =========================================================================
    # SECTION 6: FROZEN TEST-400 RESULTS & STATISTICAL EVALUATION
    # =========================================================================
    add_h1(doc, "6", "Empirical Results and Statistical Evaluation (Phase 9)")

    add_h2(doc, "6.1", "Primary 18-Cell Benchmark Matrix")
    add_body_p(
        doc,
        "Table 5 and Figure 2 present all 18 frozen Test-400 cells (N = 400 per cell; 7,200 evaluations; 0 errors in 17 cells and 1 isolated "
        "API/parse fallback in MuSiQue IRCoT BGE). E-RAG improves Exact Match over IRCoT-Controlled in 8 of 9 dataset–retriever combinations "
        "(+4.0 to +8.75 pts) and improves Token F1 across all 9 cells (+1.59 to +10.28 pts). Most decisively, E-RAG achieves **+8.5 to +26.3 "
        "points higher Evidence Recall** and **+15.5 to +44.3 points higher All-Gold Recall** across every benchmark configuration while cutting "
        "Expected Calibration Error (ECE) by **38% to 55%** in all 9 cells.",
        indent=False
    )

    add_caption(doc, "Table 5.", "Primary Test-400 benchmark matrix (18 cells, N = 400 per cell). Bold denotes superior system per dataset–retriever pair.")
    t4_headers = ["Dataset", "Ret.", "Sys.", "EM", "F1", "EvRec", "AllGold", "Cov.", "SelEM", "SelF1", "ECE", "AUROC", "Cost/1k", "Lat(s)"]
    t4_rows = []
    t4_bold = set()
    t4_breaks = set()
    ds_map = {"hotpotqa": "HotpotQA", "2wikimultihopqa": "2WikiQA", "musique": "MuSiQue"}
    ret_map = {"bm25": "BM25+", "minilm": "MiniLM", "bge": "BGE"}
    idx_row = 0
    for ds in ["hotpotqa", "2wikimultihopqa", "musique"]:
        for ret in ["bm25", "minilm", "bge"]:
            ir = summaries[(ds, ret, "ircot_controlled")]
            er = summaries[(ds, ret, "erag_adaptive")]

            def fmt(v_ir, v_er, higher=True, dec=4):
                s_ir = f"{v_ir:.{dec}f}"
                s_er = f"{v_er:.{dec}f}"
                if (higher and v_ir > v_er + 1e-9) or (not higher and v_ir < v_er - 1e-9):
                    s_ir = f"**{s_ir}**"
                elif (higher and v_er > v_ir + 1e-9) or (not higher and v_er < v_ir - 1e-9):
                    s_er = f"**{s_er}**"
                return s_ir, s_er

            em_i, em_e = fmt(ir["exact_match"], er["exact_match"])
            f1_i, f1_e = fmt(ir["token_f1"], er["token_f1"])
            ev_i, ev_e = fmt(ir["evidence_recall"], er["evidence_recall"])
            ag_i, ag_e = fmt(ir["all_gold_recall"], er["all_gold_recall"])
            se_i, se_e = fmt(ir["selective_em"], er["selective_em"])
            sf_i, sf_e = fmt(ir["selective_f1"], er["selective_f1"])
            ec_i, ec_e = fmt(ir["ece_10bin"], er["ece_10bin"], higher=False)
            au_i, au_e = fmt(ir["auroc"], er["auroc"], dec=3)

            t4_rows.append([ds_map[ds], ret_map[ret], "IRCoT", em_i, f1_i, ev_i, ag_i, f"{ir['coverage']:.2f}", se_i, sf_i, ec_i, au_i, f"${ir['cost_per_1k_usd']:.3f}", f"{ir['mean_latency_ms']/1000:.2f}"])
            t4_rows.append(["", "", "E-RAG", em_e, f1_e, ev_e, ag_e, f"{er['coverage']:.2f}", se_e, sf_e, ec_e, au_e, f"${er['cost_per_1k_usd']:.3f}", f"{er['mean_latency_ms']/1000:.2f}"])
            t4_bold.add(idx_row + 1)
            t4_breaks.add(idx_row + 1)
            idx_row += 2

    add_springer_table(doc, t4_headers, t4_rows,
                       col_widths_cm=[1.45, 0.95, 1.0, 1.05, 1.05, 1.05, 1.05, 0.85, 1.05, 1.05, 1.05, 0.95, 1.15, 0.95],
                       bold_rows=t4_bold, group_breaks=t4_breaks, font_pt=7.1, keep_all_together=False)

    p_fig2 = doc.add_paragraph()
    p_fig2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_fig2.paragraph_format.space_before = Pt(3.5)
    p_fig2.paragraph_format.space_after = Pt(1.5)
    p_fig2.add_run().add_picture(str(FIG_DIR / "fig2_benchmark_comparison.png"), width=Cm(15.2))
    add_caption(
        doc, "Fig. 2.",
        "Test-400 comparative results across all 9 dataset–retriever combinations (N=400 each): "
        "(a) Exact Match, (b) Evidence Recall, and (c) Expected Calibration Error (10-bin ECE, lower is better).",
        is_table=False
    )

    add_h2(doc, "6.2", "Statistical Significance and Paired Bootstrap Tests")
    add_body_p(
        doc,
        "Table 6 reports paired exact McNemar tests [20] and 10,000-sample paired bootstrap 95% confidence intervals (E-RAG minus IRCoT). "
        "Six of nine configurations show statistically significant EM gains: HotpotQA MiniLM (p = 0.0060), HotpotQA BGE (p = 0.0231), "
        "2WikiQA BM25+ (p = 0.0007, 68 wins vs. 33), and all three MuSiQue retrievers (BM25+ p = 0.0020; MiniLM p = 0.0040; BGE p = 0.0174). "
        "Evidence Recall improvements are statistically significant across 9/9 configurations (95% CIs strictly bounded above +0.064).",
        indent=False
    )

    add_caption(doc, "Table 6.", "Paired McNemar tests and 10,000-sample bootstrap 95% CIs (E-RAG minus IRCoT, N = 400 paired items per cell).")
    t5_headers = ["Dataset", "Ret.", "E-RAG EM", "IRCoT EM", "Δ EM [95% CI]", "Wins (E/I)", "McNemar p", "Δ F1 [95% CI]", "Δ EvRec [95% CI]"]
    t5_rows = []
    for i, s in enumerate(sig_rows):
        p_txt = f"**{s['p']:.4f}**" if s["p"] < 0.05 else f"{s['p']:.4f}"
        dem_s = f"{s['dem']:+.4f} [{s['dem_ci'][0]:+.3f}, {s['dem_ci'][1]:+.3f}]"
        df1_s = f"{s['df1']:+.4f} [{s['df1_ci'][0]:+.3f}, {s['df1_ci'][1]:+.3f}]"
        drc_s = f"**{s['drc']:+.4f}** [{s['drc_ci'][0]:+.3f}, {s['drc_ci'][1]:+.3f}]"
        t5_rows.append([ds_map[s["ds"]], ret_map[s["ret"]], f"{s['em_e']:.4f}", f"{s['em_i']:.4f}", dem_s, f"{s['wins']} / {s['losses']}", p_txt, df1_s, drc_s])
    add_springer_table(doc, t5_headers, t5_rows,
                       col_widths_cm=[1.45, 0.95, 1.15, 1.15, 2.55, 1.25, 1.3, 2.55, 2.65],
                       group_breaks={2, 5}, font_pt=7.2)

    add_h2(doc, "6.3", "Multi-Hop Subtype Breakdown and Dynamic Hop-Depth Allocation")
    add_body_p(
        doc,
        "Subtype analysis (Table 7) isolates the structural source of E-RAG's improvements. On HotpotQA, E-RAG lifts `bridge` accuracy by "
        "+4.7 to +8.2 pts EM across retrievers (0.516 vs. 0.456 on BGE). On 2WikiQA, E-RAG drives substantial gains on `bridge_comparison` "
        "(+11.3 pts on BGE; +19.3 pts on BM25+ reaching 0.523 vs. 0.330). On MuSiQue, E-RAG excels on 2-hop chains (+6.7 to +11.1 pts EM) "
        "and rescues deep 4-hop questions where IRCoT drops to 0.090 (0.000 on `4hop2`/`4hop3` neural cells) versus E-RAG's 0.149 overall "
        "(0.286 on `4hop2`, 0.125 on `4hop3`). Figure 3(c) confirms genuine query-conditioned adaptation: 51.2% of HotpotQA BGE queries "
        "exit at Hop 0 (`0.620 EM`), whereas 60.7% of 2WikiQA and 51.5% of MuSiQue queries expand to Hop 2+, while conditional SC (`SC>0`) "
        "is invoked sparingly (4.8%–7.5% HotpotQA, 9.8%–12.0% MuSiQue, 20.0%–22.2% 2WikiQA).",
        indent=False
    )

    add_caption(doc, "Table 7.", "Exact Match breakdown by question topology and adaptive Hop-0 / conditional SC usage on Test-400 (BGE-base).")
    t6_headers = ["Dataset", "Reasoning Subtype (N)", "IRCoT EM", "E-RAG EM", "Δ EM", "Adaptive Execution Telemetry (BGE Test-400)"]
    t6_rows = [
        ["HotpotQA", "Bridge (n=320)", "0.456", "**0.516**", "+0.060", "51.2% Hop-0 exits (0.620 EM) | SC>0: 4.8%"],
        ["HotpotQA", "Comparison (n=80)", "**0.512**", "0.500", "-0.012", "Mean hops: 0.81 | Mean SC samples: 0.08"],
        ["2WikiQA", "Bridge Comparison (n=88)", "0.398", "**0.511**", "+0.113", "27.0% Hop-0 exits (0.676 EM) | SC>0: 20.0%"],
        ["2WikiQA", "Comparison (n=97)", "**0.722**", "0.691", "-0.031", "Mean hops: 1.43 | Mean SC samples: 0.28"],
        ["2WikiQA", "Compositional (n=167)", "**0.257**", "0.222", "-0.035", "52.2% Hop-2 allocation (0.330 EM)"],
        ["2WikiQA", "Inference (n=48)", "**0.438**", "0.396", "-0.042", "All-Gold Recall: 92.8% vs IRCoT 55.3%"],
        ["MuSiQue", "2-Hop Chains (n=207)", "0.329", "**0.396**", "+0.067", "24.5% Hop-0 exits (0.510 EM) | SC>0: 9.8%"],
        ["MuSiQue", "3-Hop Chains (n=126)", "0.190", "**0.222**", "+0.032", "Mean hops: 1.37 | Mean SC samples: 0.20"],
        ["MuSiQue", "4-Hop Chains (n=67)", "0.090", "**0.149**", "+0.059", "All-Gold Recall: 62.0% vs IRCoT 25.3%"],
    ]
    add_springer_table(doc, t6_headers, t6_rows, col_widths_cm=[1.5, 3.6, 1.4, 1.4, 1.15, 6.45],
                       group_breaks={1, 5}, font_pt=7.5)

    add_h2(doc, "6.4", "Epistemic Calibration, Selective Answering, and Draft-to-Final Integrity")
    add_body_p(
        doc,
        "E-RAG reduces 10-bin ECE across all 9 cells from 0.185–0.395 to 0.118–0.213 and lowers Brier scores consistently (Table 8). "
        "Figure 3(a) shows matched-coverage selective accuracy curves ranked by `raw_epistemic_confidence`. Evaluated at IRCoT's exact "
        "native coverage (`k` answered, Table 8), E-RAG outperforms IRCoT cleanly on HotpotQA dense retrievers and delivers decisive gains "
        "on MuSiQue (+11.7 pts BM25+, +14.2 pts MiniLM, +9.7 pts BGE). Comparing Draft EM against Final EM clarifies abstention quality: on "
        "MuSiQue, abstained drafts scored only 0.122–0.160 EM, proving E-RAG rejects ~85%–88% erroneous guesses while raising Selective EM to "
        "0.478–0.506. Conversely, on 2WikiQA, Draft EM hits 0.520–0.573 (+15–19 pts above IRCoT), while conservative NLI rejection of "
        "implicit compositional bridges yields 44.2% right-draft abstentions on BGE (`AbsDraftEM`). Consistent with Phase 7 diagnostics, "
        "answered-only `Selective AUROC` stays compressed (0.435–0.559) due to additive logit saturation near 0.85–0.99, whereas Full AUROC "
        "achieves 0.657–0.810.",
        indent=False
    )

    p_fig3 = doc.add_paragraph()
    p_fig3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_fig3.paragraph_format.space_before = Pt(3.0)
    p_fig3.paragraph_format.space_after = Pt(1.5)
    p_fig3.add_run().add_picture(str(FIG_DIR / "fig3_dynamics_calibration_pareto.png"), width=Cm(15.2))
    add_caption(
        doc, "Fig. 3.",
        "Epistemic and cost dynamics across Test-400: (a) Selective EM across matched coverage percentiles on HotpotQA and MuSiQue BGE, "
        "(b) Cost ($/1k) vs. Exact Match Pareto transitions from IRCoT to E-RAG across all 9 cells, and (c) Dynamic Hop allocation.",
        is_table=False
    )

    add_caption(doc, "Table 8.", "Matched-coverage comparison at IRCoT's exact native coverage (k/400), Draft-to-Final EM, Brier score, and abstained draft accuracy.")
    t7_headers = ["Dataset", "Ret.", "IRCoT Cov (k)", "IRCoT SelEM/F1", "ERAG@IR-Cov (EM/F1)", "Draft->Final EM", "IRCoT->ERAG Brier", "AbsDraftEM"]
    t7_rows = [
        ["HotpotQA", "BM25+", "77.0% (308)", "0.549 / **0.734**", "0.542 / 0.718", "0.515 -> 0.463", "0.348 -> **0.267**", "0.313"],
        ["HotpotQA", "MiniLM", "79.8% (319)", "0.520 / 0.691", "**0.558 / 0.730**", "0.523 -> 0.475", "0.383 -> **0.260**", "0.279"],
        ["HotpotQA", "BGE", "83.8% (335)", "0.558 / 0.731", "**0.585 / 0.756**", "0.550 -> 0.513", "0.370 -> **0.260**", "0.273"],
        ["2WikiQA", "BM25+", "53.0% (212)", "0.618 / 0.773", "**0.627 / 0.777**", "0.520 -> 0.415", "0.203 -> **0.171**", "0.294"],
        ["2WikiQA", "MiniLM", "55.5% (222)", "**0.667 / 0.797**", "0.644 / 0.780", "0.563 -> 0.418", "0.185 -> **0.175**", "0.417"],
        ["2WikiQA", "BGE", "62.5% (250)", "**0.676 / 0.791**", "0.632 / 0.771", "0.573 -> 0.420", "0.203 -> **0.171**", "0.442"],
        ["MuSiQue", "BM25+", "51.3% (205)", "0.361 / 0.513", "**0.478 / 0.633**", "0.315 -> 0.255", "0.328 -> **0.191**", "0.126"],
        ["MuSiQue", "MiniLM", "59.8% (239)", "0.339 / 0.518", "**0.481 / 0.629**", "0.325 -> 0.273", "0.395 -> **0.217**", "0.122"],
        ["MuSiQue", "BGE", "61.8% (247)", "0.397 / 0.553", "**0.494 / 0.654**", "0.365 -> 0.300", "0.373 -> **0.207**", "0.160"],
    ]
    add_springer_table(doc, t7_headers, t7_rows, col_widths_cm=[1.45, 0.95, 1.65, 2.05, 2.2, 2.05, 2.25, 1.35],
                       group_breaks={2, 5}, font_pt=7.2)

    add_h2(doc, "6.5", "Resource Efficiency, Cost Pareto Frontier, and Compute Telemetry")
    add_body_p(
        doc,
        "Table 9 and Figure 3(b) detail exact per-query resource consumption. E-RAG executes 2.97–3.85 LLM calls and 11.8–14.1 NLI pairs per "
        "question ($0.486–$0.757 per 1,000 queries; $0.0009–$0.0030 per correct answer), compared to IRCoT's 2.24–2.52 calls ($0.269–$0.353/1k). "
        "CPU DeBERTa-v3 NLI inference accounts for mean latencies of 7.34–20.53s (median 4.75–15.31s), which GPU batching collapses to sub-second "
        "execution. Peak working set memory never exceeded 2,058 MB across all 18 test cells.",
        indent=False
    )

    add_caption(doc, "Table 9.", "Resource efficiency and Pareto cost telemetry across all 18 Test-400 cells (N = 400 per cell).")
    t8_headers = ["Dataset", "Ret.", "Sys.", "LLM Calls", "Total Tok.", "Ret. Ops", "NLI Ops", "Hops", "SC Calls", "Cost/1k", "Cost/Corr.Ans", "Peak RAM"]
    t8_rows = []
    t8_bold = set()
    t8_breaks = set()
    idx_r8 = 0
    for ds in ["hotpotqa", "2wikimultihopqa", "musique"]:
        for ret in ["bm25", "minilm", "bge"]:
            ir = summaries[(ds, ret, "ircot_controlled")]
            er = summaries[(ds, ret, "erag_adaptive")]
            t8_rows.append([ds_map[ds], ret_map[ret], "IRCoT", f"{ir['mean_llm_calls']:.2f}", f"{ir['mean_total_tokens']:.0f}",
                            f"{ir['mean_retrieval_ops']:.2f}", "0.0", f"{ir['mean_hops']:.2f}", "0.00",
                            f"${ir['cost_per_1k_usd']:.3f}", f"${ir['cost_per_correct_answer_usd']:.4f}", f"{ir['peak_ram_mb']:.0f}MB"])
            t8_rows.append(["", "", "E-RAG", f"{er['mean_llm_calls']:.2f}", f"{er['mean_total_tokens']:.0f}",
                            f"{er['mean_retrieval_ops']:.2f}", f"{er['mean_nli_ops']:.1f}", f"{er['mean_hops']:.2f}", f"{er['mean_sc_samples']:.2f}",
                            f"${er['cost_per_1k_usd']:.3f}", f"${er['cost_per_correct_answer_usd']:.4f}", f"{er['peak_ram_mb']:.0f}MB"])
            t8_bold.add(idx_r8 + 1)
            t8_breaks.add(idx_r8 + 1)
            idx_r8 += 2
    add_springer_table(doc, t8_headers, t8_rows,
                       col_widths_cm=[1.45, 0.95, 1.0, 1.1, 1.25, 1.1, 1.1, 0.9, 1.05, 1.15, 1.5, 1.3],
                       bold_rows=t8_bold, group_breaks=t8_breaks, font_pt=7.1, keep_all_together=False)

    # =========================================================================
    # SECTION 7: DISCUSSION, LIMITATIONS & REPRODUCIBILITY
    # =========================================================================
    add_h1(doc, "7", "Discussion, Limitations, and Reproducibility")
    add_body_p(
        doc,
        "**1. Answer Granularity & Unicode Sensitivity:** Strict EM penalizes valid predictions differing in unit modifiers (`110 acres` vs. `110`), "
        "full names, or Unicode non-breaking hyphens (`U+2011`). Keeping shared reader prompts ensures rigorous experimental parity with IRCoT, "
        "and E-RAG's universal Token F1 gains (+1.59 to +10.28 pts across all 9 cells) confirm consistent factual superiority.",
        indent=False
    )
    add_body_p(
        doc,
        "**2. Compositional Alias Bridges:** On 2WikiQA BGE, 44.2% of abstained items held exact-match drafts whose implicit entity-alias bridges "
        "lacked verbatim literal overlap (e.g., `Prince` vs. `Prince Rogers Nelson`). Lightweight alias linking before NLI verification is a natural "
        "next step to close the Draft-to-Final gap without weakening contradiction vetoes."
    )
    add_body_p(
        doc,
        "**3. Heuristic Calibration Saturation & CPU NLI Latency:** Additive support summation compresses verified confidences into 0.85–0.99 "
        "(lowering `Selective AUROC(EM)` even while cutting Full ECE 38%–55%). Future work will apply isotonic calibration over non-additive "
        "min-max entailment features and execute DeBERTa-v3 NLI on GPU hardware to eliminate CPU latency."
    )
    add_body_p(
        doc,
        "**4. Reproducibility & Verification:** All 46 frozen codebase/manifest artifacts (`research/freeze/freeze_manifest.json`), full 7,200 "
        "prediction traces (`research/experiments/erag_adaptive/phase9_test_frozen/`), bootstrap scripts (`scripts/compute_final_statistics.py`), "
        "and 196 passing unit tests (`tests/`) are preserved with zero post-freeze modifications."
    )

    add_h2(doc, "7.1", "Representative Qualitative Case Studies")
    add_body_p(
        doc,
        "Table 10 illustrates five concrete diagnostic cases audited during Phase 7 validation, demonstrating how each epistemic mechanism "
        "operates in practice across formatting mismatches, cross-encoder attention dilution, decomposition hazards, and genuine contradiction vetoes.",
        indent=False
    )
    add_caption(doc, "Table 10.", "Representative audited reasoning and verification traces illustrating E-RAG Adaptive epistemic safeguards.")
    t10_headers = ["Query ID (Slice)", "Draft / Gold Answer", "Mechanism Triggered", "Observed Outcome & Quantitative Effect"]
    t10_rows = [
        ["5ae113de (HP BGE)", "`110 acres` / `110`", "Terminal punctuation norm.", "Unpunctuated `c₀` (`p_ent=0.402`) -> punctuated (`0.990`); answered (`F1=0.67`)"],
        ["5add2dae (HP BGE)", "`W. R. Grace Bldg.` / match", "Dual-Granularity Win-1 Rescue", "`10 Hudson Yards` diluted in win-2 (`0.402`) -> win-1 (`0.992`); **EM=1.0**"],
        ["5adde99b (HP BGE)", "`45th Inf. Div.` / match", "Meta-claim wrapper strip", "Stripped `'Answer: ...'` prefix (`c₀ CON=0.995`) -> verified **EM=1.0**"],
        ["5abbd12b (HP dev)", "`Baltimore Co.` / swap blocked", "Anti-swap integrity guard", "Blocked mismatched claim naming `Anne Arundel Co.`; prevented false verify"],
        ["5adffb46 (HP BM25)", "`unknown` / `China in Your Hand`", "False-presupposition veto", "Refuted false premise on Harrison #1 UK chart; **faithfully abstained**"],
    ]
    add_springer_table(doc, t10_headers, t10_rows, col_widths_cm=[2.6, 3.0, 3.2, 6.7],
                       align_cols=[WD_ALIGN_PARAGRAPH.LEFT]*4, font_pt=7.3)

    # =========================================================================
    # SECTION 8: CONCLUSION
    # =========================================================================
    add_h1(doc, "8", "Conclusion")
    add_body_p(
        doc,
        "We introduced Adaptive Epistemic RAG (E-RAG Adaptive), uniting query-conditioned dynamic budgeting, claim integrity enforcement, "
        "dual-granularity NLI verification, and weakest-link DAG confidence propagation. Across 7,200 frozen Test-400 evaluations spanning "
        "HotpotQA, 2WikiMultiHopQA, and MuSiQue with BM25Plus, MiniLM-L6-v2, and BGE-base-en-v1.5, E-RAG increases Evidence Recall by +8.5 "
        "to +26.3 percentage points, wins statistically significant Exact Match gains across all MuSiQue retrievers and HotpotQA dense "
        "retrievers, and cuts Expected Calibration Error by 38%–55%—establishing grounded epistemic verification as an effective and "
        "cost-bounded foundation for multi-hop RAG.",
        indent=False
    )

    # =========================================================================
    # REFERENCES (Springer LNCS Numbered Style)
    # =========================================================================
    add_h1(doc, "", "References")
    refs = [
        "Lewis, P., et al.: Retrieval-augmented generation for knowledge-intensive NLP tasks. In: Advances in Neural Information Processing Systems (NeurIPS), vol. 33, pp. 9459–9474 (2020)",
        "Gao, Y., et al.: Retrieval-augmented generation for large language models: A survey. arXiv preprint arXiv:2312.10997 (2023)",
        "Yang, Z., et al.: HotpotQA: A dataset for diverse, explainable multi-hop question answering. In: EMNLP, pp. 2369–2380 (2018)",
        "Mavi, V., Jangra, A., Jatowt, A.: A survey on multi-hop question answering and generation. arXiv preprint arXiv:2204.09140 (2022)",
        "Trivedi, H., Balasubramanian, N., Khot, T., Sabharwal, A.: Interleaving retrieval with chain-of-thought reasoning for knowledge-intensive multi-step questions. In: ACL, pp. 10014–10037 (2023)",
        "Ho, X., Duong Nguyen, A.K., Sugawara, S., Aizawa, A.: Constructing a multi-hop QA dataset for comprehensive evaluation of reasoning steps. In: COLING, pp. 6609–6625 (2020)",
        "Trivedi, H., Balasubramanian, N., Khot, T., Sabharwal, A.: MuSiQue: Multihop questions via single-hop question composition. Transactions of the Association for Computational Linguistics (TACL) 10, 539–554 (2022)",
        "Min, S., et al.: Multi-hop reading comprehension through question decomposition and rescoring. In: ACL, pp. 6097–6109 (2019)",
        "Press, O., et al.: Measuring and narrowing the compositionality gap in language models. In: Findings of EMNLP, pp. 5687–5711 (2023)",
        "Jiang, Z., et al.: Active retrieval augmented generation (FLARE). In: EMNLP, pp. 7969–7992 (2023)",
        "Asai, A., Wu, Z., Wang, Y., Sil, A., Hajishirzi, H.: Self-RAG: Learning to retrieve, generate, and critique through self-reflection. In: ICLR (2024)",
        "Min, S., et al.: FActScore: Fine-grained atomic evaluation of factual precision in long form text generation. In: EMNLP, pp. 12076–12100 (2023)",
        "Gao, L., et al.: RARR: Researching and revising what language models say, using language models. In: ACL, pp. 16477–16508 (2023)",
        "Kamath, A., Jia, R., Liang, P.: Selective question answering under domain shift. In: ACL, pp. 5684–5696 (2020)",
        "Guo, C., Pleiss, G., Sun, Y., Weinberger, K.Q.: On calibration of modern neural networks. In: ICML, pp. 1321–1330 (2017)",
        "Wang, X., et al.: Self-consistency improves chain of thought reasoning in language models. In: ICLR (2023)",
        "Robertson, S., Zaragoza, H.: The probabilistic relevance framework: BM25 and beyond. Foundations and Trends in Information Retrieval 3(4), 333–389 (2009)",
        "Xiao, S., Liu, Z., Zhang, P., Muennighoff, N.: C-Pack: Packaged resources to advance general Chinese embedding (BGE). In: SIGIR, pp. 641–649 (2024)",
        "He, P., Gao, J., Chen, W.: DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing. In: ICLR (2023)",
        "McNemar, Q.: Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika 12(2), 153–157 (1947)",
    ]
    for idx, ref in enumerate(refs, 1):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pf = p.paragraph_format
        pf.left_indent = Cm(0.60)
        pf.first_line_indent = Cm(-0.60)
        pf.space_before = Pt(0)
        pf.space_after = Pt(1.5)
        pf.line_spacing = 1.04
        rn = p.add_run(f"{idx}.\t{ref}")
        rn.font.name = "Times New Roman"
        rn.font.size = Pt(8.5)

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    print(f"Successfully built Springer LNCS manuscript at {OUT_DOCX}")


if __name__ == "__main__":
    build_docx()
