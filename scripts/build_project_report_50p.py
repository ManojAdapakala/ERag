"""Two-pass builder targeting EXACT 50 pages of main project content (excluding preliminary pages).

Enforces A4 Portrait orientation, Times New Roman 12pt body at 1.5 line spacing,
14.5pt bold section headings, bottom-right main body numbering restarting at 1,
preserved GITA borders/logos/watermarks, and per-chapter page accounting.
"""
import argparse
import json
import os
import re
import subprocess
import sys

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
import pypdf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report_chapters import ABSTRACT_TEXT, ACRONYMS, CHAPTERS, INDEX_TERMS, REFERENCES, TARGET_CHAPTER_PAGES

TEMPLATE_PATH = r"d:\erag\research\paper\Project Report Format.docx"
OUT_DOCX = r"d:\erag\research\paper\Project_Report_ERAG_Adaptive_50Pages.docx"
OUT_PDF = r"d:\erag\research\paper\Project_Report_ERAG_Adaptive_50Pages.pdf"
PAGE_MAP_JSON = r"d:\erag\research\paper\_page_map.json"


def has_drawing_or_pict(p) -> bool:
    return any(el.tag.endswith("drawing") or el.tag.endswith("pict") for el in p._p.iter())


def has_sect_pr(p) -> bool:
    pPr = p._p.pPr
    return pPr is not None and pPr.sectPr is not None


def remove_paragraph(p):
    elem = p._p
    parent = elem.getparent()
    if parent is not None:
        parent.remove(elem)


def set_cell_shading(cell, hex_color: str):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=50, bottom=50, left=70, right=70):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color="94A3B8", sz="4"):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:left w:val="none"/>'
        f'  <w:right w:val="none"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        f'  <w:insideV w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_page_break_before_anchor(doc, anchor_p):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run()
    r.add_break(docx.enum.text.WD_BREAK.PAGE)
    anchor_p._p.addprevious(p._p)
    return p


def style_run(run, name="Times New Roman", size_pt=12.0, bold=False, italic=False, color_rgb=(0x11, 0x18, 0x27)):
    run.font.name = name
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color_rgb is not None:
        run.font.color.rgb = RGBColor(*color_rgb)


def insert_before(doc, anchor_p, text="", align=WD_ALIGN_PARAGRAPH.JUSTIFY,
                  line_spacing=1.5, space_before=0.0, space_after=6.0,
                  keep_with_next=False, left_indent=0.0, first_line_indent=0.0):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.line_spacing = line_spacing
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.keep_with_next = keep_with_next
    if left_indent:
        pf.left_indent = Inches(left_indent)
    if first_line_indent:
        pf.first_line_indent = Inches(first_line_indent)
    if text:
        r = p.add_run(text)
        style_run(r)
    anchor_p._p.addprevious(p._p)
    return p


def add_chapter_elements(doc, anchor_p, elements, line_spacing=1.5, body_pt=12.0, fig_scale=1.0):
    for item in elements:
        kind = item[0]
        if kind == "h1":
            p = insert_before(doc, anchor_p, item[1], align=WD_ALIGN_PARAGRAPH.LEFT,
                              line_spacing=1.25, space_before=12.0, space_after=5.0, keep_with_next=True)
            style_run(p.runs[0], name="Times New Roman", size_pt=14.5, bold=True, color_rgb=(0x0F, 0x29, 0x4A))
        elif kind == "p":
            p = insert_before(doc, anchor_p, item[1], align=WD_ALIGN_PARAGRAPH.JUSTIFY,
                              line_spacing=line_spacing, space_before=0.0, space_after=6.0)
            style_run(p.runs[0], name="Times New Roman", size_pt=body_pt, color_rgb=(0x11, 0x18, 0x27))
        elif kind == "bullet":
            _, lead, body = item
            p = insert_before(doc, anchor_p, "", align=WD_ALIGN_PARAGRAPH.JUSTIFY,
                              line_spacing=line_spacing, space_before=1.5, space_after=5.0,
                              left_indent=0.28, first_line_indent=-0.16)
            r_bul = p.add_run("\u2022  ")
            style_run(r_bul, name="Times New Roman", size_pt=body_pt, bold=True, color_rgb=(0x1B, 0x36, 0x5D))
            r_lead = p.add_run(lead + " ")
            style_run(r_lead, name="Times New Roman", size_pt=body_pt, bold=True, color_rgb=(0x0F, 0x17, 0x2A))
            r_body = p.add_run(body)
            style_run(r_body, name="Times New Roman", size_pt=body_pt, color_rgb=(0x11, 0x18, 0x27))
        elif kind == "eq":
            formula, eq_num = item[1]
            p = insert_before(doc, anchor_p, "", align=WD_ALIGN_PARAGRAPH.CENTER,
                              line_spacing=1.25, space_before=6.0, space_after=7.0)
            p.paragraph_format.left_indent = Inches(0.20)
            p.paragraph_format.right_indent = Inches(0.20)
            r_f = p.add_run(formula + "      ")
            style_run(r_f, name="Cambria Math", size_pt=10.2, italic=True, color_rgb=(0x0F, 0x17, 0x2A))
            r_n = p.add_run(eq_num)
            style_run(r_n, name="Times New Roman", size_pt=11.0, bold=True, color_rgb=(0x1B, 0x36, 0x5D))
        elif kind == "code":
            _, title, lines = item
            pt = insert_before(doc, anchor_p, title, align=WD_ALIGN_PARAGRAPH.LEFT,
                               line_spacing=1.15, space_before=7.0, space_after=3.0, keep_with_next=True)
            style_run(pt.runs[0], name="Times New Roman", size_pt=11.0, bold=True, color_rgb=(0x0F, 0x29, 0x4A))
            tbl = doc.add_table(rows=1, cols=1)
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            cell = tbl.rows[0].cells[0]
            cell.width = Inches(6.65)
            set_cell_shading(cell, "F8FAFC")
            set_cell_margins(cell, top=80, bottom=80, left=130, right=110)
            tcPr = cell._tc.get_or_add_tcPr()
            tcPr.append(parse_xml(
                f'<w:tcBorders {nsdecls("w")}>'
                f'  <w:left w:val="single" w:sz="18" w:space="0" w:color="1B365D"/>'
                f'  <w:top w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
                f'  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
                f'  <w:right w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
                f'</w:tcBorders>'
            ))
            cp = cell.paragraphs[0]
            cp.alignment = WD_ALIGN_PARAGRAPH.LEFT
            cp.paragraph_format.line_spacing = 1.15
            cp.paragraph_format.space_before = Pt(0)
            cp.paragraph_format.space_after = Pt(0)
            cr = cp.add_run("\n".join(lines))
            style_run(cr, name="Consolas", size_pt=8.7, color_rgb=(0x1E, 0x29, 0x3B))
            anchor_p._p.addprevious(tbl._tbl)
            insert_before(doc, anchor_p, "", space_after=2.0, line_spacing=1.0)
        elif kind == "fig":
            _, rel_path, caption, width_in = item
            p_img = insert_before(doc, anchor_p, "", align=WD_ALIGN_PARAGRAPH.CENTER,
                                  line_spacing=1.0, space_before=6.0, space_after=3.0, keep_with_next=True)
            run_img = p_img.add_run()
            run_img.add_picture(rel_path, width=Inches(min(width_in, 6.25) * fig_scale))
            p_cap = insert_before(doc, anchor_p, caption, align=WD_ALIGN_PARAGRAPH.CENTER,
                                  line_spacing=1.15, space_before=1.0, space_after=8.0)
            style_run(p_cap.runs[0], name="Times New Roman", size_pt=10.5, bold=True, color_rgb=(0x1E, 0x29, 0x3B))
        elif kind == "table":
            _, caption, headers, rows, widths = item
            p_cap = insert_before(doc, anchor_p, caption, align=WD_ALIGN_PARAGRAPH.CENTER,
                                  line_spacing=1.15, space_before=7.0, space_after=3.0, keep_with_next=True)
            style_run(p_cap.runs[0], name="Times New Roman", size_pt=10.5, bold=True, color_rgb=(0x0F, 0x29, 0x4A))

            tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            tbl.autofit = False
            set_table_borders(tbl)

            tot_w = sum(widths)
            scale = 6.65 / tot_w if tot_w else 1.0
            scaled_w = [w * scale for w in widths]

            hdr_row = tbl.rows[0]
            trPr = hdr_row._tr.get_or_add_trPr()
            trPr.append(OxmlElement("w:tblHeader"))
            trPr.append(OxmlElement("w:cantSplit"))
            for ci, h_txt in enumerate(headers):
                cell = hdr_row.cells[ci]
                cell.width = Inches(scaled_w[ci])
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                set_cell_shading(cell, "1B365D")
                set_cell_margins(cell, top=55, bottom=55, left=60, right=60)
                cp = cell.paragraphs[0]
                cp.alignment = WD_ALIGN_PARAGRAPH.CENTER if ci > 0 else WD_ALIGN_PARAGRAPH.LEFT
                cp.paragraph_format.space_before = Pt(0)
                cp.paragraph_format.space_after = Pt(0)
                cp.paragraph_format.line_spacing = 1.08
                r = cp.add_run(h_txt)
                style_run(r, name="Times New Roman", size_pt=8.7, bold=True, color_rgb=(0xFF, 0xFF, 0xFF))

            font_sz = 8.4 if len(headers) >= 8 else 9.2
            for ri, row_vals in enumerate(rows):
                row_obj = tbl.rows[ri + 1]
                row_obj._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
                bg = "F8FAFC" if ri % 2 == 1 else "FFFFFF"
                is_erag = any("E-RAG" in str(v) for v in row_vals)
                if is_erag and len(rows) == 18:
                    bg = "EFF6FF"
                for ci, val in enumerate(row_vals):
                    cell = row_obj.cells[ci]
                    cell.width = Inches(scaled_w[ci])
                    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                    set_cell_shading(cell, bg)
                    set_cell_margins(cell, top=42, bottom=42, left=55, right=55)
                    cp = cell.paragraphs[0]
                    cp.alignment = WD_ALIGN_PARAGRAPH.LEFT if (ci == 0 or len(str(val)) > 20) else WD_ALIGN_PARAGRAPH.CENTER
                    cp.paragraph_format.space_before = Pt(0)
                    cp.paragraph_format.space_after = Pt(0)
                    cp.paragraph_format.line_spacing = 1.08
                    r = cp.add_run(str(val))
                    style_run(r, name="Times New Roman", size_pt=font_sz, bold=is_erag, color_rgb=(0x11, 0x18, 0x27))

            anchor_p._p.addprevious(tbl._tbl)
            insert_before(doc, anchor_p, "", space_after=2.5, line_spacing=1.0)


def populate_simple_front_table(tbl, headers, data_rows, col_widths_in, font_pt=9.2, pad_v=30):
    while len(tbl.rows) > 1:
        tbl._tbl.remove(tbl.rows[-1]._tr)

    hdr = tbl.rows[0]
    trPr = hdr._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    trPr.append(OxmlElement("w:cantSplit"))
    for ci, txt in enumerate(headers):
        cell = hdr.cells[ci]
        cell.width = Inches(col_widths_in[ci])
        set_cell_shading(cell, "1B365D")
        set_cell_margins(cell, top=pad_v + 12, bottom=pad_v + 12, left=70, right=70)
        cp = cell.paragraphs[0]
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER if ci != 1 else WD_ALIGN_PARAGRAPH.LEFT
        cp.paragraph_format.space_before = Pt(0)
        cp.paragraph_format.space_after = Pt(0)
        cp.paragraph_format.line_spacing = 1.05
        for r in list(cp.runs):
            cp._p.remove(r._r)
        run = cp.add_run(txt)
        style_run(run, name="Times New Roman", size_pt=font_pt, bold=True, color_rgb=(0xFF, 0xFF, 0xFF))

    for ri, row_vals in enumerate(data_rows):
        row = tbl.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        bg = "F8FAFC" if ri % 2 == 1 else "FFFFFF"
        for ci, val in enumerate(row_vals):
            cell = row.cells[ci]
            cell.width = Inches(col_widths_in[ci])
            set_cell_shading(cell, bg)
            set_cell_margins(cell, top=pad_v, bottom=pad_v, left=70, right=70)
            cp = cell.paragraphs[0]
            cp.alignment = WD_ALIGN_PARAGRAPH.CENTER if ci != 1 else WD_ALIGN_PARAGRAPH.LEFT
            cp.paragraph_format.space_before = Pt(0)
            cp.paragraph_format.space_after = Pt(0)
            cp.paragraph_format.line_spacing = 1.05
            run = cp.add_run(str(val))
            is_chap = (len(row_vals) == 3 and str(row_vals[0]).startswith(("CHAPTER", "REFERENCES")))
            style_run(run, name="Times New Roman", size_pt=font_pt, bold=is_chap, color_rgb=(0x11, 0x18, 0x27))


def enforce_a4_and_footers(doc):
    """Switch all sections strictly to A4 Portrait (210mm x 297mm) and right-align footers."""
    a4_w = Inches(8.2677)
    a4_h = Inches(11.6929)
    for si, sec in enumerate(doc.sections):
        sec.page_width = a4_w
        sec.page_height = a4_h
        # Align footer paragraph bottom-right cleanly on numbered content sections (and pre-pages 3+)
        for fp in sec.footer.paragraphs:
            if fp.text.strip() or any("PAGE" in "".join(el.itertext()) for el in fp._p.iter()):
                fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT


def build_docx(output_path: str, page_map: dict | None = None,
               line_spacing: float = 1.5, body_pt: float = 12.0, fig_scale: float = 1.0):
    doc = docx.Document(TEMPLATE_PATH)
    enforce_a4_and_footers(doc)

    # 1. COVER PAGE (Preliminary Page 1)
    p0 = doc.paragraphs[0]
    for el in p0.runs[1]._r.iter():
        if el.tag.endswith("}t") and (el.text or "").strip() == "R":
            el.text = ""
    title_str = "ENHANCED RETRIEVAL-AUGMENTED GENERATION (E-RAG) FOR VERIFIED MULTI-HOP QUESTION ANSWERING"
    for el in p0.runs[2]._r.iter():
        if el.tag.endswith("}t"):
            el.text = title_str
    p0.runs[2].font.size = Pt(18.5)
    p0.runs[2].bold = True

    p8 = doc.paragraphs[8]
    for r in list(p8.runs):
        p8._p.remove(r._r)
    p8.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p8.paragraph_format.line_spacing = 1.15
    p8.paragraph_format.space_after = Pt(2)
    r8 = p8.add_run(
        "Soumya Swarup Kar        [Regd. No.]\n"
        "Saumojit Santra             [Regd. No.]\n"
        "Temburu Akhil              [Regd. No.]\n"
        "Adapakala Manoj          [Regd. No.]"
    )
    style_run(r8, name="Times New Roman", size_pt=12.5, bold=True, color_rgb=(0x32, 0x10, 0xC6))
    doc.paragraphs[9].paragraph_format.space_before = Pt(0)
    doc.paragraphs[9].paragraph_format.space_after = Pt(0)
    doc.paragraphs[11].runs[0].text = "Prof. / Dr. <Name of the Guide>"
    doc.paragraphs[12].runs[0].text = "<Designation of the Guide>"
    doc.paragraphs[14].paragraph_format.space_after = Pt(0)
    doc.paragraphs[15].paragraph_format.space_after = Pt(0)
    doc.paragraphs[17].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[17].runs[0].text = "December 2026"

    # 2. CERTIFICATE PAGE (Preliminary Page 2)
    p24 = doc.paragraphs[24]
    for r in list(p24.runs):
        p24._p.remove(r._r)
    p24.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p24.paragraph_format.line_spacing = 1.40
    rc = p24.add_run(
        "This is to certify that the major project titled \u201cEnhanced Retrieval-Augmented Generation (E-RAG) "
        "for Verified Multi-Hop Question Answering\u201d submitted by Soumya Swarup Kar, Saumojit Santra, Temburu Akhil, "
        "and Adapakala Manoj (Reg. No.: [Regd. Nos.]) is an authentic work carried out by them at GITA Autonomous "
        "College, Bhubaneswar under my guidance. The matter embodied in this project work has not been submitted earlier "
        "for the award of any degree or diploma to the best of my knowledge and belief."
    )
    style_run(rc, name="Times New Roman", size_pt=13.0, color_rgb=(0x00, 0x00, 0x00))
    doc.paragraphs[28].paragraph_format.space_after = Pt(0)

    # 3. ACKNOWLEDGEMENT PAGE (Preliminary Page 3)
    p44 = doc.paragraphs[44]
    for r in list(p44.runs):
        p44._p.remove(r._r)
    p44.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p44.paragraph_format.line_spacing = 1.30
    ack_r = p44.add_run(
        "We express our heartfelt gratitude to Prof./Dr. <Name of the Guide>, project supervisor, for invaluable "
        "guidance, technical insight, and constant encouragement throughout this research."
    )
    style_run(ack_r, name="Times New Roman", size_pt=13.0, color_rgb=(0x00, 0x00, 0x00))

    t0 = doc.tables[0]
    t0.rows[0].cells[0].paragraphs[0].text = "Soumya Swarup Kar, Saumojit Santra,"
    t0.rows[1].cells[0].paragraphs[0].text = "Temburu Akhil, Adapakala Manoj  [Regd. Nos.]"
    for r_idx in range(2):
        for run in t0.rows[r_idx].cells[0].paragraphs[0].runs:
            style_run(run, name="Times New Roman", size_pt=11.0, bold=True, color_rgb=(0x00, 0x00, 0x00))

    # 4. CAPTURE PARAGRAPH ANCHORS BEFORE PRELIMINARY BREAKS
    p57_lot = doc.paragraphs[57]
    p66 = doc.paragraphs[66]
    p70 = doc.paragraphs[70]
    p81_c1, p82_c1 = doc.paragraphs[81], doc.paragraphs[82]
    p124_c2, p125_c2 = doc.paragraphs[124], doc.paragraphs[125]
    p140_c3, p141_c3 = doc.paragraphs[140], doc.paragraphs[141]
    p150_c4, p151_c4 = doc.paragraphs[150], doc.paragraphs[151]
    p159_c5, p160_c5 = doc.paragraphs[159], doc.paragraphs[160]
    p171_c6, p172_c6 = doc.paragraphs[171], doc.paragraphs[172]
    p181_ref = doc.paragraphs[181]
    chap_keep = {x._p for x in (p81_c1, p82_c1, p124_c2, p125_c2, p140_c3, p141_c3, p150_c4, p151_c4, p159_c5, p160_c5, p171_c6, p172_c6, p181_ref)}
    chap_slice = list(doc.paragraphs[73:220])

    # Force List of Tables cleanly to its own page after List of Acronyms
    add_page_break_before_anchor(doc, p57_lot)
    populate_simple_front_table(doc.tables[2], ["No.", "Acronym", "Full Form"], ACRONYMS, [0.50, 1.30, 4.85], font_pt=9.5, pad_v=46)

    for r in list(p66.runs):
        p66._p.remove(r._r)
    p66.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p66.paragraph_format.line_spacing = 1.45
    r_abs = p66.add_run(ABSTRACT_TEXT)
    style_run(r_abs, name="Times New Roman", size_pt=12.0, color_rgb=(0x00, 0x00, 0x00))

    p70.runs[2].text = INDEX_TERMS
    style_run(p70.runs[2], name="Times New Roman", size_pt=11.5, italic=True, color_rgb=(0x11, 0x18, 0x27))

    lot_rows, lof_rows, toc_rows = [], [], []
    ch_names = {
        1: "INTRODUCTION",
        2: "LITERATURE REVIEW",
        3: "METHODOLOGY",
        4: "EXPERIMENTAL ANALYSIS",
        5: "DISCUSSION",
        6: "CONCLUSION AND FUTURE WORK",
    }
    for ch_idx in sorted(CHAPTERS.keys()):
        ch_pg = str(page_map.get("chapters", {}).get(ch_idx, "--")) if page_map else "--"
        toc_rows.append([f"CHAPTER {ch_idx}", ch_names[ch_idx], ch_pg])
        for item in CHAPTERS[ch_idx]:
            if item[0] == "h1":
                sec_title = item[1]
                sec_pg = str(page_map.get("sections", {}).get(sec_title, "--")) if page_map else "--"
                parts = sec_title.split(" ", 1)
                toc_rows.append([parts[0], parts[1] if len(parts) > 1 else sec_title, sec_pg])
            elif item[0] == "table":
                cap = item[1]
                tno = cap.split(":", 1)[0].replace("Table ", "")
                ttitle = cap.split(":", 1)[1].strip() if ":" in cap else cap
                tpg = str(page_map.get("tables", {}).get(cap, "--")) if page_map else "--"
                lot_rows.append([tno, ttitle, tpg])
            elif item[0] == "fig":
                cap = item[2]
                fno = cap.split(":", 1)[0].replace("Figure ", "")
                ftitle = cap.split(":", 1)[1].strip() if ":" in cap else cap
                fpg = str(page_map.get("figures", {}).get(cap, "--")) if page_map else "--"
                lof_rows.append([fno, ftitle, fpg])

    ref_pg = str(page_map.get("chapters", {}).get("REFERENCES", "--")) if page_map else "--"
    toc_rows.append(["REFERENCES", "IEEE CITATIONS & BIBLIOGRAPHY", ref_pg])

    populate_simple_front_table(doc.tables[3], ["Table No.", "Table Title", "Page No."], lot_rows, [0.85, 5.00, 0.80], font_pt=8.0, pad_v=16)
    populate_simple_front_table(doc.tables[4], ["Figure No.", "Figure Title", "Page No."], lof_rows, [0.85, 5.00, 0.80], font_pt=9.2, pad_v=36)
    # 70 TOC rows span cleanly across balanced preliminary TOC pages with repeating header
    populate_simple_front_table(doc.tables[5], ["Chapter", "Title", "Page No."], toc_rows, [1.20, 4.65, 0.80], font_pt=8.8, pad_v=18)

    # 5. CLEAR TEMPLATE PLACEHOLDERS & CONFIGURE CHAPTER DIVIDERS (Main Body 1-50)
    to_remove = []
    for p in chap_slice:
        if p._p in chap_keep:
            continue
        if has_sect_pr(p) or has_drawing_or_pict(p):
            continue
        to_remove.append(p)
    for p in to_remove:
        remove_paragraph(p)

    dividers = [
        (p81_c1, p82_c1, "CHAPTER - 1", "INTRODUCTION"),
        (p124_c2, p125_c2, "CHAPTER - 2", "LITERATURE REVIEW"),
        (p140_c3, p141_c3, "CHAPTER - 3", "METHODOLOGY"),
        (p150_c4, p151_c4, "CHAPTER - 4", "EXPERIMENTAL ANALYSIS"),
        (p159_c5, p160_c5, "CHAPTER - 5", "DISCUSSION"),
        (p171_c6, p172_c6, "CHAPTER - 6", "CONCLUSION AND FUTURE WORK"),
    ]
    for ci_idx, (top_p, sub_p, top_txt, sub_txt) in enumerate(dividers):
        if ci_idx > 0:
            add_page_break_before_anchor(doc, top_p)
        top_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        top_p.paragraph_format.left_indent = Inches(0)
        top_p.paragraph_format.first_line_indent = Inches(0)
        top_p.paragraph_format.right_indent = Inches(0)
        top_p.paragraph_format.space_before = Pt(250)
        top_p.paragraph_format.space_after = Pt(18)
        top_p.paragraph_format.line_spacing = 1.1
        for r in list(top_p.runs):
            top_p._p.remove(r._r)
        rt = top_p.add_run(top_txt)
        style_run(rt, name="Calibri", size_pt=40.0, bold=True, color_rgb=(0x0F, 0x29, 0x4A))

        sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        sub_p.paragraph_format.left_indent = Inches(0)
        sub_p.paragraph_format.first_line_indent = Inches(0)
        sub_p.paragraph_format.right_indent = Inches(0)
        sub_p.paragraph_format.space_before = Pt(0)
        sub_p.paragraph_format.space_after = Pt(0)
        sub_p.paragraph_format.line_spacing = 1.15
        for r in list(sub_p.runs):
            sub_p._p.remove(r._r)
        rs = sub_p.add_run(sub_txt)
        style_run(rs, name="Calibri", size_pt=36.0, bold=True, color_rgb=(0x00, 0x00, 0x00))

    add_page_break_before_anchor(doc, p181_ref)
    p181_ref.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p181_ref.paragraph_format.left_indent = Inches(0)
    p181_ref.paragraph_format.first_line_indent = Inches(0)
    p181_ref.paragraph_format.right_indent = Inches(0)
    p181_ref.paragraph_format.space_before = Pt(260)
    p181_ref.paragraph_format.space_after = Pt(0)
    for r in list(p181_ref.runs):
        p181_ref._p.remove(r._r)
    r_ref_hdr = p181_ref.add_run("REFERENCES")
    style_run(r_ref_hdr, name="Calibri", size_pt=40.0, bold=True, color_rgb=(0x0F, 0x29, 0x4A))

    anchors = [
        (1, p124_c2),
        (2, p140_c3),
        (3, p150_c4),
        (4, p159_c5),
        (5, p171_c6),
        (6, p181_ref),
    ]
    for ch_idx, next_top_p in anchors:
        prev_elem = next_top_p._p.getprevious()
        dummy_p = insert_before(doc, next_top_p, "", space_after=0.0, line_spacing=1.0)
        prev_elem.addprevious(dummy_p._p)
        add_page_break_before_anchor(doc, dummy_p)
        add_chapter_elements(doc, dummy_p, CHAPTERS[ch_idx],
                             line_spacing=line_spacing, body_pt=body_pt, fig_scale=fig_scale)
        remove_paragraph(dummy_p)

    # Insert References on Page after REFERENCES divider page
    last_p = doc.paragraphs[-1]
    add_page_break_before_anchor(doc, last_p)
    for ref_txt in REFERENCES:
        pr = insert_before(doc, last_p, ref_txt, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
                           line_spacing=1.12, space_before=0.0, space_after=2.6,
                           left_indent=0.38, first_line_indent=-0.38)
        style_run(pr.runs[0], name="Times New Roman", size_pt=9.8, color_rgb=(0x11, 0x18, 0x27))

    last_p.paragraph_format.space_before = Pt(0)
    last_p.paragraph_format.space_after = Pt(0)
    last_p.paragraph_format.line_spacing = 1.0

    doc.save(output_path)


def export_pdf_fast(docx_path: str, pdf_out: str):
    """Export .docx to .pdf via Word COM ExportAsFixedFormat cleanly."""
    ps_script = rf'''
$word = $null
$doc = $null
try {{
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $doc = $word.Documents.Open("{os.path.abspath(docx_path)}", $false, $true, $false)
    $doc.ExportAsFixedFormat("{os.path.abspath(pdf_out)}", 17)
}} finally {{
    if ($doc -ne $null) {{ $doc.Close($false) }}
    if ($word -ne $null) {{ $word.Quit() }}
}}
'''
    ps_file = os.path.join(os.path.dirname(docx_path), "_export_pdf.ps1")
    with open(ps_file, "w", encoding="utf-8") as f:
        f.write(ps_script)
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", ps_file], check=True)


def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("\n", " ")).strip()


def extract_page_map_from_pdf(pdf_path: str) -> dict:
    """Measure preliminary pages, exact per-chapter spans, and TOC/LOT/LOF coordinates."""
    reader = pypdf.PdfReader(pdf_path)
    total = len(reader.pages)
    page_texts = [normalize_ws(p.extract_text() or "") for p in reader.pages]

    ch1_idx = next((i for i, t in enumerate(page_texts) if "CHAPTER - 1 INTRODUCTION" in t), 8)
    prelim_pages = ch1_idx
    main_pages = total - ch1_idx

    def disp_num(pdf_idx: int) -> int:
        return (pdf_idx - ch1_idx) + 1

    res = {
        "total_pdf_pages": total,
        "prelim_pages": prelim_pages,
        "main_content_pages": main_pages,
        "chapters": {},
        "chapter_spans": {},
        "sections": {},
        "tables": {},
        "figures": {},
    }
    body_indices = range(ch1_idx, total)

    ch_order = [(1, "CHAPTER - 1"), (2, "CHAPTER - 2"), (3, "CHAPTER - 3"),
                (4, "CHAPTER - 4"), (5, "CHAPTER - 5"), (6, "CHAPTER - 6"), ("REFERENCES", "REFERENCES")]
    for k, pat in ch_order:
        for i in body_indices:
            if pat in page_texts[i]:
                res["chapters"][k] = disp_num(i)
                break

    for idx_k, (k, _) in enumerate(ch_order):
        start_pg = res["chapters"].get(k)
        if start_pg is None:
            continue
        if idx_k + 1 < len(ch_order):
            next_k = ch_order[idx_k + 1][0]
            end_pg = res["chapters"].get(next_k, main_pages + 1) - 1
        else:
            end_pg = main_pages
        res["chapter_spans"][k] = end_pg - start_pg + 1

    for ch_idx in sorted(CHAPTERS):
        for item in CHAPTERS[ch_idx]:
            if item[0] == "h1":
                sec = item[1]
                short = normalize_ws(sec)[:40]
                for i in body_indices:
                    if short in page_texts[i]:
                        res["sections"][sec] = disp_num(i)
                        break
            elif item[0] == "table":
                cap = item[1]
                short = normalize_ws(cap)[:36]
                for i in body_indices:
                    if short in page_texts[i]:
                        res["tables"][cap] = disp_num(i)
                        break
            elif item[0] == "fig":
                cap = item[2]
                short = normalize_ws(cap)[:36]
                for i in body_indices:
                    if short in page_texts[i]:
                        res["figures"][cap] = disp_num(i)
                        break
    return res


def print_budget_report(pmap: dict):
    print(f"Preliminary Pages : {pmap['prelim_pages']} (excluded from 50-page main body)")
    print(f"Main Body Pages   : {pmap['main_content_pages']} (TARGET = 50)")
    print(f"Total PDF Pages   : {pmap['total_pdf_pages']}")
    print("Per-Chapter Breakdown (Start Disp Page | Span Actual vs Target):")
    for k, tgt in TARGET_CHAPTER_PAGES.items():
        st = pmap["chapters"].get(k, "?")
        sp = pmap["chapter_spans"].get(k, 0)
        delta = sp - tgt
        sign = f"+{delta}" if delta > 0 else str(delta)
        print(f"  {str(k):12s}: start={str(st):>2s}  span={sp:2d} / target={tgt:2d}  (diff={sign})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--line-spacing", type=float, default=1.5)
    parser.add_argument("--body-pt", type=float, default=12.0)
    parser.add_argument("--fig-scale", type=float, default=1.0)
    parser.add_argument("--single-pass", action="store_true")
    args = parser.parse_args()

    print(f"[Pass 1] Building A4 draft (ls={args.line_spacing}, pt={args.body_pt})...", flush=True)
    build_docx(OUT_DOCX, page_map=None, line_spacing=args.line_spacing, body_pt=args.body_pt, fig_scale=args.fig_scale)
    export_pdf_fast(OUT_DOCX, OUT_PDF)
    pmap = extract_page_map_from_pdf(OUT_PDF)
    print_budget_report(pmap)

    if args.single_pass:
        return

    print("\n[Pass 2] Injecting verified page numbers into TOC, List of Tables, List of Figures...", flush=True)
    build_docx(OUT_DOCX, page_map=pmap, line_spacing=args.line_spacing, body_pt=args.body_pt, fig_scale=args.fig_scale)
    export_pdf_fast(OUT_DOCX, OUT_PDF)
    pmap2 = extract_page_map_from_pdf(OUT_PDF)
    with open(PAGE_MAP_JSON, "w", encoding="utf-8") as f:
        json.dump(pmap2, f, indent=2)
    print("\n[Pass 2] FINAL VERIFIED REPORT:")
    print_budget_report(pmap2)


if __name__ == "__main__":
    main()
