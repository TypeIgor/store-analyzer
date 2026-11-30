# -*- coding: utf-8 -*-
"""Word report (.docx) generator comparing two periods.

Raw data only: tables by category, key indicators, top declines/growth.
No generated conclusion text — only what is computed from the database.
"""
import io
from datetime import date

from docx import Document
from docx.shared import Pt, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ACCENT_RGB = RGBColor(0xC8, 0x10, 0x2E)


def _shade_cell(cell, hex_color: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def _set_cell_text(cell, text: str, bold: bool = False, color: RGBColor | None = None,
                    size: int = 10, align=None):
    cell.text = ""
    p = cell.paragraphs[0]
    if align is not None:
        p.alignment = align
    run = p.add_run(text)
    run.bold = bold
    run.font.size = Pt(size)
    if color is not None:
        run.font.color.rgb = color


def _add_table(doc, headers: list[str], rows: list[list[str]], col_widths=None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"

    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        _set_cell_text(hdr_cells[i], h, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF), size=10)
        _shade_cell(hdr_cells[i], "C8102E")

    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            _set_cell_text(cells[i], str(val), size=10)

    if col_widths:
        for i, w in enumerate(col_widths):
            for row in table.rows:
                row.cells[i].width = Cm(w)

    return table


def _fmt_money(v) -> str:
    return f"{v:,.0f}".replace(",", " ")


def _fmt_pct(v) -> str:
    if v is None:
        return "—"
    return f"{v:+.1f}%"


def _category_rows(cat_df) -> list[list[str]]:
    rows = []
    for _, r in cat_df.iterrows():
        rows.append([
            r["category"],
            _fmt_money(r["revenue"]),
            f"{r['quantity']:,.0f}".replace(",", " "),
            f"{r['share_pct']:.2f}%",
        ])
    return rows


def build_comparison_docx(result: dict, label_a: str, label_b: str,
                           subtitle: str = "") -> bytes:
    """result — the output of analytics.compare_periods(). Returns the bytes of a .docx file."""
    doc = Document()

    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10)

    # ── title ──
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("STORE ANALYZER")
    run.bold = True
    run.font.size = Pt(22)
    run.font.color.rgb = ACCENT_RGB

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = sub.add_run(f"Comparison report: {label_a} vs {label_b}")
    run.bold = True
    run.font.size = Pt(14)

    if subtitle:
        sub2 = doc.add_paragraph()
        sub2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        sub2.add_run(subtitle).font.size = Pt(10)

    date_p = doc.add_paragraph()
    date_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    date_p.add_run(date.today().strftime("%d.%m.%Y")).font.size = Pt(9)

    # ── raw data for each period ──
    for label, cat_df in ((label_a, result["cat_a"]), (label_b, result["cat_b"])):
        doc.add_heading(f"RAW DATA: {label}", level=1)
        if cat_df.empty:
            doc.add_paragraph("No data for the period.")
        else:
            _add_table(
                doc,
                ["Category", "Revenue (UAH)", "Quantity (pcs)", "Share %"],
                _category_rows(cat_df),
                col_widths=[6, 4, 4, 3],
            )
        doc.add_paragraph()

    # ── key indicators ──
    doc.add_heading("COMPARISON TABLES", level=1)
    doc.add_heading("Key indicators", level=2)
    mc = result["metrics_compare"]
    rows = []
    for _, r in mc.iterrows():
        is_money = "UAH" in r["metric"]
        is_pct = "%" in r["metric"] and "Margin" in r["metric"]
        a_val = f"{r['a']:.1f}%" if is_pct else (_fmt_money(r["a"]) if is_money else f"{r['a']:,.0f}".replace(",", " "))
        b_val = f"{r['b']:.1f}%" if is_pct else (_fmt_money(r["b"]) if is_money else f"{r['b']:,.0f}".replace(",", " "))
        rows.append([r["metric"], a_val, b_val, _fmt_pct(r["change_pct"])])
    _add_table(doc, ["Indicator", label_a, label_b, "Change %"], rows, col_widths=[6, 4, 4, 3])
    doc.add_paragraph()

    # ── top declines ──
    doc.add_heading("⬇ TOP REVENUE DECLINES", level=1)
    td = result["top_decline"]
    if td.empty:
        doc.add_paragraph("No categories present in both periods.")
    else:
        rows = [
            [r["category"], _fmt_money(r["revenue_a"]), _fmt_money(r["revenue_b"]), _fmt_pct(r["change_pct"])]
            for _, r in td.iterrows()
        ]
        _add_table(doc, ["Category", f"{label_a} (UAH)", f"{label_b} (UAH)", "Change %"],
                    rows, col_widths=[6, 4, 4, 3])
    doc.add_paragraph()

    # ── top growth ──
    doc.add_heading("⬆ TOP REVENUE GROWTH", level=1)
    tg = result["top_growth"]
    if tg.empty:
        doc.add_paragraph("No growing categories.")
    else:
        rows = []
        for _, r in tg.iterrows():
            a_disp = "—" if r["revenue_a"] == 0 else _fmt_money(r["revenue_a"])
            rows.append([r["category"], a_disp, _fmt_money(r["revenue_b"]), _fmt_pct(r["change_pct"])])
        _add_table(doc, ["Category", f"{label_a} (UAH)", f"{label_b} (UAH)", "Change %"],
                    rows, col_widths=[6, 4, 4, 3])

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
