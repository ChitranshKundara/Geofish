"""Build the paper DOCX from docs/PAPER.md.

The markdown is deliberately small: headings, paragraphs, bullet and numbered
items, pipe tables, images, and bold/italic inline text. That is enough for the
manuscript and keeps the source readable.

Usage
-----
python docs/build_paper_docx.py

Requires python-docx and Pillow.
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "docs" / "PAPER.md"
OUT = ROOT / "docs" / "GeoFish_AI_Report.docx"

BODY_FONT = "Times New Roman"
BODY_SIZE = 11
CAPTION_SIZE = 9
TABLE_SIZE = 8.5
ACCENT = RGBColor(0x1F, 0x2F, 0x45)


def set_run_font(run, size=BODY_SIZE, bold=None, italic=None, color=None):
    run.font.name = BODY_FONT
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), BODY_FONT)


INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*)")


def add_inline(paragraph, text, size=BODY_SIZE, color=None, bold=False):
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            set_run_font(run, size, bold=True, color=color)
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            run = paragraph.add_run(part[1:-1])
            set_run_font(run, size, bold=bold, italic=True, color=color)
        else:
            run = paragraph.add_run(part)
            set_run_font(run, size, bold=bold, color=color)


def body_paragraph(doc, text, indent_first=True):
    p = doc.add_paragraph()
    fmt = p.paragraph_format
    fmt.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    fmt.space_before = Pt(0)
    fmt.space_after = Pt(6)
    fmt.line_spacing = 1.15
    if indent_first:
        fmt.first_line_indent = Cm(0.5)
    add_inline(p, text)
    return p


def heading(doc, text, level):
    p = doc.add_paragraph()
    fmt = p.paragraph_format
    fmt.keep_with_next = True
    fmt.space_before = Pt(14 if level == 1 else 10)
    fmt.space_after = Pt(6)
    fmt.line_spacing = 1.0
    size = {1: 13, 2: 11.5, 3: 11}[level]
    run = p.add_run(text)
    set_run_font(run, size, bold=True, color=ACCENT)
    # keep Word's outline structure usable without relying on theme styles
    p.style = doc.styles["Heading 1" if level == 1 else ("Heading 2" if level == 2 else "Heading 3")]
    for r in p.runs:
        set_run_font(r, size, bold=True, color=ACCENT)
    return p


def bullet(doc, text):
    p = doc.add_paragraph(style="List Bullet")
    fmt = p.paragraph_format
    fmt.space_before = Pt(0)
    fmt.space_after = Pt(3)
    fmt.line_spacing = 1.15
    fmt.left_indent = Cm(0.9)
    fmt.first_line_indent = Cm(-0.4)
    add_inline(p, text)
    return p


def numbered(doc, text):
    p = doc.add_paragraph()
    fmt = p.paragraph_format
    fmt.space_before = Pt(0)
    fmt.space_after = Pt(3)
    fmt.line_spacing = 1.15
    fmt.left_indent = Cm(0.9)
    fmt.first_line_indent = Cm(-0.5)
    fmt.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_inline(p, text)
    return p


def caption(doc, text):
    p = doc.add_paragraph()
    fmt = p.paragraph_format
    fmt.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fmt.space_before = Pt(3)
    fmt.space_after = Pt(10)
    fmt.line_spacing = 1.0
    fmt.keep_with_next = True
    add_inline(p, text, size=CAPTION_SIZE)
    return p


def figure(doc, path, alt):
    full = ROOT / "docs" / path
    with Image.open(full) as im:
        w, h = im.size
    width = Cm(9.2) if h / w > 1.25 else Cm(16.0)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.keep_with_next = True
    run = p.add_run()
    run.add_picture(str(full), width=width)


def shade(cell, hex_fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


def repeat_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def set_cell_margins(table, top=40, bottom=40, left=70, right=70):
    tbl_pr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for side, value in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), str(value))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tbl_pr.append(mar)


NUMERIC = re.compile(r"^[<>]?[-+]?[\d.,]+%?(\s*[-+]\s*[\d.,]+)?$")


def add_table(doc, rows):
    header, body = rows[0], rows[1:]
    ncols = len(header)
    table = doc.add_table(rows=1, cols=ncols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    set_cell_margins(table)

    size = 8.0 if ncols >= 7 else TABLE_SIZE
    widths = []
    if ncols <= 3:
        widths = [0.46, 0.54] if ncols == 2 else [0.40, 0.30, 0.30]
    elif ncols == 4:
        widths = [0.34] + [0.22] * 3
    elif ncols >= 7:
        widths = [0.14] + [0.86 / (ncols - 1)] * (ncols - 1)
    else:
        widths = [0.26] + [0.74 / (ncols - 1)] * (ncols - 1)

    hdr = table.rows[0]
    repeat_header(hdr)
    for j, text in enumerate(header):
        cell = hdr.cells[j]
        cell.width = Cm(16.0 * widths[j])
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        add_inline(p, text, size=size, bold=True)
        shade(cell, "DCE6F1")

    for row in body:
        cells = table.add_row().cells
        for j, text in enumerate(row):
            if j >= ncols:
                continue
            cells[j].width = Cm(16.0 * widths[j])
            p = cells[j].paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.alignment = (WD_ALIGN_PARAGRAPH.RIGHT if NUMERIC.match(text.strip())
                           else WD_ALIGN_PARAGRAPH.LEFT)
            add_inline(p, text, size=size)

    # keep a short table on a single page and attached to its caption
    if len(rows) <= 14:
        for row in table.rows:
            tr_pr = row._tr.get_or_add_trPr()
            tr_pr.append(OxmlElement("w:cantSplit"))
            if row is not table.rows[-1]:
                for cell in row.cells:
                    for p in cell.paragraphs:
                        p.paragraph_format.keep_with_next = True

    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for text, field in (("Page ", None), (None, "PAGE"), (" of ", None), (None, "NUMPAGES")):
        if field:
            run = p.add_run()
            set_run_font(run, 9)
            fld_begin = OxmlElement("w:fldChar")
            fld_begin.set(qn("w:fldCharType"), "begin")
            instr = OxmlElement("w:instrText")
            instr.set(qn("xml:space"), "preserve")
            instr.text = f" {field} "
            fld_end = OxmlElement("w:fldChar")
            fld_end.set(qn("w:fldCharType"), "end")
            run._r.append(fld_begin)
            run._r.append(instr)
            run._r.append(fld_end)
        else:
            run = p.add_run(text)
            set_run_font(run, 9)


def parse(path: Path):
    lines = path.read_text(encoding="utf-8").splitlines()
    blocks = []
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip() or line.strip() == "---":
            i += 1
            continue
        if line.startswith("# "):
            blocks.append(("title", line[2:].strip()))
            i += 1
        elif line.startswith("#### "):
            blocks.append(("h3", line[5:].strip()))
            i += 1
        elif line.startswith("### "):
            blocks.append(("h2", line[4:].strip()))
            i += 1
        elif line.startswith("## "):
            blocks.append(("h1", line[3:].strip()))
            i += 1
        elif line.startswith("@"):
            blocks.append(("meta", line[1:].strip()))
            i += 1
        elif line.startswith("!["):
            m = re.match(r"!\[(.*?)\]\((.*?)\)", line)
            blocks.append(("figure", (m.group(2), m.group(1))))
            i += 1
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                raw = lines[i].strip().strip("|")
                cells = [c.strip() for c in raw.split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                    rows.append(cells)
                i += 1
            if rows:
                blocks.append(("table", rows))
        elif line.startswith("- "):
            blocks.append(("bullet", line[2:].strip()))
            i += 1
        elif re.match(r"^\d+\.\s", line):
            blocks.append(("numbered", line.strip()))
            i += 1
        elif line.startswith("**Table ") or line.startswith("**Figure "):
            blocks.append(("caption", line.strip()))
            i += 1
        else:
            parts = [line.strip()]
            i += 1
            while i < len(lines):
                nxt = lines[i]
                if (not nxt.strip() or nxt.startswith("#") or nxt.startswith("|")
                        or nxt.startswith("![") or nxt.startswith("- ")
                        or nxt.startswith("@") or re.match(r"^\d+\.\s", nxt)
                        or nxt.startswith("**Table ") or nxt.startswith("**Figure ")
                        or nxt.strip() == "---"):
                    break
                parts.append(nxt.strip())
                i += 1
            blocks.append(("para", " ".join(parts)))
    return blocks


def main() -> None:
    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.4)
    section.bottom_margin = Cm(2.4)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(2.5)

    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(BODY_SIZE)
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_after = Pt(6)
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), BODY_FONT)

    page_number_footer(section)

    meta_count = 0
    for kind, value in parse(SRC):
        if kind == "title":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(8)
            p.paragraph_format.line_spacing = 1.1
            run = p.add_run(value)
            set_run_font(run, 17, bold=True, color=ACCENT)
        elif kind == "meta":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(2 if meta_count == 0 else 16)
            p.paragraph_format.line_spacing = 1.0
            run = p.add_run(value)
            set_run_font(run, 11.5 if meta_count == 0 else 10.5,
                         bold=meta_count == 0, color=RGBColor(0x40, 0x53, 0x6B))
            meta_count += 1
        elif kind == "h1":
            heading(doc, value, 1)
        elif kind == "h2":
            heading(doc, value, 2)
        elif kind == "h3":
            heading(doc, value, 3)
        elif kind == "figure":
            figure(doc, value[0], value[1])
        elif kind == "caption":
            caption(doc, value)
        elif kind == "table":
            add_table(doc, value)
        elif kind == "bullet":
            bullet(doc, value)
        elif kind == "numbered":
            numbered(doc, value)
        else:
            body_paragraph(doc, value)

    doc.save(OUT)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
