"""Build the paper PDF from docs/PAPER.md.

This is the print companion to build_paper_docx.py. It parses the same
markdown subset and typesets it with ReportLab, which avoids depending on
an office suite being installed.

Usage
-----
python docs/build_paper_pdf.py

Requires reportlab (pip install reportlab).
"""

from __future__ import annotations

import re
from pathlib import Path

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image as RLImage,
    KeepTogether,
    LongTable,
    PageTemplate,
    Paragraph,
    Spacer,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "docs" / "PAPER.md"
OUT = ROOT / "docs" / "GeoFish_AI_Report.pdf"

FONT_DIR = Path("C:/Windows/Fonts")
ACCENT = colors.HexColor("#1F2F45")
RULE = colors.HexColor("#9AA7B8")
HEADER_FILL = colors.HexColor("#DCE6F1")

for name, file in (
    ("TimesNewRoman", "times.ttf"),
    ("TimesNewRoman-Bold", "timesbd.ttf"),
    ("TimesNewRoman-Italic", "timesi.ttf"),
    ("TimesNewRoman-BoldItalic", "timesbi.ttf"),
):
    pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / file)))

pdfmetrics.registerFontFamily(
    "TimesNewRoman",
    normal="TimesNewRoman",
    bold="TimesNewRoman-Bold",
    italic="TimesNewRoman-Italic",
    boldItalic="TimesNewRoman-BoldItalic",
)

BODY = ParagraphStyle(
    "Body",
    fontName="TimesNewRoman",
    fontSize=11,
    leading=15,
    alignment=TA_JUSTIFY,
    firstLineIndent=12,
    spaceAfter=6,
)
BODY_NOINDENT = ParagraphStyle("BodyNoIndent", parent=BODY, firstLineIndent=0)
TITLE = ParagraphStyle(
    "Title",
    fontName="TimesNewRoman-Bold",
    fontSize=17,
    leading=22,
    alignment=TA_CENTER,
    textColor=ACCENT,
    spaceAfter=10,
)
AUTHOR = ParagraphStyle(
    "Author",
    fontName="TimesNewRoman-Bold",
    fontSize=11.5,
    leading=14,
    alignment=TA_CENTER,
    textColor=colors.HexColor("#40536B"),
    spaceAfter=2,
)
DATE = ParagraphStyle(
    "Date",
    fontName="TimesNewRoman",
    fontSize=10.5,
    leading=14,
    alignment=TA_CENTER,
    textColor=colors.HexColor("#40536B"),
    spaceAfter=16,
)
H1 = ParagraphStyle(
    "H1",
    fontName="TimesNewRoman-Bold",
    fontSize=13,
    leading=17,
    textColor=ACCENT,
    spaceBefore=14,
    spaceAfter=6,
    keepWithNext=1,
)
H2 = ParagraphStyle(
    "H2",
    fontName="TimesNewRoman-Bold",
    fontSize=11.5,
    leading=15,
    textColor=ACCENT,
    spaceBefore=10,
    spaceAfter=5,
    keepWithNext=1,
)
H3 = ParagraphStyle(
    "H3",
    fontName="TimesNewRoman-Bold",
    fontSize=11,
    leading=14,
    textColor=ACCENT,
    spaceBefore=8,
    spaceAfter=4,
    keepWithNext=1,
)
BULLET = ParagraphStyle(
    "Bullet",
    parent=BODY,
    firstLineIndent=0,
    leftIndent=18,
    bulletIndent=6,
    spaceAfter=3,
)
NUMBERED = ParagraphStyle(
    "Numbered",
    parent=BODY,
    firstLineIndent=0,
    leftIndent=22,
    spaceAfter=3,
)
CAPTION = ParagraphStyle(
    "Caption",
    fontName="TimesNewRoman",
    fontSize=9,
    leading=11.5,
    alignment=TA_CENTER,
    spaceBefore=3,
    spaceAfter=10,
)
REFERENCE = ParagraphStyle(
    "Reference",
    parent=BODY,
    firstLineIndent=-16,
    leftIndent=16,
    spaceAfter=4,
)


def md_inline(text: str) -> str:
    """Convert the small inline subset to ReportLab markup."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", text)
    return text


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
    # a table or figure caption and its object must move together, so pair
    # them up front
    merged = []
    i = 0
    while i < len(blocks):
        if (blocks[i][0] == "caption" and i + 1 < len(blocks)
                and blocks[i + 1][0] == "table"):
            merged.append(("captioned_table", (blocks[i][1], blocks[i + 1][1])))
            i += 2
        elif (blocks[i][0] == "figure" and i + 1 < len(blocks)
                and blocks[i + 1][0] == "caption"):
            merged.append(("captioned_figure",
                           (blocks[i][1][0], blocks[i][1][1], blocks[i + 1][1])))
            i += 2
        else:
            merged.append(blocks[i])
            i += 1
    return merged


NUMERIC = re.compile(r"^[<>]?[-+]?[\d.,]+%?(\s*[-+]\s*[\d.,]+)?$")


def column_widths(header: list[str]) -> list[float]:
    width = 16.0 * cm
    ncols = len(header)
    if header[0].strip() == "#" and ncols >= 3:
        first, second = 0.8 * cm, 3.0 * cm
        rest = (width - first - second) / (ncols - 2)
        return [first, second] + [rest] * (ncols - 2)
    if ncols == 2:
        fractions = [0.44, 0.56]
    elif ncols == 3:
        fractions = [0.40, 0.30, 0.30]
    elif ncols == 4:
        fractions = [0.34] + [0.22] * 3
    elif ncols >= 7:
        fractions = [0.24] + [0.76 / (ncols - 1)] * (ncols - 1)
    else:
        fractions = [0.26] + [0.74 / (ncols - 1)] * (ncols - 1)
    return [width * f for f in fractions]


def build_table(rows):
    header, body = rows[0], rows[1:]
    ncols = len(header)
    size = 8.0 if ncols >= 7 else 8.5
    cell = ParagraphStyle(
        "Cell",
        fontName="TimesNewRoman",
        fontSize=size,
        leading=size * 1.25,
        alignment=TA_LEFT,
    )
    cell_right = ParagraphStyle("CellRight", parent=cell, alignment=TA_RIGHT)
    cell_head = ParagraphStyle("CellHead", parent=cell, alignment=TA_CENTER)

    data = [[Paragraph(md_inline(t), cell_head) for t in header]]
    right_cols = [False] * ncols
    for row in body:
        # a column is numeric if every non-empty body cell looks numeric
        for j, text in enumerate(row[:ncols]):
            if text.strip() and not NUMERIC.match(text.strip()):
                right_cols[j] = right_cols[j] or True
        data.append([
            Paragraph(md_inline(t), cell_right if NUMERIC.match(t.strip()) else cell)
            for t in row[:ncols]
        ])

    table = LongTable(data, colWidths=column_widths(header), repeatRows=1, hAlign="CENTER")
    style = [
        ("GRID", (0, 0), (-1, -1), 0.4, RULE),
        ("BACKGROUND", (0, 0), (-1, 0), HEADER_FILL),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]
    table.setStyle(TableStyle(style))
    return table


def build_figure(path: Path):
    with Image.open(path) as im:
        w, h = im.size
    width = 9.2 * cm if h / w > 1.25 else 16.0 * cm
    height = width * h / w
    if height > 17.5 * cm:
        height = 17.5 * cm
        width = height * w / h
    return RLImage(str(path), width=width, height=height)


def numbered_canvas(*args, **kwargs):
    from reportlab.pdfgen import canvas

    class NumberedCanvas(canvas.Canvas):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self._saved_page_states = []

        def showPage(self):
            self._saved_page_states.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            total = len(self._saved_page_states)
            for state in self._saved_page_states:
                self.__dict__.update(state)
                self.draw_footer(total)
                super().showPage()
            super().save()

        def draw_footer(self, total):
            self.setFont("TimesNewRoman", 9)
            self.setFillColor(colors.HexColor("#40536B"))
            self.drawCentredString(A4[0] / 2, 1.4 * cm, f"Page {self._pageNumber} of {total}")

    return NumberedCanvas(*args, **kwargs)


def main() -> None:
    doc = BaseDocTemplate(
        str(OUT),
        pagesize=A4,
        leftMargin=2.5 * cm,
        rightMargin=2.5 * cm,
        topMargin=2.4 * cm,
        bottomMargin=2.4 * cm,
        title="AI-Enabled Spatio-Temporal Monitoring and Density Mapping of "
              "Freshwater Fish Species in Indian Rivers and Ponds",
        author="Chitransh Kundara",
        subject="GeoFish-AI final report",
    )
    frame = Frame(
        doc.leftMargin,
        doc.bottomMargin,
        doc.width,
        doc.height,
        id="body",
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame])])

    story = []
    meta_count = 0
    in_references = False

    for kind, value in parse(SRC):
        if kind == "title":
            story.append(Paragraph(md_inline(value), TITLE))
        elif kind == "meta":
            story.append(Paragraph(md_inline(value), AUTHOR if meta_count == 0 else DATE))
            meta_count += 1
        elif kind == "h1":
            in_references = value.strip().lower().startswith("references")
            story.append(Paragraph(md_inline(value), H1))
        elif kind == "h2":
            story.append(Paragraph(md_inline(value), H2))
        elif kind == "h3":
            story.append(Paragraph(md_inline(value), H3))
        elif kind == "captioned_figure":
            rel, alt, caption_text = value
            flow = build_figure(ROOT / "docs" / rel)
            story.append(Spacer(1, 4))
            story.append(KeepTogether([flow, Paragraph(md_inline(caption_text), CAPTION)]))
        elif kind == "figure":
            rel, alt = value
            flow = build_figure(ROOT / "docs" / rel)
            story.append(Spacer(1, 4))
            story.append(flow)
        elif kind == "caption":
            story.append(Paragraph(md_inline(value), CAPTION))
        elif kind == "captioned_table":
            caption_text, rows = value
            flow = build_table(rows)
            group = [Paragraph(md_inline(caption_text), CAPTION), flow]
            story.append(Spacer(1, 3))
            # short tables stay on one page with their caption; the appendix
            # table is long and must be allowed to continue
            story.append(KeepTogether(group) if len(rows) <= 14 else group)
            story.append(Spacer(1, 6))
        elif kind == "table":
            story.append(Spacer(1, 3))
            story.append(build_table(value))
            story.append(Spacer(1, 6))
        elif kind == "bullet":
            story.append(Paragraph(md_inline(value), BULLET, bulletText="\u2022"))
        elif kind == "numbered":
            m = re.match(r"^(\d+)\.\s+(.*)$", value)
            story.append(
                Paragraph(md_inline(m.group(2)), NUMBERED, bulletText=f"{m.group(1)}.")
            )
        else:
            style = REFERENCE if in_references else BODY
            story.append(Paragraph(md_inline(value), style))

    doc.build(story, canvasmaker=numbered_canvas)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
