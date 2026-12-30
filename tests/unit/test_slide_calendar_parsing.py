# SPDX-License-Identifier: Apache-2.0
"""A slide's timeline as the parser writes it: the calendar, then what stands on it."""

from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

from kg_processor.adapters.files.local import LocalFileSource
from kg_processor.adapters.ocr.builtin_text import BuiltinTextOcrProvider
from kg_processor.ports.ocr import OcrOptions

NAMES = (
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"'
)
COLUMN = 100_000


def _shape(
    left: int, top: int, width: int, height: int, text: str, outline: str, fill: bool
) -> str:
    paint = '<a:solidFill><a:srgbClr val="00AA55"/></a:solidFill>' if fill else "<a:noFill/>"
    return (
        '<p:sp><p:nvSpPr><p:cNvPr id="9" name="s"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr>'
        f'<a:xfrm><a:off x="{left}" y="{top}"/><a:ext cx="{width}" cy="{height}"/></a:xfrm>'
        f'<a:prstGeom prst="{outline}"/>{paint}</p:spPr>'
        f"<p:txBody><a:p><a:r><a:t>{text}</a:t></a:r></a:p></p:txBody></p:sp>"
    )


def _calendar() -> str:
    def row(cells: list[str], height: int) -> str:
        texts = "".join(
            f"<a:tc><a:txBody><a:p><a:r><a:t>{cell}</a:t></a:r></a:p></a:txBody></a:tc>"
            for cell in cells
        )
        return f'<a:tr h="{height}">{texts}</a:tr>'

    grid = f'<a:gridCol w="{COLUMN}"/>' * 8
    quarters = [f"Q{at % 4 + 1} {2031 + at // 4}" for at in range(8)]
    return (
        '<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="2" name="t"/></p:nvGraphicFramePr>'
        f'<p:xfrm><a:off x="0" y="0"/><a:ext cx="{8 * COLUMN}" cy="700000"/></p:xfrm>'
        '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table">'
        f"<a:tbl><a:tblGrid>{grid}</a:tblGrid>{row(quarters, 100_000)}{row([''] * 8, 600_000)}"
        "</a:tbl></a:graphicData></a:graphic></p:graphicFrame>"
    )


def test_what_stands_on_a_calendar_is_written_with_its_dates(tmp_path: Path) -> None:
    deck = tmp_path / "harbour.pptx"
    shapes = (
        _calendar()
        + _shape(110_000, 200_000, 270_000, 50_000, "Dredging", "homePlate", True)
        + _shape(520_000, 400_000, 50_000, 50_000, "", "diamond", True)
        + _shape(250_000, 390_000, 260_000, 70_000, "Harbour opens", "rect", False)
    )
    with ZipFile(deck, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr(
            "ppt/slides/slide1.xml",
            f"<p:sld {NAMES}><p:cSld><p:spTree>{shapes}</p:spTree></p:cSld></p:sld>",
        )
    parsed = BuiltinTextOcrProvider().parse(LocalFileSource(deck).list_files()[0], OcrOptions())
    text = parsed.pages[0].markdown
    assert (
        "On this calendar, by the column each stands in:\n"
        "- Dredging: bar from Q2 2031 to Q4 2031\n"
        "- Harbour opens: mark at Q2 2032"
    ) in text
