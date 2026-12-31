"""The built-in parser keeps the structure of Office, HTML and PDF documents.

Every fixture here is built in code from invented names and numbers.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest
from PIL import Image
from pypdf import PdfReader, PdfWriter

from kg_processor.adapters.files.local import LocalFileSource
from kg_processor.adapters.ocr import builtin_text
from kg_processor.adapters.ocr.builtin_text import BuiltinTextOcrProvider, read_image_bytes
from kg_processor.application.chunking import chunk_document
from kg_processor.domain.documents import InputFile, ParsedAsset, ParsedDocument, ParsedPage
from kg_processor.domain.tables import ChartData, TableData, render_chart, render_table
from kg_processor.ports.ocr import OcrOptions

P = "http://schemas.openxmlformats.org/presentationml/2006/main"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
C = "http://schemas.openxmlformats.org/drawingml/2006/chart"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
WP = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
PIC = "http://schemas.openxmlformats.org/drawingml/2006/picture"
XDR = "http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing"
S = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG = "http://schemas.openxmlformats.org/package/2006/relationships"
NS = f'xmlns:p="{P}" xmlns:a="{A}" xmlns:r="{R}" xmlns:c="{C}"'

CHART_XML = (
    f'<c:chartSpace xmlns:c="{C}" xmlns:a="{A}"><c:chart>'
    "<c:title><c:tx><c:rich><a:p><a:r><a:t>Units by region</a:t></a:r></a:p></c:rich></c:tx>"
    '</c:title><c:plotArea><c:barChart><c:barDir val="col"/>'
    "<c:ser><c:tx><c:v>2024</c:v></c:tx>"
    '<c:cat><c:strRef><c:strCache><c:ptCount val="2"/><c:pt idx="0"><c:v>East</c:v></c:pt>'
    '<c:pt idx="1"><c:v>West</c:v></c:pt></c:strCache></c:strRef></c:cat>'
    '<c:val><c:numRef><c:numCache><c:formatCode>General</c:formatCode><c:ptCount val="2"/>'
    '<c:pt idx="0"><c:v>40</c:v></c:pt><c:pt idx="1"><c:v>55</c:v></c:pt>'
    "</c:numCache></c:numRef></c:val></c:ser></c:barChart></c:plotArea></c:chart></c:chartSpace>"
)


def png_bytes(width: int = 3, height: int = 2) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (10, 20, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


def rels(*entries: tuple[str, str, str]) -> str:
    body = "".join(
        f'<Relationship Id="{rid}" Type="{REL}/{kind}" Target="{target}"/>'
        for rid, kind, target in entries
    )
    return f'<Relationships xmlns="{PKG}">{body}</Relationships>'


def sp(text_paragraphs: str, *, x: int | None, y: int | None, ph: str = "", name: str = "s") -> str:
    xfrm = (
        f'<a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="1000" cy="1000"/></a:xfrm>'
        if x is not None
        else ""
    )
    return (
        f'<p:sp><p:nvSpPr><p:cNvPr id="2" name="{name}"/><p:cNvSpPr/><p:nvPr>{ph}</p:nvPr>'
        f"</p:nvSpPr><p:spPr>{xfrm}</p:spPr><p:txBody>{text_paragraphs}</p:txBody></p:sp>"
    )


def para(*runs: str) -> str:
    return "<a:p>" + "".join(f"<a:r><a:t>{run}</a:t></a:r>" for run in runs) + "</a:p>"


def write_pptx(
    path: Path,
    slides: list[tuple[str, list[tuple[str, str, str]]]],
    parts: dict[str, str | bytes] | None = None,
) -> None:
    """Write a deck whose slides are (shape tree XML, slide relationships)."""

    presentation_rels = [
        (f"rId{i}", "slide", f"slides/slide{i}.xml") for i in range(1, len(slides) + 1)
    ]
    ids = "".join(f'<p:sldId id="{255 + i}" r:id="rId{i}"/>' for i in range(1, len(slides) + 1))
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "[Content_Types].xml",
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Default Extension="emf" ContentType="image/x-emf"/></Types>',
        )
        archive.writestr(
            "ppt/presentation.xml",
            f"<p:presentation {NS}><p:sldIdLst>{ids}</p:sldIdLst></p:presentation>",
        )
        archive.writestr("ppt/_rels/presentation.xml.rels", rels(*presentation_rels))
        for index, (tree, slide_rels) in enumerate(slides, start=1):
            archive.writestr(
                f"ppt/slides/slide{index}.xml",
                f"<p:sld {NS}><p:cSld><p:spTree>{tree}</p:spTree></p:cSld></p:sld>",
            )
            if slide_rels:
                archive.writestr(f"ppt/slides/_rels/slide{index}.xml.rels", rels(*slide_rels))
        for name, payload in (parts or {}).items():
            archive.writestr(name, payload)


def parse(path: Path) -> ParsedDocument:
    return BuiltinTextOcrProvider().parse(LocalFileSource(path).list_files()[0], OcrOptions())


def assert_exact_offsets(page: ParsedPage) -> None:
    for block in page.blocks:
        start, end = block.metadata["start_offset"], block.metadata["end_offset"]
        assert page.markdown[start:end] == block.text, block.kind


def test_slide_reads_title_first_then_shapes_by_position_with_groups_as_units(
    tmp_path: Path,
) -> None:
    group = (
        "<p:grpSp><p:nvGrpSpPr><p:cNvPr id='9' name='g'/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>"
        "<p:grpSpPr><a:xfrm><a:off x='0' y='3000000'/><a:ext cx='2000' cy='2000'/>"
        "<a:chOff x='500000' y='500000'/><a:chExt cx='1000' cy='1000'/></a:xfrm></p:grpSpPr>"
        + sp(para("Group right"), x=500900, y=500000)
        + sp(para("Group left"), x=500000, y=500000)
        + "</p:grpSp>"
    )
    tree = (
        sp(para("Bottom note"), x=0, y=6000000)
        + sp(para("Right column"), x=5000000, y=1000050)
        + sp(para("Left column"), x=100000, y=1000000)
        + group
        + sp(para("Floating"), x=None, y=None)
        + sp(para("Quarterly ", "review"), x=0, y=5000000, ph='<p:ph type="title"/>')
    )
    path = tmp_path / "order.pptx"
    write_pptx(path, [(tree, [])])

    page = parse(path).pages[0]

    assert page.markdown.split("\n") == [
        "# Quarterly review",
        "Left column",
        "Right column",
        "Group left",
        "Group right",
        "Bottom note",
        "Floating",
    ]
    assert page.blocks[0].kind == "heading"
    assert_exact_offsets(page)


def test_slide_paragraphs_join_runs_and_keep_line_breaks(tmp_path: Path) -> None:
    body = (
        "<a:p><a:r><a:t>Net </a:t></a:r><a:r><a:t>growth</a:t></a:r>"
        "<a:br/><a:r><a:t>second line</a:t></a:r></a:p>"
        "<a:p><a:fld id='{1}' type='slidenum'><a:t>7</a:t></a:fld></a:p>"
    )
    path = tmp_path / "runs.pptx"
    write_pptx(path, [(sp(body, x=0, y=0), [])])

    assert parse(path).pages[0].markdown == "Net growth\nsecond line\n7"


@pytest.mark.parametrize(
    ("runs", "expected"),
    [
        ([("118", False), ("2", True)], "118^2"),
        ([("10", False), ("6", True), (" cells", False)], "10^6 cells"),
        ([("n=40", False), ("1", True), ("2", True)], "n=40^12"),
        ([("Ask", False), ("TM", True), (" 40", False)], "AskTM 40"),
        ([("1", True), (" Excluding staff", False)], "1 Excluding staff"),
        ([("H", False), ("2", False), ("O", False)], "H2O"),
    ],
)
def test_office_runs_set_a_raised_number_off_from_what_it_follows(
    tmp_path: Path, runs: list[tuple[str, bool]], expected: str
) -> None:
    slide = "".join(
        f"<a:r><a:rPr{' baseline="30000"' if raised else ''}/><a:t>{text}</a:t></a:r>"
        for text, raised in runs
    )
    write_pptx(tmp_path / "runs.pptx", [(sp(f"<a:p>{slide}</a:p>", x=0, y=0), [])])
    align = '<w:vertAlign w:val="superscript"/>'
    word = "".join(
        f'<w:r><w:rPr>{align if raised else ""}</w:rPr><w:t xml:space="preserve">{text}</w:t></w:r>'
        for text, raised in runs
    )
    write_docx(tmp_path / "runs.docx", f"<w:p>{word}</w:p>", {})

    assert parse(tmp_path / "runs.pptx").pages[0].markdown == expected
    assert parse(tmp_path / "runs.docx").pages[0].markdown == expected


def test_placeholders_without_a_position_take_their_layouts(tmp_path: Path) -> None:
    layout = (
        f"<p:sldLayout {NS}><p:cSld><p:spTree>"
        + sp(para("x"), x=0, y=100, ph='<p:ph idx="1"/>')
        + sp(para("y"), x=0, y=900, ph='<p:ph idx="2"/>')
        + "</p:spTree></p:cSld></p:sldLayout>"
    )
    tree = sp(para("Lower body"), x=None, y=None, ph='<p:ph idx="2"/>') + sp(
        para("Upper body"), x=None, y=None, ph='<p:ph idx="1"/>'
    )
    path = tmp_path / "layout.pptx"
    write_pptx(
        path,
        [(tree, [("rId1", "slideLayout", "../slideLayouts/slideLayout1.xml")])],
        {"ppt/slideLayouts/slideLayout1.xml": layout},
    )

    assert parse(path).pages[0].markdown == "Upper body\nLower body"


def test_slide_table_repeats_merged_cells_and_counts_its_header(tmp_path: Path) -> None:
    def cell(text: str, attrs: str = "") -> str:
        return f"<a:tc {attrs}><a:txBody>{para(text) if text else '<a:p/>'}</a:txBody></a:tc>"

    table = (
        '<a:tbl><a:tblPr firstRow="1"/><a:tblGrid><a:gridCol w="1"/><a:gridCol w="1"/>'
        '<a:gridCol w="1"/></a:tblGrid>'
        "<a:tr>"
        + cell("Site")
        + cell("Visits", 'gridSpan="2"')
        + cell("", 'hMerge="1"')
        + "</a:tr>"
        "<a:tr>" + cell("North", 'rowSpan="2"') + cell("10") + cell("12") + "</a:tr>"
        "<a:tr>" + cell("", 'vMerge="1"') + cell("14") + cell("16") + "</a:tr>"
        "</a:tbl>"
    )
    frame = (
        "<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id='4' name='t'/><p:cNvGraphicFramePr/>"
        "<p:nvPr/></p:nvGraphicFramePr><p:xfrm><a:off x='0' y='2000'/><a:ext cx='1' cy='1'/>"
        f"</p:xfrm><a:graphic><a:graphicData uri='{A}/table'>{table}</a:graphicData></a:graphic>"
        "</p:graphicFrame>"
    )
    path = tmp_path / "table.pptx"
    write_pptx(path, [(sp(para("Intro"), x=0, y=0) + frame, [])])

    document = parse(path)
    page = document.pages[0]
    block = next(block for block in page.blocks if block.kind == "table")
    table_data = TableData.model_validate(block.metadata["table"])

    assert table_data.header_rows == 1
    assert table_data.rows == [
        ["Site", "Visits", "Visits"],
        ["North", "10", "12"],
        ["North", "14", "16"],
    ]
    assert block.text == render_table(table_data)
    assert page.markdown == "Intro\n\n" + render_table(table_data)
    assert document.provider_metadata["tables"] == 1
    assert_exact_offsets(page)


def test_slide_labels_set_over_empty_table_cells_fill_them(tmp_path: Path) -> None:
    def cell(text: str) -> str:
        return f"<a:tc><a:txBody>{para(text) if text else '<a:p/>'}</a:txBody></a:tc>"

    table = (
        '<a:tbl><a:tblPr firstRow="1"/><a:tblGrid><a:gridCol w="400000"/><a:gridCol w="400000"/>'
        '<a:gridCol w="400000"/></a:tblGrid>'
        '<a:tr h="200000">' + cell("") + cell("") + cell("") + "</a:tr>"
        '<a:tr h="200000">' + cell("Visits") + cell("10") + cell("12") + "</a:tr>"
        "</a:tbl>"
    )
    frame = (
        "<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id='4' name='t'/><p:cNvGraphicFramePr/>"
        "<p:nvPr/></p:nvGraphicFramePr><p:xfrm><a:off x='0' y='200000'/>"
        "<a:ext cx='1200000' cy='400000'/>"
        f"</p:xfrm><a:graphic><a:graphicData uri='{A}/table'>{table}</a:graphicData></a:graphic>"
        "</p:graphicFrame>"
    )
    labels = (
        sp(para("North"), x=450000, y=230000, name="a")
        + sp(para("South"), x=850000, y=230000, name="b")
        # Over a cell that has text of its own, and below the table: both stay text.
        + sp(para("Overlay"), x=10000, y=430000, name="c")
        + sp(para("Base: all sites"), x=0, y=900000, name="d")
    )
    path = tmp_path / "labels.pptx"
    write_pptx(path, [(frame + labels, [])])

    page = parse(path).pages[0]
    block = next(block for block in page.blocks if block.kind == "table")
    table_data = TableData.model_validate(block.metadata["table"])

    assert table_data.rows == [["", "North", "South"], ["Visits", "10", "12"]]
    assert page.markdown == render_table(table_data) + "\n\nOverlay\nBase: all sites"
    assert_exact_offsets(page)


def test_what_stands_on_a_slide_panel_is_read_with_it(tmp_path: Path) -> None:
    def panel(x: int) -> str:
        return (
            "<p:sp><p:nvSpPr><p:cNvPr id='9' name='panel'/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>"
            f"<p:spPr><a:xfrm><a:off x='{x}' y='0'/><a:ext cx='1000000' cy='2000000'/></a:xfrm>"
            "</p:spPr></p:sp>"
        )

    labels = [("North", 100000, 0), ("South", 1300000, 0), ("40%", 100000, 900000)]
    labels += [("55%", 1300000, 900000), ("of visits", 100000, 1500000)]
    labels += [("of staff", 1300000, 1500000), ("Base: all", 100000, 2500000)]
    boxes = "".join(sp(para(text), x=x, y=y) for text, x, y in labels)
    panels = tmp_path / "panels.pptx"
    write_pptx(panels, [(panel(0) + panel(1200000) + boxes, [])])
    cell = "<a:tc><a:txBody><a:p/></a:txBody></a:tc>"
    grid = (
        "<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id='4' name='t'/><p:cNvGraphicFramePr/>"
        "<p:nvPr/></p:nvGraphicFramePr><p:xfrm><a:off x='0' y='0'/>"
        "<a:ext cx='2400000' cy='2000000'/></p:xfrm><a:graphic>"
        f"<a:graphicData uri='{A}/table'><a:tbl><a:tblGrid><a:gridCol w='1200000'/>"
        f"<a:gridCol w='1200000'/></a:tblGrid><a:tr h='2000000'>{cell}{cell}</a:tr></a:tbl>"
        "</a:graphicData></a:graphic></p:graphicFrame>"
    )
    cells = tmp_path / "cells.pptx"
    write_pptx(cells, [(grid + boxes, [])])

    expected = "North\n40%\nof visits\nSouth\n55%\nof staff\nBase: all"
    assert parse(panels).pages[0].markdown == expected
    assert parse(cells).pages[0].markdown == expected


def arrow(shape: str, x: int, y: int, attrs: str = "") -> str:
    return (
        "<p:sp><p:nvSpPr><p:cNvPr id='8' name='arrow'/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr>"
        f"<a:xfrm {attrs}><a:off x='{x}' y='{y}'/><a:ext cx='1000' cy='1000'/></a:xfrm>"
        f"<a:prstGeom prst='{shape}'/></p:spPr></p:sp>"
    )


def picture(relationship: str, x: int, y: int) -> str:
    return (
        "<p:pic><p:nvPicPr><p:cNvPr id='7' name='p'/><p:cNvPicPr/><p:nvPr/></p:nvPicPr>"
        f"<p:blipFill><a:blip r:embed='{relationship}'/></p:blipFill><p:spPr><a:xfrm>"
        f"<a:off x='{x}' y='{y}'/><a:ext cx='1000' cy='1000'/></a:xfrm></p:spPr></p:pic>"
    )


def test_pictures_and_arrows_laid_over_a_slide_table_are_read_in_its_cells(tmp_path: Path) -> None:
    def cell(text: str) -> str:
        return f"<a:tc><a:txBody>{para(text) if text else '<a:p/>'}</a:txBody></a:tc>"

    def row(*texts: str) -> str:
        return '<a:tr h="200000">' + "".join(cell(text) for text in texts) + "</a:tr>"

    columns = "".join(f'<a:gridCol w="{width}"/>' for width in (400000, 400000, 100000, 400000))
    frame = (
        "<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id='4' name='t'/><p:cNvGraphicFramePr/>"
        "<p:nvPr/></p:nvGraphicFramePr><p:xfrm><a:off x='0' y='0'/>"
        "<a:ext cx='1300000' cy='600000'/></p:xfrm><a:graphic>"
        f"<a:graphicData uri='{A}/table'><a:tbl><a:tblGrid>{columns}</a:tblGrid>"
        + row("", "", "", "")
        + row("Yield", "10%", "", "12%")
        + row("Rain", "low", "", "7%")
        + "</a:tbl></a:graphicData></a:graphic></p:graphicFrame>"
    )
    group = (
        "<p:grpSp><p:nvGrpSpPr><p:cNvPr id='9' name='g'/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>"
        "<p:grpSpPr/>" + picture("rId1", 500000, 50000) + "</p:grpSp>"
    )
    # A name grouped with its icon, overhanging the cell a little: the name is the heading.
    box = "x='880000' y='100000'/><a:{}xt cx='400000' cy='120000'/>"
    named = group.replace("id='9'", "id='10'").replace(
        "<p:grpSpPr/>",
        "<p:grpSpPr><a:xfrm><a:off "
        + box.format("e")
        + "<a:chOff "
        + box.format("chE")
        + "</a:xfrm></p:grpSpPr>"
        + sp(para("South"), x=1000000, y=110000),
    )
    laid_over = (
        group
        + named
        + arrow("upArrow", 840000, 250000)  # beside its value
        + arrow("downArrow", 1100000, 250000, "rot='10800000'")  # turned: it points up
        + arrow("upArrow", 500000, 450000)  # on words, not a value
    )
    path = tmp_path / "laid.pptx"
    write_pptx(
        path,
        [(frame + laid_over, [("rId1", "image", "../media/flag.png")])],
        {"ppt/media/flag.png": png_bytes()},
    )

    document = parse(path)
    block = next(block for block in document.pages[0].blocks if block.kind == "table")
    assert TableData.model_validate(block.metadata["table"]).rows == [
        ["", "(picture 1)", "South"],
        ["Yield", "10% ▲", "12% ▲"],
        ["Rain", "low", "7%"],
    ]
    assert [asset.metadata.get("heading") for asset in document.assets] == ["picture 1", None]
    assert_exact_offsets(document.pages[0])


def test_a_group_of_pictures_heads_its_column_together(tmp_path: Path) -> None:
    def cell(text: str) -> str:
        return f"<a:tc><a:txBody>{para(text) if text else '<a:p/>'}</a:txBody></a:tc>"

    def row(*texts: str) -> str:
        return '<a:tr h="200000">' + "".join(cell(text) for text in texts) + "</a:tr>"

    widths = (400000, 400000, 100000, 400000, 100000, 400000)
    columns = "".join(f'<a:gridCol w="{width}"/>' for width in widths)
    frame = (
        "<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id='4' name='t'/><p:cNvGraphicFramePr/>"
        "<p:nvPr/></p:nvGraphicFramePr><p:xfrm><a:off x='0' y='0'/>"
        "<a:ext cx='1800000' cy='600000'/></p:xfrm><a:graphic>"
        f"<a:graphicData uri='{A}/table'><a:tbl><a:tblGrid>{columns}</a:tblGrid>"
        + row("", "", "", "", "", "")
        + row("Trust", "46%", "", "49%", "▼", "43%")
        + row("Reach", "47%", "", "36%", "", "67%")
        + "</a:tbl></a:graphicData></a:graphic></p:graphicFrame>"
    )
    # Two flags grouped over the first value column, which totals both regions,
    # then one flag over each region's own column.
    flags = picture("rId1", 0, 0) + picture("rId2", 2000, 0)
    group = (
        "<p:grpSp><p:nvGrpSpPr><p:cNvPr id='9' name='g'/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>"
        "<p:grpSpPr><a:xfrm><a:off x='450000' y='20000'/><a:ext cx='300000' cy='100000'/>"
        "<a:chOff x='0' y='0'/><a:chExt cx='3000' cy='1000'/></a:xfrm></p:grpSpPr>"
        + flags
        + "</p:grpSp>"
    )
    alone = picture("rId1", 1000000, 50000) + picture("rId2", 1500000, 50000)
    path = tmp_path / "group.pptx"
    write_pptx(
        path,
        [
            (
                frame + group + alone,
                [("rId1", "image", "../media/north.png"), ("rId2", "image", "../media/south.png")],
            )
        ],
        {"ppt/media/north.png": png_bytes(), "ppt/media/south.png": png_bytes(4, 3)},
    )

    document = parse(path)
    block = next(block for block in document.pages[0].blocks if block.kind == "table")
    assert TableData.model_validate(block.metadata["table"]).rows == [
        ["", "(picture 1) + (picture 2)", "(picture 3)", "(picture 4)"],
        ["Trust", "46%", "49% ▼", "43%"],
        ["Reach", "47%", "36%", "67%"],
    ]
    assert [asset.metadata.get("heading") for asset in document.assets] == [
        "picture 1",
        "picture 2",
        "picture 3",
        "picture 4",
    ]
    assert_exact_offsets(document.pages[0])


def test_labels_set_in_a_band_above_a_slide_table_head_its_columns(tmp_path: Path) -> None:
    def row(*texts: str) -> str:
        cells = "".join(f"<a:tc><a:txBody>{para(text)}</a:txBody></a:tc>" for text in texts)
        return f'<a:tr h="200000">{cells}</a:tr>'

    columns = "".join(f'<a:gridCol w="{width}"/>' for width in (400000, 300000, 300000))
    frame = (
        "<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id='4' name='t'/><p:cNvGraphicFramePr/>"
        "<p:nvPr/></p:nvGraphicFramePr><p:xfrm><a:off x='0' y='500000'/>"
        "<a:ext cx='1000000' cy='400000'/></p:xfrm><a:graphic>"
        f"<a:graphicData uri='{A}/table'><a:tbl><a:tblPr firstRow='1'/>"
        f"<a:tblGrid>{columns}</a:tblGrid>"
        + row("Buyers", "12", "9")
        + row("Sellers", "4", "6")
        + "</a:tbl></a:graphicData></a:graphic></p:graphicFrame>"
    )
    # A flag over each value column, a little above the table; a title higher up stays text.
    above = (
        picture("rId1", 500000, 400000)
        + picture("rId2", 800000, 400000)
        + sp(para("Who we spoke to"), x=0, y=0)
    )
    path = tmp_path / "band.pptx"
    write_pptx(
        path,
        [
            (
                frame + above,
                [("rId1", "image", "../media/a.png"), ("rId2", "image", "../media/b.png")],
            )
        ],
        {"ppt/media/a.png": png_bytes(), "ppt/media/b.png": png_bytes(4, 3)},
    )

    document = parse(path)
    block = next(block for block in document.pages[0].blocks if block.kind == "table")
    table = TableData.model_validate(block.metadata["table"])
    assert table.rows == [
        ["", "(picture 1)", "(picture 2)"],
        ["Buyers", "12", "9"],
        ["Sellers", "4", "6"],
    ]
    assert table.header_rows == 1
    assert [asset.metadata.get("heading") for asset in document.assets] == [
        "picture 1",
        "picture 2",
    ]
    assert "Who we spoke to" in document.pages[0].markdown


def test_a_number_set_by_a_label_on_a_chart_is_read_with_it(tmp_path: Path) -> None:
    def label(text: str, x: int, y: int) -> str:
        box = sp(para(text), x=x, y=y)
        return box.replace('cx="1000" cy="1000"', 'cx="200000" cy="150000"')

    frame = (
        "<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id='5' name='c'/><p:cNvGraphicFramePr/>"
        "<p:nvPr/></p:nvGraphicFramePr><p:xfrm><a:off x='0' y='0'/>"
        "<a:ext cx='2000000' cy='2000000'/></p:xfrm><a:graphic>"
        f"<a:graphicData uri='{C}'><c:chart r:id='rId1'/></a:graphicData></a:graphic>"
        "</p:graphicFrame>"
    )
    labels = (
        label("Dry", 300000, 800000)
        + label("North 62%", 300000, 1000000)
        + label("Wet", 1500000, 1010000)
        + label("Plot Q2", 1500000, 1200000)
    )
    path = tmp_path / "chart.pptx"
    write_pptx(
        path,
        [(frame + labels, [("rId1", "chart", "../charts/chart1.xml")])],
        {"ppt/charts/chart1.xml": CHART_XML},
    )

    lines = parse(path).pages[0].markdown.splitlines()
    assert lines[-3:] == ["Dry North 62%", "Wet", "Plot Q2"]


def test_a_slide_hidden_from_the_show_says_so(tmp_path: Path) -> None:
    path = tmp_path / "hidden.pptx"
    title = sp(para("Draft totals"), x=0, y=0, ph='<p:ph type="title"/>')
    write_pptx(path, [(title + sp(para("40 sites"), x=0, y=900000), [])])
    shown = parse(path).pages[0].markdown
    hidden = tmp_path / "hidden_slide.pptx"
    with zipfile.ZipFile(path) as source, zipfile.ZipFile(hidden, "w") as target:
        for name in source.namelist():
            part = source.read(name)
            if name == "ppt/slides/slide1.xml":
                part = part.replace(b"<p:sld ", b'<p:sld show="0" ', 1)
            target.writestr(name, part)

    assert shown == "# Draft totals\n40 sites"
    assert parse(hidden).pages[0].markdown == (
        "# Draft totals\n(Hidden slide: in the file but not shown.)\n40 sites"
    )


def test_slide_chart_notes_and_picture(tmp_path: Path) -> None:
    chart_frame = (
        "<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id='5' name='c'/><p:cNvGraphicFramePr/>"
        "<p:nvPr/></p:nvGraphicFramePr><p:xfrm><a:off x='0' y='1000'/><a:ext cx='1' cy='1'/>"
        f"</p:xfrm><a:graphic><a:graphicData uri='{C}'><c:chart r:id='rId2'/></a:graphicData>"
        "</a:graphic></p:graphicFrame>"
    )
    broken_frame = chart_frame.replace("rId2", "rId5").replace("y='1000'", "y='1500'")
    picture = (
        "<p:pic><p:nvPicPr><p:cNvPr id='6' name='p' descr='Map of sales offices'/><p:cNvPicPr/>"
        "<p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed='rId3'/></p:blipFill>"
        "<p:spPr><a:xfrm><a:off x='0' y='3000'/><a:ext cx='914400' cy='457200'/></a:xfrm>"
        "</p:spPr></p:pic>"
    )
    notes = (
        f"<p:notes {NS}><p:cSld><p:spTree>"
        + sp(para("1"), x=None, y=None, ph='<p:ph type="sldNum"/>')
        + sp(para("Mention the pilot."), x=None, y=None, ph='<p:ph type="body" idx="1"/>')
        + sp(para("Skip the appendix."), x=None, y=None, ph='<p:ph type="body" idx="1"/>')
        + sp(para("slide image"), x=None, y=None, ph='<p:ph type="sldImg"/>')
        + "</p:spTree></p:cSld></p:notes>"
    )
    slide_rels = [
        ("rId2", "chart", "../charts/chart1.xml"),
        ("rId5", "chart", "../charts/chart2.xml"),
        ("rId3", "image", "../media/image1.png"),
        ("rId4", "notesSlide", "../notesSlides/notesSlide1.xml"),
    ]
    image = png_bytes(3, 2)
    path = tmp_path / "chart.pptx"
    write_pptx(
        path,
        [(sp(para("Results"), x=0, y=0) + chart_frame + broken_frame + picture, slide_rels)],
        {
            "ppt/charts/chart1.xml": CHART_XML,
            "ppt/charts/chart2.xml": "<c:chartSpace xmlns:c='x'><broken",
            "ppt/media/image1.png": image,
            "ppt/notesSlides/notesSlide1.xml": notes,
        },
    )

    document = parse(path)
    page = document.pages[0]
    chart_block = next(block for block in page.blocks if block.kind == "chart")
    chart = ChartData.model_validate(chart_block.metadata["chart"])

    assert chart.series[0].values == [40, 55]
    assert page.markdown == (
        "Results\n\n"
        + render_chart(chart)
        + "\n\nFigure: Map of sales offices"
        + "\n\nSpeaker notes:\nMention the pilot.\nSkip the appendix."
    )
    assert document.provider_metadata["charts"] == 1
    assert document.provider_metadata["charts_unreadable"] == 1
    assert document.provider_metadata["notes_pages"] == 1
    notes_block = next(block for block in page.blocks if block.kind == "notes")
    assert notes_block.text.startswith("Speaker notes:\n")
    assert_exact_offsets(page)

    [asset] = document.assets
    assert asset.page_number == 1
    assert asset.metadata["member"] == "ppt/media/image1.png"
    assert asset.metadata["content_type"] == "image/png"
    assert asset.metadata["size_bytes"] == len(image)
    assert (asset.metadata["width_px"], asset.metadata["height_px"]) == (3, 2)
    assert asset.metadata["alt_text"] == "Map of sales offices"
    assert asset.metadata["extent_emu"] == {"cx": 914400, "cy": 457200}
    assert len(asset.metadata["sha256"]) == 64
    figure = next(block for block in page.blocks if block.kind == "figure")
    assert figure.metadata["asset_id"] == asset.id
    assert figure.text == "Map of sales offices"

    assert read_image_bytes(path, asset) == image
    assert (
        BuiltinTextOcrProvider().read_picture(LocalFileSource(path).list_files()[0], asset) == image
    )


def test_read_image_bytes_refuses_unknown_assets_and_keeps_the_entry_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "picture.pptx"
    picture = (
        "<p:pic><p:nvPicPr><p:cNvPr id='6' name='p'/><p:cNvPicPr/><p:nvPr/></p:nvPicPr>"
        "<p:blipFill><a:blip r:embed='rId3'/></p:blipFill><p:spPr/></p:pic>"
    )
    write_pptx(
        path,
        [(picture, [("rId3", "image", "../media/image1.png")])],
        {"ppt/media/image1.png": png_bytes()},
    )
    document = parse(path)
    [asset] = document.assets
    figure = document.pages[0].blocks[0]
    assert figure.kind == "figure"
    assert figure.text == ""
    assert document.pages[0].markdown == ""
    file = LocalFileSource(path).list_files()[0]

    foreign = ParsedAsset(id="x", kind="image", metadata={"member": "ppt/media/image1.png"})
    with pytest.raises(ValueError, match="not reported"):
        BuiltinTextOcrProvider().read_picture(file, foreign)
    missing = asset.model_copy(update={"metadata": {**asset.metadata, "member": "ppt/none.png"}})
    with pytest.raises(ValueError, match="no part"):
        read_image_bytes(path, missing)
    monkeypatch.setattr(builtin_text, "MAX_OFFICE_ENTRY_BYTES", 10)
    with pytest.raises(ValueError, match="byte limit"):
        read_image_bytes(path, asset)


def write_docx(path: Path, body: str, parts: dict[str, str | bytes]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "word/document.xml",
            f'<w:document xmlns:w="{W}" xmlns:wp="{WP}" xmlns:a="{A}" xmlns:pic="{PIC}" '
            f'xmlns:c="{C}" xmlns:r="{R}"><w:body>{body}</w:body></w:document>',
        )
        archive.writestr(
            "word/_rels/document.xml.rels",
            rels(("rId1", "chart", "charts/chart1.xml"), ("rId2", "image", "media/image1.png")),
        )
        for name, payload in (parts or {}).items():
            archive.writestr(name, payload)


def test_docx_reads_tables_charts_and_pictures(tmp_path: Path) -> None:
    def cell(text: str, properties: str = "") -> str:
        return f"<w:tc><w:tcPr>{properties}</w:tcPr><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:tc>"

    table = (
        '<w:tbl><w:tblPr><w:tblLook w:val="04A0" w:firstRow="1"/></w:tblPr>'
        "<w:tr>" + cell("Plan") + cell("Cost", '<w:gridSpan w:val="2"/>') + "</w:tr>"
        "<w:tr>" + cell("Basic", '<w:vMerge w:val="restart"/>') + cell("5") + cell("6") + "</w:tr>"
        "<w:tr>" + cell("", "<w:vMerge/>") + cell("7") + cell("8") + "</w:tr>"
        "</w:tbl>"
    )
    chart = (
        "<w:p><w:r><w:t>Figure one</w:t></w:r><w:r><w:drawing><wp:inline>"
        "<wp:extent cx='10' cy='20'/><wp:docPr id='1' name='Chart 1'/>"
        f"<a:graphic><a:graphicData uri='{C}'><c:chart r:id='rId1'/></a:graphicData></a:graphic>"
        "</wp:inline></w:drawing></w:r></w:p>"
    )
    picture = (
        "<w:p><w:r><w:drawing><wp:inline><wp:extent cx='30' cy='40'/>"
        "<wp:docPr id='2' name='Picture 2' descr='Team photo'/><a:graphic>"
        f"<a:graphicData uri='{PIC}'><pic:pic><pic:blipFill><a:blip r:embed='rId2'/>"
        "</pic:blipFill></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>"
    )
    path = tmp_path / "report.docx"
    write_docx(
        path,
        "<w:p><w:r><w:t>Intro</w:t></w:r></w:p>" + table + chart + picture,
        {"word/charts/chart1.xml": CHART_XML, "word/media/image1.png": png_bytes()},
    )

    document = parse(path)
    page = document.pages[0]

    assert [block.kind for block in page.blocks] == [
        "paragraph",
        "table",
        "paragraph",
        "chart",
        "figure",
    ]
    table_data = TableData.model_validate(page.blocks[1].metadata["table"])
    assert table_data.header_rows == 1
    assert table_data.rows == [["Plan", "Cost", "Cost"], ["Basic", "5", "6"], ["Basic", "7", "8"]]
    assert "| Basic | 7 | 8 |" in page.markdown
    assert "Chart (column): Units by region" in page.markdown
    assert page.markdown.endswith("Figure: Team photo")
    [asset] = document.assets
    assert asset.metadata["member"] == "word/media/image1.png"
    assert asset.metadata["alt_text"] == "Team photo"
    assert asset.metadata["extent_emu"] == {"cx": 30, "cy": 40}
    assert_exact_offsets(page)


def test_xlsx_charts_follow_the_unchanged_cell_text(tmp_path: Path) -> None:
    sheet = (
        f'<worksheet xmlns="{S}" xmlns:r="{R}"><sheetData>'
        '<row r="1"><c r="A1" t="inlineStr"><is><t>Region</t></is></c>'
        '<c r="B1" t="inlineStr"><is><t>Units</t></is></c></row>'
        '<row r="2"><c r="A2" t="inlineStr"><is><t>East</t></is></c><c r="B2"><v>40</v></c></row>'
        '</sheetData><drawing r:id="rId1"/></worksheet>'
    )
    drawing = (
        f'<xdr:wsDr xmlns:xdr="{XDR}" xmlns:a="{A}" xmlns:c="{C}" xmlns:r="{R}">'
        "<xdr:twoCellAnchor><xdr:from><xdr:col>3</xdr:col><xdr:row>1</xdr:row></xdr:from>"
        "<xdr:graphicFrame><xdr:nvGraphicFramePr><xdr:cNvPr id='2' name='Chart 1'/>"
        "</xdr:nvGraphicFramePr><a:graphic>"
        f"<a:graphicData uri='{C}'><c:chart r:id='rId1'/></a:graphicData></a:graphic>"
        "</xdr:graphicFrame></xdr:twoCellAnchor></xdr:wsDr>"
    )
    path = tmp_path / "book.xlsx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("xl/worksheets/sheet1.xml", sheet)
        archive.writestr(
            "xl/worksheets/_rels/sheet1.xml.rels",
            rels(("rId1", "drawing", "../drawings/drawing1.xml")),
        )
        archive.writestr("xl/drawings/drawing1.xml", drawing)
        archive.writestr(
            "xl/drawings/_rels/drawing1.xml.rels", rels(("rId1", "chart", "../charts/chart1.xml"))
        )
        archive.writestr("xl/charts/chart1.xml", CHART_XML)

    document = parse(path)
    page = document.pages[0]
    cells = builtin_text._xlsx_sheet_text(sheet.encode(), [])

    assert page.markdown.startswith("Region | Units\nEast | 40\n\nChart (column): Units by region")
    assert page.markdown.startswith(
        builtin_text._page_from_text(document_file(path), 1, cells).markdown
    )
    assert [block.kind for block in page.blocks] == ["table_row", "table_row", "chart"]
    assert document.provider_metadata["charts"] == 1
    assert_exact_offsets(page)


def document_file(path: Path) -> InputFile:
    return LocalFileSource(path).list_files()[0]


def test_html_tables_become_table_blocks_with_spans_and_header_rows(tmp_path: Path) -> None:
    html = tmp_path / "page.html"
    html.write_text(
        "<h1>Prices</h1><p>Before the table.</p>"
        "<table><caption>Plans</caption><thead><tr><th>Plan</th><th colspan='2'>Price</th></tr>"
        "</thead><tbody><tr><td rowspan='2'>Basic</td><td>5</td><td>6</td></tr>"
        "<tr><td>7</td><td>8 <br>per seat</td></tr></tbody></table><p>After.</p>",
        encoding="utf-8",
    )

    page = parse(html).pages[0]
    block = next(block for block in page.blocks if block.kind == "table")
    table = TableData.model_validate(block.metadata["table"])

    assert table.caption == "Plans"
    assert table.header_rows == 1
    assert table.rows == [
        ["Plan", "Price", "Price"],
        ["Basic", "5", "6"],
        ["Basic", "7", "8\nper seat"],
    ]
    assert page.markdown == ("# Prices\nBefore the table.\n\n" + render_table(table) + "\n\nAfter.")
    assert_exact_offsets(page)


def test_pdf_pictures_are_assets_and_small_ones_are_skipped(tmp_path: Path) -> None:
    big = tmp_path / "big.pdf"
    small = tmp_path / "small.pdf"
    Image.new("RGB", (200, 150), (200, 10, 10)).save(big, format="PDF")
    Image.new("RGB", (20, 20), (200, 10, 10)).save(small, format="PDF")
    writer = PdfWriter()
    for source in (big, small):
        writer.add_page(PdfReader(source).pages[0])
    combined = tmp_path / "combined.pdf"
    with combined.open("wb") as handle:
        writer.write(handle)
    file = InputFile(
        id="f",
        path=combined,
        source_uri="file://combined.pdf",
        checksum="x",
        mime_type="application/pdf",
        size_bytes=combined.stat().st_size,
    )
    parts = builtin_text._DocumentParts(file)
    pages, _ratio = BuiltinTextOcrProvider()._parse_pdf(combined, file, parts)

    assert len(pages) == 2
    [asset] = parts.assets
    assert asset.page_number == 1
    assert (asset.metadata["width_px"], asset.metadata["height_px"]) == (200, 150)
    assert asset.metadata["content_type"] == "image/jpeg"
    payload = read_image_bytes(combined, asset)
    with Image.open(io.BytesIO(payload)) as image:
        assert image.size == (200, 150)
    assert pages[0].blocks[-1].kind == "figure"
    assert_exact_offsets(pages[0])


def test_alternate_content_falls_back_and_smartart_text_is_read(tmp_path: Path) -> None:
    mc = "http://schemas.openxmlformats.org/markup-compatibility/2006"
    dgm = "http://schemas.openxmlformats.org/drawingml/2006/diagram"
    alternate = (
        f'<mc:AlternateContent xmlns:mc="{mc}"><mc:Choice Requires="p14">'
        "<p:contentPart r:id='rId9'/></mc:Choice><mc:Fallback>"
        "<p:pic><p:nvPicPr><p:cNvPr id='6' name='ink' descr='Hand-drawn arrow'/><p:cNvPicPr/>"
        "<p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed='rId3'/></p:blipFill>"
        "<p:spPr><a:xfrm><a:off x='0' y='5000'/><a:ext cx='1' cy='1'/></a:xfrm></p:spPr></p:pic>"
        "</mc:Fallback></mc:AlternateContent>"
    )
    diagram = (
        "<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id='7' name='d'/><p:cNvGraphicFramePr/>"
        "<p:nvPr/></p:nvGraphicFramePr><p:xfrm><a:off x='0' y='1000'/><a:ext cx='1' cy='1'/>"
        f"</p:xfrm><a:graphic><a:graphicData uri='{dgm}'>"
        f'<dgm:relIds xmlns:dgm="{dgm}" r:dm="rId4" r:lo="rId5" r:qs="rId6" r:cs="rId7"/>'
        "</a:graphicData></a:graphic></p:graphicFrame>"
    )
    data = (
        f'<dgm:dataModel xmlns:dgm="{dgm}" xmlns:a="{A}"><dgm:ptLst>'
        "<dgm:pt modelId='0' type='doc'><dgm:t><a:p/></dgm:t></dgm:pt>"
        f"<dgm:pt modelId='1'><dgm:t>{para('Plan')}</dgm:t></dgm:pt>"
        f"<dgm:pt modelId='2' type='parTrans'><dgm:t>{para('ignored')}</dgm:t></dgm:pt>"
        f"<dgm:pt modelId='3'><dgm:t>{para('Build')}</dgm:t></dgm:pt>"
        "</dgm:ptLst></dgm:dataModel>"
    )
    path = tmp_path / "alternate.pptx"
    write_pptx(
        path,
        [
            (
                alternate + diagram,
                [
                    ("rId3", "image", "../media/image1.png"),
                    ("rId4", "diagramData", "../diagrams/data1.xml"),
                ],
            )
        ],
        {"ppt/media/image1.png": png_bytes(), "ppt/diagrams/data1.xml": data},
    )

    document = parse(path)

    assert document.pages[0].markdown == "Plan\nBuild\nFigure: Hand-drawn arrow"
    assert len(document.assets) == 1
    assert_exact_offsets(document.pages[0])


def boxed(shape: str, cx: int, cy: int) -> str:
    """A shape from the helpers above, resized to ``cx`` by ``cy`` EMU."""

    return shape.replace("cx='1000' cy='1000'", f"cx='{cx}' cy='{cy}'").replace(
        'cx="1000" cy="1000"', f'cx="{cx}" cy="{cy}"'
    )


def chart_frame(relationship: str, x: int, y: int, cx: int, cy: int) -> str:
    return (
        "<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id='5' name='c'/><p:cNvGraphicFramePr/>"
        f"<p:nvPr/></p:nvGraphicFramePr><p:xfrm><a:off x='{x}' y='{y}'/>"
        f"<a:ext cx='{cx}' cy='{cy}'/></p:xfrm><a:graphic>"
        f"<a:graphicData uri='{C}'><c:chart r:id='{relationship}'/></a:graphicData></a:graphic>"
        "</p:graphicFrame>"
    )


def bar_chart(*values: float) -> str:
    """One horizontal bar per category, first at the top, its plot placed by hand."""

    categories = "".join(
        f'<c:pt idx="{index}"><c:v>{name}</c:v></c:pt>'
        for index, name in enumerate(["Speed", "Cost", "Range"])
    )
    points = "".join(
        f'<c:pt idx="{index}"><c:v>{value}</c:v></c:pt>' for index, value in enumerate(values)
    )
    return (
        f'<c:chartSpace xmlns:c="{C}" xmlns:a="{A}"><c:chart><c:autoTitleDeleted val="1"/>'
        '<c:plotArea><c:layout><c:manualLayout><c:layoutTarget val="inner"/><c:xMode val="edge"/>'
        '<c:yMode val="edge"/><c:x val="0.1"/><c:y val="0.1"/><c:w val="0.8"/><c:h val="0.8"/>'
        '</c:manualLayout></c:layout><c:barChart><c:barDir val="bar"/>'
        "<c:ser><c:tx><c:strRef><c:strCache><c:ptCount val='1'/><c:pt idx='0'><c:v>Series 1</c:v>"
        "</c:pt></c:strCache></c:strRef></c:tx>"
        '<c:cat><c:strRef><c:strCache><c:ptCount val="3"/>'
        f"{categories}</c:strCache></c:strRef></c:cat>"
        '<c:val><c:numRef><c:numCache><c:formatCode>0%</c:formatCode><c:ptCount val="3"/>'
        f"{points}</c:numCache></c:numRef></c:val></c:ser></c:barChart>"
        '<c:catAx><c:axId val="1"/><c:scaling><c:orientation val="maxMin"/></c:scaling></c:catAx>'
        "</c:plotArea></c:chart></c:chartSpace>"
    )


def test_labels_above_and_on_a_chart_of_bars_name_its_series_and_mark_its_values(
    tmp_path: Path,
) -> None:
    def row(text: str) -> str:
        empty = "<a:tc><a:txBody><a:p/></a:txBody></a:tc>"
        cells = f"<a:tc><a:txBody>{para(text)}</a:txBody></a:tc>{empty}"
        return f'<a:tr h="800000">{cells}</a:tr>'

    # The category names sit in a table; a chart per product stands on its
    # wide second column, each with its plot's bands level with the rows.
    table = (
        "<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id='4' name='t'/><p:cNvGraphicFramePr/>"
        "<p:nvPr/></p:nvGraphicFramePr><p:xfrm><a:off x='0' y='1300000'/>"
        "<a:ext cx='3000000' cy='2400000'/></p:xfrm><a:graphic>"
        f"<a:graphicData uri='{A}/table'><a:tbl><a:tblGrid><a:gridCol w='1000000'/>"
        "<a:gridCol w='2000000'/></a:tblGrid>"
        + row("Speed")
        + row("Cost")
        + row("Range")
        + "</a:tbl></a:graphicData></a:graphic></p:graphicFrame>"
    )
    charts = chart_frame("rId1", 1000000, 1000000, 1000000, 3000000) + chart_frame(
        "rId2", 2000000, 1000000, 1000000, 3000000
    )
    labels = (
        # A logo and a letter over the first chart; a name over the second.
        boxed(picture("rId3", 1100000, 1050000), 300000, 150000)
        + boxed(sp(para("(A)"), x=1500000, y=1050000), 200000, 150000)
        + boxed(sp(para("Region North"), x=2200000, y=900000), 600000, 150000)
        # Significance letters on the second bar of the first chart, an arrow
        # on the third bar of the second.
        + boxed(sp(para("BC"), x=1400000, y=2400000), 200000, 200000)
        + arrow("downArrow", 2500000, 3300000)
    )
    path = tmp_path / "bars.pptx"
    write_pptx(
        path,
        [
            (
                table + charts + labels,
                [
                    ("rId1", "chart", "../charts/chart1.xml"),
                    ("rId2", "chart", "../charts/chart2.xml"),
                    ("rId3", "image", "../media/logo.png"),
                ],
            )
        ],
        {
            "ppt/charts/chart1.xml": bar_chart(0.4, 0.3, 0.2),
            "ppt/charts/chart2.xml": bar_chart(0.5, 0.25, 0.1),
            "ppt/media/logo.png": png_bytes(),
        },
    )

    document = parse(path)
    page = document.pages[0]
    blocks = page.blocks
    table_block = next(block for block in blocks if block.kind == "table")
    assert TableData.model_validate(table_block.metadata["table"]).rows == [
        ["Speed"],
        ["Cost"],
        ["Range"],
    ]
    first, second = (
        ChartData.model_validate(block.metadata["chart"])
        for block in blocks
        if block.kind == "chart"
    )
    assert first.series[0].name == "(picture 1) (A)"
    assert first.series[0].point_marks == ["", "BC", ""]
    assert second.series[0].name == "Region North"
    assert second.series[0].point_marks == ["", "", "▼"]
    assert "| Cost | 30% BC |" in render_chart(first)
    assert "| Range | 10% ▼ |" in render_chart(second)
    assert [asset.metadata.get("heading") for asset in document.assets] == ["picture 1"]
    assert "BC\n" not in page.markdown and "Region North\n" not in page.markdown
    assert_exact_offsets(page)


def test_a_picture_beside_a_chart_that_colours_its_points_may_be_its_legend(
    tmp_path: Path,
) -> None:
    fills = "".join(
        f'<c:dPt><c:idx val="{index}"/><c:spPr><a:solidFill><a:srgbClr val="{colour}"/>'
        "</a:solidFill></c:spPr></c:dPt>"
        for index, colour in enumerate(["1F4E79", "70AD47"])
    )
    values = '<c:numRef><c:numCache><c:ptCount val="2"/><c:pt idx="0"><c:v>1</c:v></c:pt>'
    values += '<c:pt idx="1"><c:v>2</c:v></c:pt></c:numCache></c:numRef>'
    bubble = (
        f'<c:chartSpace xmlns:c="{C}" xmlns:a="{A}"><c:chart><c:plotArea><c:bubbleChart>'
        f"<c:ser><c:tx><c:v>Recall</c:v></c:tx>{fills}<c:xVal>{values}</c:xVal>"
        f"<c:yVal>{values}</c:yVal></c:ser></c:bubbleChart></c:plotArea></c:chart></c:chartSpace>"
    )
    slide = (
        chart_frame("rId1", 0, 0, 2000000, 2000000)
        # Overlapping the chart's edge, and well away from it.
        + boxed(picture("rId2", 1900000, 500000), 400000, 200000)
        + boxed(picture("rId3", 0, 3000000), 400000, 200000)
    )
    path = tmp_path / "bubble.pptx"
    write_pptx(
        path,
        [
            (
                slide,
                [
                    ("rId1", "chart", "../charts/chart1.xml"),
                    ("rId2", "image", "../media/key.png"),
                    ("rId3", "image", "../media/photo.png"),
                ],
            )
        ],
        {
            "ppt/charts/chart1.xml": bubble,
            "ppt/media/key.png": png_bytes(),
            "ppt/media/photo.png": png_bytes(4, 3),
        },
    )

    document = parse(path)

    assert [asset.metadata.get("chart_legend") for asset in document.assets] == [True, None]


def test_a_label_on_one_chart_does_not_name_the_chart_below_it(tmp_path: Path) -> None:
    slide = (
        chart_frame("rId1", 0, 0, 1000000, 1000000)
        + chart_frame("rId2", 0, 1100000, 1000000, 1000000)
        # Near the foot of the upper chart, so just above the lower one.
        + boxed(sp(para("Gamma"), x=300000, y=900000), 400000, 150000)
    )
    path = tmp_path / "stacked.pptx"
    write_pptx(
        path,
        [
            (
                slide,
                [
                    ("rId1", "chart", "../charts/chart1.xml"),
                    ("rId2", "chart", "../charts/chart2.xml"),
                ],
            )
        ],
        {
            "ppt/charts/chart1.xml": bar_chart(0.4, 0.3, 0.2),
            "ppt/charts/chart2.xml": bar_chart(0.5, 0.25, 0.1),
        },
    )

    page = parse(path).pages[0]
    names = [
        ChartData.model_validate(block.metadata["chart"]).series[0].name
        for block in page.blocks
        if block.kind == "chart"
    ]
    assert names == ["Series 1", "Series 1"]
    assert "Gamma" in page.markdown


def test_passages_of_a_slide_carry_the_divider_above_it(tmp_path: Path) -> None:
    layouts: dict[str, str | bytes] = {
        f"ppt/slideLayouts/slideLayout{n}.xml": (
            f'<p:sldLayout {NS}><p:cSld name="{name}"><p:spTree/></p:cSld></p:sldLayout>'
        )
        for n, name in ((1, "Cover (green)"), (2, "Heading and content"))
    }

    def slide(title: str, body: str, layout: int) -> tuple[str, list[tuple[str, str, str]]]:
        tree = sp(para(title), x=0, y=0, ph='<p:ph type="title"/>') + (
            sp(para(body), x=0, y=900) if body else ""
        )
        return tree, [("rId1", "slideLayout", f"../slideLayouts/slideLayout{layout}.xml")]

    path = tmp_path / "deck.pptx"
    write_pptx(
        path,
        [
            slide("Chile review", "", 1),
            slide("Roses", "The roses are planted in May in Chile.", 2),
            slide("Garden visit: Norway", "", 1),
            slide("Roses", "The roses were planted in March, before the last frost.", 2),
        ],
        layouts,
    )

    document = parse(path)

    assert [page.sections for page in document.pages] == [[], [], [], ["Garden visit: Norway"]]
    paths = [
        chunk.section_path
        for chunk in chunk_document(document, "graph", chunk_token_size=400, chunk_token_overlap=0)
    ]
    assert paths == [
        ["Chile review"],
        ["Roses"],
        ["Garden visit: Norway"],
        ["Garden visit: Norway", "Roses"],
    ]


def test_a_decks_named_sections_are_read_from_its_presentation_part(tmp_path: Path) -> None:
    path = tmp_path / "plain.pptx"
    write_pptx(path, [(sp(para(f"Point {n}"), x=0, y=0), []) for n in range(1, 4)])
    named = tmp_path / "named.pptx"
    listed = "".join(
        f'<p14:section name="{name}"><p14:sldIdLst>'
        + "".join(f'<p14:sldId id="{255 + n}"/>' for n in slides)
        + "</p14:sldIdLst></p14:section>"
        for name, slides in (("Soil", (1, 2)), ("Plan", (3,)))
    )
    with zipfile.ZipFile(path) as source, zipfile.ZipFile(named, "w") as target:
        for item in source.namelist():
            text = source.read(item)
            if item == "ppt/presentation.xml":
                extension = (
                    '<p:extLst><p:ext><p14:sectionLst xmlns:p14="urn:p14">'
                    f"{listed}</p14:sectionLst></p:ext></p:extLst></p:presentation>"
                )
                text = text.replace(b"</p:presentation>", extension.encode())
            target.writestr(item, text)

    assert [page.sections for page in parse(path).pages] == [[], [], []]
    assert [page.sections for page in parse(named).pages] == [["Soil"], ["Soil"], ["Plan"]]


def test_text_boxes_around_a_chart_name_its_months_and_series(tmp_path: Path) -> None:
    def series(colour: str, *values: int) -> str:
        points = "".join(f'<c:pt idx="{at}"><c:v>{v}</c:v></c:pt>' for at, v in enumerate(values))
        return (
            f'<c:ser><c:spPr><a:solidFill><a:srgbClr val="{colour}"/></a:solidFill></c:spPr>'
            f'<c:val><c:numRef><c:numCache><c:ptCount val="2"/>{points}</c:numCache></c:numRef>'
            "</c:val></c:ser>"
        )

    chart = (
        f'<c:chartSpace xmlns:c="{C}" xmlns:a="{A}"><c:chart><c:plotArea><c:layout>'
        '<c:manualLayout><c:layoutTarget val="inner"/><c:xMode val="edge"/><c:yMode val="edge"/>'
        '<c:x val="0"/><c:y val="0"/><c:w val="1"/><c:h val="0.9"/></c:manualLayout></c:layout>'
        f'<c:barChart><c:barDir val="col"/>{series("1F4E79", 40, 55)}{series("70AD47", 7, 9)}'
        "</c:barChart></c:plotArea></c:chart></c:chartSpace>"
    )
    square = (
        '<p:sp><p:nvSpPr><p:cNvPr id="9" name="q"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm>'
        '<a:off x="2100000" y="{y}"/><a:ext cx="100000" cy="100000"/></a:xfrm>'
        '<a:prstGeom prst="rect"/><a:solidFill><a:srgbClr val="{colour}"/></a:solidFill>'
        "</p:spPr></p:sp>"
    )
    slide = (
        chart_frame("rId1", 0, 0, 2000000, 1000000)
        + boxed(sp(para("May 31"), x=400000, y=920000), 200000, 100000)
        + boxed(sp(para("Jun 31"), x=1400000, y=920000), 200000, 100000)
        + square.format(y=100000, colour="70AD47")
        + boxed(sp(para("Plums"), x=2250000, y=100000), 400000, 100000)
        + square.format(y=300000, colour="1F4E79")
        + boxed(sp(para("Pears"), x=2250000, y=300000), 400000, 100000)
    )
    path = tmp_path / "months.pptx"
    write_pptx(
        path,
        [(slide, [("rId1", "chart", "../charts/chart1.xml")])],
        {"ppt/charts/chart1.xml": chart},
    )

    page = parse(path).pages[0]

    assert "| Category | Pears | Plums |" in page.markdown
    assert "| May 31 | 40 | 7 |\n| Jun 31 | 55 | 9 |" in page.markdown
    assert page.markdown.count("May 31") == 1
    assert_exact_offsets(page)
