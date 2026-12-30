# SPDX-License-Identifier: Apache-2.0
"""Slides say which part of their deck they stand in: a divider slide's or a named section's."""

import zipfile
from pathlib import Path

from kg_processor.adapters.ocr.slide_sections import (
    BREAKER,
    COVER,
    SlideSections,
    divider_rank,
)
from kg_processor.application.chunking import chunk_document
from tests.unit.test_builtin_office_structure import NS, para, parse, sp, write_pptx

TITLE = '<p:ph type="title"/>'


def test_a_divider_is_told_by_its_layout_and_its_few_words() -> None:
    assert divider_rank("1_Cover (green)", "", "Garden visit: Norway") == COVER
    assert divider_rank("Title Slide", "", "Next steps") == COVER
    assert divider_rank("Renamed", "title", "Next steps") == COVER
    assert divider_rank("2_Breaker with photo", "", "Watering") == BREAKER
    assert divider_rank("Divider ", "", "Summary") == BREAKER
    assert divider_rank("Kapitel", "secHead", "Summary") == BREAKER
    # A layout for content that has a title is not a divider, nor is a slide with much to say.
    assert divider_rank("Title Only", "titleOnly", "Roses by region") == 0
    assert divider_rank("Title and Content", "obj", "Roses by region") == 0
    assert divider_rank("Cover (green)", "", "word " * 21) == 0
    assert divider_rank("Breaker", "", "") == 0


def test_a_cover_opens_a_part_and_a_breaker_one_inside_it() -> None:
    sections = SlideSections({})
    assert sections.above("s1", COVER, "Garden club") == []
    assert sections.above("s2", 0, "") == []
    assert sections.above("s3", COVER, "Garden visit: Norway") == []
    assert sections.above("s4", BREAKER, "Watering plan") == ["Garden visit: Norway"]
    assert sections.above("s5", 0, "") == ["Garden visit: Norway", "Watering plan"]
    assert sections.above("s6", BREAKER, "Pruning") == ["Garden visit: Norway"]
    assert sections.above("s7", COVER, "Garden visit: Chile") == []
    assert sections.above("s8", 0, "") == ["Garden visit: Chile"]


def test_named_sections_hold_the_dividers_inside_them() -> None:
    named = {"s1": "Default Section", "s2": "Soil", "s3": "Soil", "s4": "Soil", "s5": "Plan"}
    sections = SlideSections(named)
    assert sections.above("s1", COVER, "Review") == []
    # A divider that repeats its section's name adds nothing.
    assert sections.above("s2", COVER, "SOIL") == ["Soil"]
    assert sections.above("s3", BREAKER, "Compost") == ["Soil"]
    assert sections.above("s4", 0, "") == ["Soil", "Compost"]
    assert sections.above("s5", 0, "") == ["Plan"]


def test_one_section_over_the_whole_deck_is_left_out() -> None:
    sections = SlideSections({"s1": "Deck", "s2": "Deck"})
    assert sections.above("s2", 0, "") == []


def test_passages_of_a_slide_carry_the_divider_above_it(tmp_path: Path) -> None:
    layouts = {
        f"ppt/slideLayouts/slideLayout{n}.xml": (
            f'<p:sldLayout {NS}><p:cSld name="{name}"><p:spTree/></p:cSld></p:sldLayout>'
        )
        for n, name in ((1, "Cover (green)"), (2, "Heading and content"))
    }

    def slide(title: str, body: str, layout: int) -> tuple[str, list[tuple[str, str, str]]]:
        tree = sp(para(title), x=0, y=0, ph=TITLE) + (sp(para(body), x=0, y=900) if body else "")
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
