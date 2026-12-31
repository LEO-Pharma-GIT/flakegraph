"""Pages are read as pictures by a model, and what that adds is written onto them."""

from __future__ import annotations

import base64
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import httpx
import pytest

from kg_processor.adapters.cache.local_json import LocalJsonCache
from kg_processor.application.chunking import chunk_document
from kg_processor.application.distributed_planner import distributed_processing_config_digest
from kg_processor.application.document_normalization import ocr_trace_event
from kg_processor.application.page_reading import PAGE_READING_HEADING, PagePolicy, read_pages
from kg_processor.application.pipeline import KgProcessorPipeline
from kg_processor.config.settings import Settings
from kg_processor.domain.documents import InputFile, LayoutBlock, ParsedDocument, ParsedPage
from kg_processor.factories import build_embedding_provider, build_file_source, build_writer
from kg_processor.ports.llm import (
    LlmCapabilities,
    LlmProvider,
    StructuredCompletionRequest,
    StructuredCompletionResult,
    TruncatedChatResponseError,
)
from kg_processor.ports.ocr import (
    OcrOptions,
    OcrProvider,
    PageLine,
    PagePicture,
    PagesNotRenderedError,
    RenderedPages,
)

_READING = {
    "subject": "North orchards",
    "shown_by": "flag",
    "lines": ["- The pear bar runs from March to May.", "2) Plums are ticked as ripe.", "ok"],
}


def _document(pages: int = 3) -> ParsedDocument:
    return ParsedDocument(
        file_id="file_1",
        checksum="sha",
        source_uri="file:///plans/season%20plan.pptx",
        mime_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        pages=[
            ParsedPage(
                page_number=page,
                markdown=f"# Slide {page}\nBody",
                raw_text=f"Slide {page}\nBody",
                blocks=[
                    LayoutBlock(
                        id=f"block_{page}",
                        page_number=page,
                        kind="text",
                        text=f"# Slide {page}\nBody",
                        metadata={"start_offset": 0, "end_offset": 14},
                    )
                ],
            )
            for page in range(1, pages + 1)
        ],
    )


def _policy(**overrides: Any) -> PagePolicy:
    values: dict[str, Any] = {
        "model": "vision-model",
        "timeout_seconds": 30,
        "max_output_tokens": 1024,
        "max_per_document": 50,
        "max_side_px": 512,
        "seed": 7,
    }
    values.update(overrides)
    return PagePolicy(**values)


class _Pages:
    """Drawn pages whose picture is their number."""

    def __init__(self, count: int = 3) -> None:
        self.count = count

    def page(self, number: int) -> PagePicture:
        return PagePicture(
            "image/png", b"page %d" % number, [PageLine(f"Slide {number}", 100, 50, 300, 90)]
        )


class _Reader:
    """A model that answers with the replies given, the last one over and over."""

    def __init__(self, *replies: dict[str, Any] | Exception) -> None:
        self.replies = list(replies) or [_READING]
        self.requests: list[StructuredCompletionRequest] = []
        self.images = True

    def capabilities(self) -> LlmCapabilities:
        return LlmCapabilities(supports_images=self.images)

    def complete_structured(
        self, request: StructuredCompletionRequest
    ) -> StructuredCompletionResult:
        self.requests.append(request)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return StructuredCompletionResult(payload=reply)


def test_a_reading_is_appended_to_its_page_and_moves_nothing() -> None:
    document = _document()
    updated, report = read_pages(document, llm=_Reader(), policy=_policy(), rendered=_Pages())

    page = updated.pages[1]
    text = (
        f"{PAGE_READING_HEADING}\nThe pear bar runs from March to May.\nPlums are ticked as ripe."
    )
    assert page.markdown == f"# Slide 2\nBody\n\n{text}"
    assert page.blocks[0] == document.pages[1].blocks[0]
    block = page.blocks[1]
    assert (block.kind, block.text, block.metadata["source"]) == ("page_reading", text, "vision")
    assert page.markdown[block.metadata["start_offset"] : block.metadata["end_offset"]] == text
    assert page.sections == ["North orchards"]
    metadata = updated.provider_metadata["page_reading"]
    assert (metadata["pages"], metadata["read"], metadata["lines"]) == (3, 3, 6)
    assert report.subjects == 3


def test_every_passage_of_a_page_says_what_it_is_about_and_none_cuts_a_sentence() -> None:
    lines = [f"Orchard {at} is picked by a crew of {at + 40} people." for at in range(30)]
    updated, _report = read_pages(
        _document(1),
        llm=_Reader({"subject": "North orchards", "shown_by": "flag", "lines": lines}),
        policy=_policy(),
        rendered=_Pages(1),
    )

    chunks = chunk_document(updated, "graph", 80, 10)

    assert len(chunks) > 2
    assert all(chunk.section_path[0] == "North orchards" for chunk in chunks)
    block = updated.pages[0].blocks[-1]
    for chunk in chunks[1:]:
        assert chunk.section_path[-1] == PAGE_READING_HEADING
        assert chunk.block_ids == [block.id]
        assert chunk.content.startswith("Orchard") and chunk.content.endswith("people.")


def test_pieces_of_the_reply_and_lines_about_the_page_itself_are_not_kept() -> None:
    lines = [
        '"lines": [',
        '"subject": "North orchards",',
        "The page is about the harvest of the northern orchards.",
        "Not shown.",
        '"The plum row carries the note "ripe in June".",',
        '"North slope" is the older name of what is now "Hill side"',
        "The pear bar runs along the row of the northern slope.",
    ]
    updated, _report = read_pages(
        _document(1),
        llm=_Reader({"subject": "North orchards", "shown_by": "flag", "lines": lines}),
        policy=_policy(),
        rendered=_Pages(1),
    )

    assert updated.pages[0].blocks[-1].text.split("\n") == [
        PAGE_READING_HEADING,
        'The plum row carries the note "ripe in June".',
        *lines[-2:],
    ]


def test_the_page_goes_along_as_picture_places_charts_and_earlier_headings() -> None:
    document = _document()
    document.pages[2].blocks += [
        LayoutBlock(id="c", page_number=3, kind="chart", text="Chart (bar): Yield"),
        LayoutBlock(
            id="v", page_number=3, kind="chart", text="Guessed", metadata={"source": "vision"}
        ),
    ]
    document.pages[2].sections = ["Island orchards"]
    reader = _Reader()
    read_pages(document, llm=reader, policy=_policy(), rendered=_Pages())

    request = reader.requests[2]
    assert base64.b64decode(request.images[0].data_base64) == b"page 3"
    assert request.user == (
        "Document: season plan.pptx, page 3\n\n"
        "Text with places:\n[100-300, 50-90] Slide 3\n\n"
        "Chart data:\nChart (bar): Yield\n\n"
        "Part of the document: Island orchards\n\n"
        "Headings of the pages before:\npage 1: Slide 1\npage 2: Slide 2"
    )
    assert (request.model, request.task_name) == ("vision-model", "page_reading")


def test_a_reading_cut_off_or_running_in_circles_is_asked_for_again() -> None:
    circles = {"subject": "", "shown_by": "", "lines": ["the pear and the plum and "] * 60}
    reader = _Reader(TruncatedChatResponseError("cut off"), circles, _READING)
    updated, report = read_pages(_document(1), llm=reader, policy=_policy(), rendered=_Pages(1))
    assert [request.temperature for request in reader.requests] == [0.0, 0.3, 0.6]
    assert "The pear bar" in updated.pages[0].markdown
    assert report.outcomes == {"read": 1}

    stuck = _Reader(circles)
    updated, report = read_pages(_document(1), llm=stuck, policy=_policy(), rendered=_Pages(1))
    assert len(stuck.requests) == 3
    assert report.outcomes == {"unusable": 1}
    assert updated.pages == _document(1).pages


def test_a_failed_page_is_tried_once_more_and_never_fails_the_document() -> None:
    busy = _Reader(RuntimeError("no room"), _READING)
    updated, report = read_pages(_document(), llm=busy, policy=_policy(), rendered=_Pages())
    assert report.outcomes == {"read": 3}
    assert all(PAGE_READING_HEADING in page.markdown for page in updated.pages)

    down = _Reader(RuntimeError("no room"))
    updated, report = read_pages(_document(), llm=down, policy=_policy(), rendered=_Pages())
    assert report.outcomes == {"failed": 3} and len(down.requests) == 6
    assert updated.pages == _document().pages


def test_pages_past_the_limit_are_counted_and_not_read() -> None:
    reader = _Reader()
    updated, report = read_pages(
        _document(), llm=reader, policy=_policy(max_per_document=1), rendered=_Pages()
    )

    assert len(reader.requests) == 1 and len(updated.pages) == 3
    assert report.skipped == {"over_limit": 2}


def test_a_page_read_before_is_not_sent_again() -> None:
    store: dict[str, Mapping[str, Any]] = {}
    for reader, calls in ((_Reader(), 3), (_Reader(), 0)):
        updated, report = read_pages(
            _document(),
            llm=reader,
            policy=_policy(),
            rendered=_Pages(),
            cached_reading=store.get,
            store_reading=store.__setitem__,
        )
        assert len(reader.requests) == calls
        assert "The pear bar" in updated.pages[2].markdown
    assert report.outcomes == {"cached": 3}


class _Parser:
    """A parser of three pages that draws as many as the test says."""

    def __init__(self) -> None:
        self.drawn: int | str = 3

    def parse(self, file: InputFile, options: OcrOptions) -> ParsedDocument:
        return _document()

    def draws_pages(self, file: InputFile) -> bool:
        return self.drawn != "no_libreoffice"

    @contextmanager
    def rendered_pages(self, file: InputFile, max_side_px: int) -> Iterator[RenderedPages]:
        if isinstance(self.drawn, str):
            raise PagesNotRenderedError(self.drawn)
        yield _Pages(self.drawn)


def _pipeline(tmp_path: Path, parser: _Parser, reader: _Reader, **ocr: Any) -> KgProcessorPipeline:
    (tmp_path / "input").mkdir(exist_ok=True)
    settings = Settings.load(
        overrides={
            "job": {"job_id": "pages", "graph_id": "graph"},
            "files": {"input_path": tmp_path / "input"},
            "ocr": {"provider": "builtin_text", "read_pages": True, **ocr},
            "llm": {"provider": "fake", "model": "fake"},
            "embedding": {"provider": "hash", "dimension": 16},
            "writer": {"provider": "local_artifacts", "output_path": tmp_path / "out"},
        }
    )
    return KgProcessorPipeline(
        settings=settings,
        file_source=build_file_source(settings),
        ocr=cast(OcrProvider, parser),
        llm=cast(LlmProvider, reader),
        embeddings=build_embedding_provider(settings),
        writer=build_writer(settings),
        cache=LocalJsonCache(tmp_path / "cache"),
    )


_FILE = InputFile(
    id="file_1",
    path=Path("season plan.pptx"),
    source_uri="file:///plans/season%20plan.pptx",
    checksum="sha",
    mime_type="application/octet-stream",
    size_bytes=1,
)


def test_the_pipeline_reads_pages_once_and_again_when_the_settings_change(tmp_path: Path) -> None:
    reader = _Reader()

    def parse(**ocr: Any) -> tuple[ParsedDocument, str, bool]:
        return _pipeline(tmp_path, _Parser(), reader, **ocr)._parse_file(_FILE, OcrOptions())

    document, key, hit = parse()
    assert not hit and len(reader.requests) == 3
    assert "The pear bar" in document.pages[0].markdown
    event = ocr_trace_event(_FILE, document, key, False)
    assert event["page_reading"]["read"] == 3

    assert parse()[1:] == (key, True)
    # How fast pages are read changes nothing that is read.
    assert parse(page_parallelism=2, page_timeout_seconds=9)[1:] == (key, True)
    _document_again, other, hit = parse(page_max_side_px=1000)
    assert other != key and not hit
    plain, off, _hit = parse(read_pages=False)
    assert off not in {key, other}
    assert PAGE_READING_HEADING not in plain.pages[0].markdown


@pytest.mark.parametrize("drawn", [2, "not_drawn", "no_libreoffice"])
def test_pages_that_cannot_be_read_leave_the_document_as_parsed(
    tmp_path: Path, drawn: int | str
) -> None:
    parser = _Parser()
    parser.drawn = drawn
    pipeline = _pipeline(tmp_path, parser, _Reader())

    document, _key, _hit = pipeline._parse_file(_FILE, OcrOptions())

    reason = "page_count_differs" if drawn == 2 else drawn
    assert document.provider_metadata["page_reading"] == {"skipped_all": reason}
    assert document.pages == _document().pages
    assert pipeline._parse_file(_FILE, OcrOptions())[2]


def test_a_worker_that_can_draw_reads_what_another_could_only_parse(tmp_path: Path) -> None:
    without = _Parser()
    without.drawn = "no_libreoffice"
    _pipeline(tmp_path, without, _Reader())._parse_file(_FILE, OcrOptions())
    reader = _Reader()

    document, _key, hit = _pipeline(tmp_path, _Parser(), reader)._parse_file(_FILE, OcrOptions())

    assert not hit and len(reader.requests) == 3
    assert "The pear bar" in document.pages[0].markdown


def test_a_file_without_pages_is_left_without_remark(tmp_path: Path) -> None:
    parser = _Parser()
    parser.drawn = "format_without_pages"

    document, _key, _hit = _pipeline(tmp_path, parser, _Reader())._parse_file(_FILE, OcrOptions())

    assert "page_reading" not in document.provider_metadata


def test_a_model_that_refuses_pictures_is_not_sent_them_all() -> None:
    request = httpx.Request("POST", "http://model.test")
    refusal = httpx.HTTPStatusError(
        "no images", request=request, response=httpx.Response(400, request=request)
    )
    reader = _Reader(refusal)

    updated, report = read_pages(_document(9), llm=reader, policy=_policy(), rendered=_Pages(9))

    assert len(reader.requests) == 3
    assert report.outcomes == {"rejected": 9}
    assert updated.pages == _document(9).pages


def test_a_model_without_images_leaves_the_document_as_parsed(tmp_path: Path) -> None:
    reader = _Reader()
    reader.images = False

    document, _key, _hit = _pipeline(tmp_path, _Parser(), reader)._parse_file(_FILE, OcrOptions())

    assert document.provider_metadata["page_reading"] == {"skipped_all": "llm_cannot_take_images"}
    assert not reader.requests


def test_how_fast_pages_are_read_does_not_change_which_workers_may_claim_a_run() -> None:
    base, tuned, larger = (
        Settings.load(overrides={"ocr": {"read_pages": True, **ocr}})
        for ocr in (
            {},
            {"page_parallelism": 3, "page_timeout_seconds": 9},
            {"page_max_side_px": 1000},
        )
    )

    digest = distributed_processing_config_digest(base)
    assert digest == distributed_processing_config_digest(tuned)
    assert digest != distributed_processing_config_digest(larger)


def _pages(*texts: str) -> ParsedDocument:
    document = _document(len(texts))
    for page, text in zip(document.pages, texts, strict=True):
        page.markdown = page.raw_text = text
        page.blocks = []
    return document


_TEMPLATE = "Season plan / draft"
_DECK = (
    f"{_TEMPLATE}\nOrchard review",
    f"{_TEMPLATE}\nAna Example\nVisits : \nNorway",
    f"{_TEMPLATE}\nYield\nPears rose by a third after the drip lines were laid.",
    "Harvest\nPlums came in two weeks early.",
    f"{_TEMPLATE}\nVisits: Peru",
    "Harvest\nPears came late.",
)


def test_pages_after_a_divider_carry_the_part_it_opens() -> None:
    def reading(opens: str = "") -> dict[str, Any]:
        return {"subject": "not shown", "shown_by": "not shown", "opens_part": opens, "lines": []}

    reader = _Reader(
        reading("Orchard review"),
        reading("Visits : Norway"),
        reading(),
        # A title the page does not print opens nothing.
        reading("Harvest in Chile"),
        reading("Visits: Peru"),
        reading(),
    )
    read, report = read_pages(
        _pages(*_DECK), llm=reader, policy=_policy(), rendered=_Pages(len(_DECK))
    )

    assert [page.sections for page in read.pages] == [
        [],
        [],
        ["Visits : Norway"],
        ["Visits : Norway"],
        [],
        ["Visits: Peru"],
    ]
    assert report.as_metadata()["parts"] == 2


def test_the_parts_a_deck_marks_itself_are_kept() -> None:
    document = _pages(*_DECK)
    document.pages[3].sections = ["Field notes"]
    reader = _Reader({**_READING, "subject": "not shown", "opens_part": "Visits: Peru"})

    read, _report = read_pages(document, llm=reader, policy=_policy(), rendered=_Pages(len(_DECK)))

    assert [page.sections for page in read.pages] == [[], [], [], ["Field notes"], [], []]


def test_a_heading_is_the_pages_own_where_its_first_line_is_the_templates() -> None:
    reader = _Reader()
    read_pages(_pages(*_DECK), llm=reader, policy=_policy(), rendered=_Pages(len(_DECK)))

    assert reader.requests[3].user.endswith(
        "Headings of the pages before:\n"
        f"page 1: Orchard review ({_TEMPLATE})\n"
        f"page 2: Ana Example Visits : Norway ({_TEMPLATE})\n"
        f"page 3: Yield Pears rose by a third after the drip lines were laid. ({_TEMPLATE})"
    )


def test_a_part_ends_where_the_deck_returns_to_its_own_pages() -> None:
    own = "Grower scorecard: is the season on track\n"
    texts = [
        own + "1 Water",
        own + "2 Soil",
        "Guest talk: Norway",
        "Drip lines cut water use by a third.",
        own + "3 Labour",
        "Notes on the scorecard",
        own + "4 Price",
    ]
    empty = {"subject": "not shown", "shown_by": "not shown", "opens_part": "", "lines": []}
    divider = {**empty, "opens_part": "Guest talk: Norway"}
    reader = _Reader(empty, empty, divider, empty)

    read, _report = read_pages(
        _pages(*texts), llm=reader, policy=_policy(), rendered=_Pages(len(texts))
    )

    assert [page.sections for page in read.pages] == [
        [],
        [],
        [],
        ["Guest talk: Norway"],
        [],
        [],
        [],
    ]


def test_a_title_left_open_goes_on_and_a_divider_after_another_is_part_of_it() -> None:
    texts = [
        "Orchard review",
        "Ana Example\nSite visit:\nNorway",
        "Setting the scene",
        "Drip lines cut water use by a third.",
        "Harvest",
        "Plums came early.",
    ]

    def opens(title: str) -> dict[str, Any]:
        return {"subject": "not shown", "shown_by": "", "opens_part": title, "lines": []}

    reader = _Reader(
        *(opens(title) for title in ("", "Site visit:", "Setting the scene", "", "Harvest", ""))
    )
    read, _report = read_pages(
        _pages(*texts), llm=reader, policy=_policy(), rendered=_Pages(len(texts))
    )

    assert read.pages[3].sections == ["Site visit: Norway", "Setting the scene"]
    assert read.pages[5].sections == ["Harvest"]
