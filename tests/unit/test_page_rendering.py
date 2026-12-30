"""A deck's or PDF's pages are drawn one at a time, with where their text stands."""

from __future__ import annotations

import io
import shutil
import stat
import zipfile
from contextlib import AbstractContextManager
from pathlib import Path

import pytest
from PIL import Image

from kg_processor.adapters.ocr import page_rendering
from kg_processor.adapters.ocr.builtin_text import BuiltinTextOcrProvider
from kg_processor.adapters.ocr.data_routing import DataFileRoutingOcrProvider
from kg_processor.adapters.ocr.legacy_office import SOFFICE_ENV
from kg_processor.adapters.ocr.page_rendering import draws_pages, rendered_pages
from kg_processor.adapters.ocr.staged import StagedFileOcr
from kg_processor.domain.documents import InputFile, ParsedDocument
from kg_processor.ports.ocr import OcrOptions, PagesNotRenderedError, RenderedPages


def pdf(*pages: str, page_extra: str = "") -> bytes:
    """A PDF of 400 by 200 points per page, each with the drawing commands given."""

    kids = " ".join(f"{4 + 2 * at} 0 R" for at in range(len(pages)))
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for at, content in enumerate(pages):
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 200] {page_extra} "
            f"/Contents {5 + 2 * at} 0 R /Resources << /Font << /F1 3 0 R >> >> >>".encode()
        )
        objects.append(f"<< /Length {len(content)} >>\nstream\n{content}\nendstream".encode())
    body = b"".join(b"%d 0 obj\n%s\nendobj\n" % (at, item) for at, item in enumerate(objects, 1))
    return b"%PDF-1.4\n" + body + b"trailer << /Root 1 0 R >>\n%%EOF"


def words(text: str, x: int, y: int) -> str:
    return f"BT /F1 12 Tf {x} {y} Td ({text}) Tj ET\n"


def deck(path: Path, *films: str) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("ppt/presentation.xml", "<p/>")
        archive.writestr("ppt/media/image1.png", b"still")
        archive.writestr("customXml/item1.xml", b"<notes/>")
        for film in films:
            archive.writestr(f"ppt/media/{film}", b"moving pictures")
    return path


def fake_soffice(tmp_path: Path, answer: bytes) -> Path:
    """A stand-in for soffice that keeps the deck it was given and answers with a PDF."""

    (tmp_path / "answer.pdf").write_bytes(answer)
    script = tmp_path / "fake-soffice"
    script.write_text(
        "#!/bin/sh\n"
        f'echo "$@" >> "{tmp_path / "soffice.log"}"\n'
        'out=""; prev=""\n'
        'for arg in "$@"; do [ "$prev" = "--outdir" ] && out="$arg"; prev="$arg"; done\n'
        f'cp "$prev" "{tmp_path / "given.pptx"}"\n'
        f'cp "{tmp_path / "answer.pdf"}" "$out/deck.pdf"\n'
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def test_a_pdf_page_is_drawn_with_each_cell_at_its_own_place(tmp_path: Path) -> None:
    path = tmp_path / "harvest.pdf"
    table = (
        words("Early plums", 40, 150) + words("Late plums", 240, 150) + words("31", 40, 50)
    ) + words("47", 240, 50)
    path.write_bytes(pdf(words("Orchard", 40, 100), table))

    with rendered_pages(path, 800) as pages:
        assert pages.count == 2
        page = pages.page(2)

    with Image.open(io.BytesIO(page.data)) as image:
        assert image.size == (800, 400)
    assert page.media_type == "image/png"
    assert [line.text for line in page.lines] == ["Early plums", "Late plums", "31", "47"]
    early, late, first, second = page.lines
    assert (early.left, late.left) == (100, 600)
    assert first.left == early.left and second.left == late.left
    assert early.bottom < first.top


def test_text_on_a_turned_page_is_placed_as_the_page_is_seen(tmp_path: Path) -> None:
    path = tmp_path / "turned.pdf"
    path.write_bytes(
        pdf(words("Top left", 40, 180) + words("Bottom left", 40, 20), page_extra="/Rotate 90")
    )

    with rendered_pages(path, 400) as pages:
        page = pages.page(1)

    with Image.open(io.BytesIO(page.data)) as image:
        assert image.size == (200, 400)
    places = {line.text: line for line in page.lines}
    # Turned a quarter clockwise, what was at the bottom stands on the left.
    assert places["Bottom left"].right < places["Top left"].left


def test_a_page_that_ends_the_drawing_process_costs_only_itself(tmp_path: Path) -> None:
    path = tmp_path / "two.pdf"
    path.write_bytes(pdf(words("One", 40, 100), words("Two", 40, 100)))

    with rendered_pages(path, 400) as pages:
        assert isinstance(pages, page_rendering._PdfPages)
        assert pages._process is not None
        pages._process.kill()
        pages._process.join()
        with pytest.raises(RuntimeError, match="PDFium stopped"):
            pages.page(1)
        assert [line.text for line in pages.page(2).lines] == ["Two"]
        with pytest.raises(RuntimeError, match="PDFium"):
            pages.page(9)
        assert [line.text for line in pages.page(1).lines] == ["One"]


def test_a_deck_is_drawn_with_its_hidden_slides_and_without_its_films(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(SOFFICE_ENV, str(fake_soffice(tmp_path, pdf(words("Ferry", 40, 100)))))

    with rendered_pages(deck(tmp_path / "ferries; rm.pptx", "tour.MP4"), 400) as pages:
        assert pages.count == 1
        assert [line.text for line in pages.page(1).lines] == ["Ferry"]

    call = (tmp_path / "soffice.log").read_text()
    assert "ExportHiddenSlides" in call
    assert call.strip().endswith("deck.pptx") and "ferries" not in call
    with zipfile.ZipFile(tmp_path / "given.pptx") as given:
        assert given.read("ppt/media/tour.MP4") == b""
        assert given.read("ppt/media/image1.png") == b"still"
        # Add-in data is on no page, and thousands of parts of it stop LibreOffice.
        assert not [name for name in given.namelist() if name.startswith("customXml/")]


def test_pages_that_cannot_be_drawn_say_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def reason(path: Path) -> str:
        with pytest.raises(PagesNotRenderedError) as raised, rendered_pages(path, 400):
            pass
        return raised.value.reason

    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"not a pdf")
    assert reason(broken) == "not_drawn"
    assert reason(tmp_path / "visits.csv") == "format_without_pages"

    monkeypatch.setenv(SOFFICE_ENV, str(fake_soffice(tmp_path, b"")))
    not_a_deck = tmp_path / "text.pptx"
    not_a_deck.write_text("text")
    assert reason(not_a_deck) == "not_drawn"
    monkeypatch.setattr(page_rendering, "MAX_DECK_BYTES", 3)
    assert reason(deck(tmp_path / "large.pptx")) == "not_drawn"

    monkeypatch.delenv(SOFFICE_ENV)
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert reason(deck(tmp_path / "ferries.pptx")) == "no_libreoffice"


class _Service:
    """An OCR service that reads text and draws nothing."""

    def parse(self, file: InputFile, options: OcrOptions) -> ParsedDocument:
        raise AssertionError("pages are drawn from the file, not parsed")


class _Drawing(_Service):
    """Records the file whose pages it was asked for."""

    def __init__(self) -> None:
        self.asked: list[Path] = []

    def draws_pages(self, file: InputFile) -> bool:
        return draws_pages(file.path)

    def rendered_pages(
        self, file: InputFile, max_side_px: int
    ) -> AbstractContextManager[RenderedPages]:
        self.asked.append(file.path)
        return rendered_pages(file.path, max_side_px)


def _file(path: Path) -> InputFile:
    return InputFile(
        id="file_1",
        path=path,
        source_uri=f"@DB.SCHEMA.DOCS/{path.name}",
        checksum="sha",
        mime_type="application/pdf",
        size_bytes=1,
    )


def test_the_builtin_parser_draws_the_pages_of_what_a_service_read(tmp_path: Path) -> None:
    path = tmp_path / "ferries.pdf"
    path.write_bytes(pdf(words("Ferry", 40, 100)))

    for provider in (BuiltinTextOcrProvider(), DataFileRoutingOcrProvider(_Service())):
        with provider.rendered_pages(_file(path), 300) as pages:
            assert pages.count == 1

    routed = DataFileRoutingOcrProvider(_Service(), builtin=_Service())
    with pytest.raises(PagesNotRenderedError):
        routed.rendered_pages(_file(path), 300)


def test_a_staged_files_pages_are_drawn_from_its_local_copy() -> None:
    def download(_source_uri: str, directory: Path) -> Path:
        target = directory / "copy"
        target.write_bytes(pdf(words("Ferry", 40, 100)))
        return target

    drawing = _Drawing()
    staged = StagedFileOcr(drawing, download)
    assert staged.draws_pages(_file(Path("uploads/ferries.pdf")))
    assert not staged.draws_pages(_file(Path("uploads/ferries.csv")))
    with staged.rendered_pages(_file(Path("uploads/ferries.pdf")), 300) as pages:
        assert pages.count == 1
    assert drawing.asked[0].name == "ferries.pdf" and drawing.asked[0].is_absolute()
    staged.close()

    with pytest.raises(PagesNotRenderedError):
        StagedFileOcr(_Service(), download).rendered_pages(_file(Path("a.pdf")), 300)
