# SPDX-License-Identifier: Apache-2.0
"""The pages of a PDF or slide deck drawn as pictures, with where their text stands.

What belongs to what on a page - a value to its column, a marker to its date -
is often said only by where things stand, which a parser's text does not keep.
Here a page is drawn as a reader sees it, and each line of its text comes with
its place on the page.

PDFium draws the pages. LibreOffice first turns a slide deck into a PDF, under
the same precautions as a legacy deck (see ``legacy_office``); it is optional on
a worker, and without it a deck's pages stay undrawn. Hidden slides are drawn
too, because the parser reads them, so page numbers agree.

PDFium runs in a process of its own: it is not safe to call from several
threads, and a file made to break it then costs one page rather than the worker.
Pages are drawn one at a time as they are asked for, so that no more than the
pages being read are ever in memory.
"""

from __future__ import annotations

import importlib
import io
import json
import logging
import multiprocessing
import shutil
import tempfile
import threading
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from multiprocessing.connection import Connection
from multiprocessing.context import SpawnProcess
from pathlib import Path, PurePosixPath
from typing import Any

import pypdfium2 as pdfium  # type: ignore[import-untyped]

from kg_processor.adapters.ocr.legacy_office import (
    LEGACY_PRESENTATION_SUFFIX,
    LegacyOfficeUnavailableError,
    converted_pptx,
    run_soffice,
    soffice_command,
)
from kg_processor.ports.ocr import PageLine, PagePicture, PagesNotRenderedError, RenderedPages

logger = logging.getLogger(__name__)

_DECK_SUFFIXES = frozenset({".pptx", ".pptm", LEGACY_PRESENTATION_SUFFIX})
DECK_TIMEOUT_SECONDS = 600
PAGE_TIMEOUT_SECONDS = 120
# What a deck may unpack to, its films aside, before LibreOffice is given it.
MAX_DECK_BYTES = 1024 * 1024 * 1024
_MAX_PROCESS_BYTES = 2 * 1024 * 1024 * 1024
_PDF_TARGET = "pdf:impress_pdf_Export:" + json.dumps(
    {"ExportHiddenSlides": {"type": "boolean", "value": "true"}}, separators=(",", ":")
)
# Films and sound: nothing of them is on the page but the still picture kept
# beside them, and LibreOffice would load each one whole.
_FILMS = (
    ".aac .aif .aiff .asf .avi .flv .m4a .m4v .mid .mkv .mov .mp3 .mp4 .mpeg .mpg .ogg .ogv "
    ".wav .webm .wma .wmv"
)
_FILM_SUFFIXES = frozenset(_FILMS.split())
# Data that add-ins store in a deck. No page shows it, and some decks gather so
# many parts of it that LibreOffice cannot open them.
_ADD_IN_DATA = "customXml/"
# A photograph fills a PNG this large, more than some model services accept; as
# JPEG it loses nothing a reader sees. Words and lines stay exact in the PNG.
_MAX_PNG_BYTES = 3 * 1024 * 1024
_JPEG_QUALITY = 90
# Text is placed in thousandths of the page.
_SCALE = 1000
_MAX_PAGE_CHARACTERS = 50_000
# Lines whose tops lie this near each other (in thousandths) are listed left to right.
_SAME_ROW = 8


def draws_pages(path: Path) -> bool:
    """Whether this worker can draw a file of this format: any PDF, a deck with LibreOffice."""

    suffix = path.suffix.lower()
    return suffix == ".pdf" or (suffix in _DECK_SUFFIXES and soffice_command() is not None)


@contextmanager
def rendered_pages(path: Path, max_side_px: int) -> Iterator[RenderedPages]:
    """Open a PDF's or deck's pages, each drawn when asked for.

    Raises ``PagesNotRenderedError`` when the format has no drawn pages, the
    worker has no LibreOffice for a deck, or the file cannot be drawn.
    """

    suffix = path.suffix.lower()
    if suffix != ".pdf" and suffix not in _DECK_SUFFIXES:
        raise PagesNotRenderedError("format_without_pages")
    with tempfile.TemporaryDirectory(prefix="kg-pages-") as folder:
        try:
            pdf = path if suffix == ".pdf" else _deck_as_pdf(path, Path(folder))
            pages = _PdfPages(pdf, max_side_px)
        except LegacyOfficeUnavailableError as error:
            raise PagesNotRenderedError("no_libreoffice", str(error)) from error
        except (ValueError, RuntimeError, OSError, zipfile.BadZipFile) as error:
            raise PagesNotRenderedError("not_drawn", str(error)) from error
        try:
            yield pages
        finally:
            pages.close()


def _deck_as_pdf(path: Path, folder: Path) -> Path:
    command = soffice_command()
    if not command:
        raise LegacyOfficeUnavailableError("drawing a deck's pages needs LibreOffice on the worker")
    if path.suffix.lower() == LEGACY_PRESENTATION_SUFFIX:
        # The conversion its text was read from, so both have the same slides.
        path = converted_pptx(path)
    deck = folder / "deck.pptx"
    _copy_what_pages_show(path, deck)
    return run_soffice(command, deck, target=_PDF_TARGET, timeout=DECK_TIMEOUT_SECONDS)


def _copy_what_pages_show(source: Path, target: Path) -> None:
    """Copy a deck without add-in data and with its films emptied, so each film stays named."""

    with zipfile.ZipFile(source) as deck:
        members = [
            member for member in deck.infolist() if not member.filename.startswith(_ADD_IN_DATA)
        ]
        films = {
            member.filename
            for member in members
            if PurePosixPath(member.filename).suffix.lower() in _FILM_SUFFIXES
        }
        kept = sum(member.file_size for member in members if member.filename not in films)
        if kept > MAX_DECK_BYTES:
            raise ValueError(f"the deck unpacks to more than {MAX_DECK_BYTES} bytes")
        if not films and len(members) == len(deck.infolist()):
            shutil.copyfile(source, target)
            return
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as copy:
            for member in members:
                if member.filename in films:
                    copy.writestr(member.filename, b"")
                    continue
                with deck.open(member) as read, copy.open(member.filename, "w") as written:
                    shutil.copyfileobj(read, written)


class _PdfPages:
    """A PDF's pages, drawn by a PDFium process that is started again if a page ends it."""

    def __init__(self, path: Path, max_side_px: int) -> None:
        self._path = path
        self._max_side_px = max_side_px
        self._lock = threading.Lock()
        self._process: SpawnProcess | None = None
        self._connection: Connection | None = None
        self._count: int = self._start()

    @property
    def count(self) -> int:
        """How many pages the PDF has."""

        return self._count

    def page(self, number: int) -> PagePicture:
        """Draw one page, counted from 1."""

        with self._lock:
            if self._connection is None:
                self._start()
            media_type, data, lines = self._ask(number)
        return PagePicture(media_type, data, [PageLine(*line) for line in lines])

    def close(self) -> None:
        """End the PDFium process."""

        if self._connection is not None:
            self._connection.close()
            self._connection = None
        if self._process is not None:
            self._process.terminate()
            self._process.join(timeout=5)
            self._process = None

    def _start(self) -> int:
        context = multiprocessing.get_context("spawn")
        self._connection, child = context.Pipe()
        self._process = context.Process(
            target=_draw_pages, args=(str(self._path), self._max_side_px, child), daemon=True
        )
        self._process.start()
        child.close()
        return int(self._ask(None))

    def _ask(self, number: int | None) -> Any:
        """What the process answers for a page; one that does not answer is ended.

        Its first answer, how many pages there are, it gives unasked.
        """

        connection = self._connection
        assert connection is not None
        try:
            if number is not None:
                connection.send(number)
            if not connection.poll(PAGE_TIMEOUT_SECONDS):
                raise TimeoutError(f"PDFium did not answer within {PAGE_TIMEOUT_SECONDS} s")
            drawn, answer = connection.recv()
        except (OSError, EOFError) as error:
            self.close()
            raise RuntimeError(f"PDFium stopped: {error or type(error).__name__}") from error
        if not drawn:
            raise RuntimeError(f"PDFium: {answer}")
        return answer


def _draw_pages(path: str, max_side_px: int, connection: Connection) -> None:
    """The PDFium process: say how many pages there are, then draw those asked for."""

    _limit_memory()
    try:
        document = pdfium.PdfDocument(path)
        connection.send((True, len(document)))
    except Exception as error:  # noqa: BLE001 - told to the worker, which decides.
        connection.send((False, f"{type(error).__name__}: {error}"))
        return
    # Ends when the worker closes its side, or is gone.
    with suppress(EOFError, OSError):
        while True:
            number = connection.recv()
            try:
                answer: tuple[bool, object] = (True, _draw(document, number - 1, max_side_px))
            except Exception as error:  # noqa: BLE001 - one page's failure, not the document's.
                answer = (False, f"{type(error).__name__}: {error}")
            connection.send(answer)


def _limit_memory() -> None:
    """Cap the process's memory before it opens a file; macOS allows no such cap."""

    with suppress(ModuleNotFoundError, OSError, ValueError):
        resource = importlib.import_module("resource")
        resource.setrlimit(resource.RLIMIT_AS, (_MAX_PROCESS_BYTES, _MAX_PROCESS_BYTES))


def _draw(document: Any, index: int, max_side_px: int) -> tuple[str, bytes, list[PageLine]]:
    page = document[index]
    try:
        image = page.render(scale=max_side_px / max(*page.get_size(), 1)).to_pil().convert("RGB")
        lines = _text_lines(page)
    finally:
        page.close()
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    if buffer.tell() <= _MAX_PNG_BYTES:
        return "image/png", buffer.getvalue(), lines
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=_JPEG_QUALITY)
    return "image/jpeg", buffer.getvalue(), lines


def _text_lines(page: Any) -> list[PageLine]:
    """The page's text by the lines it is set in, top to bottom, with their places.

    PDFium gives characters, in the order the file draws them. One further from
    the one before than a character is large starts a line of its own, so the
    cells of a table's row stay apart, each over its own column.
    """

    text_page = page.get_textpage()
    lines: list[PageLine] = []
    words = ""
    box: tuple[float, float, float, float] | None = None
    last = (0.0, 0.0, 0.0, 0.0)
    space = False

    def end_line() -> None:
        nonlocal words, box, space
        if box is not None and (placed := _placed(page, words, box)) is not None:
            lines.append(placed)
        words, box, space = "", None, False

    try:
        for index in range(min(text_page.count_chars(), _MAX_PAGE_CHARACTERS)):
            character = chr(pdfium.raw.FPDFText_GetUnicode(text_page, index))
            if character in "\r\n":
                end_line()
                continue
            if character.isspace():
                space = True
                continue
            if not character.isprintable():
                continue
            left, bottom, right, top = text_page.get_charbox(index, loose=True)
            if box is not None:
                size = max(last[2] - last[0], last[3] - last[1])
                across = max(left - last[2], last[0] - right)
                along = max(bottom - last[3], last[1] - top)
                if max(across, along) > size:
                    end_line()
            words += f" {character}" if space and words else character
            space = False
            last = (left, bottom, right, top)
            box = (
                last
                if box is None
                else (
                    min(box[0], left),
                    min(box[1], bottom),
                    max(box[2], right),
                    max(box[3], top),
                )
            )
        end_line()
    finally:
        text_page.close()
    return sorted(lines, key=lambda line: (round(line.top / _SAME_ROW), line.left))


def _placed(page: Any, words: str, box: tuple[float, float, float, float]) -> PageLine | None:
    """A line at its place on the page as drawn, turned or cut; None when it is off the page."""

    raw = pdfium.raw
    corners = []
    for x, y in (box[:2], box[2:]):
        across, down = raw.c_int(), raw.c_int()
        raw.FPDF_PageToDevice(page, 0, 0, _SCALE, _SCALE, 0, x, y, across, down)
        corners.append((across.value, down.value))
    (left, right), (top, bottom) = (sorted(side) for side in zip(*corners, strict=True))
    if right < 0 or bottom < 0 or left > _SCALE or top > _SCALE:
        return None
    return PageLine(words, max(left, 0), max(top, 0), min(right, _SCALE), min(bottom, _SCALE))
