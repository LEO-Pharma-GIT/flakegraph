# SPDX-License-Identifier: Apache-2.0
"""Local parser for text-native documents: text, PDF, Office and HTML.

It reads what a file states without a model or OCR. Office files keep their
structure: slides read title first and then in reading order, tables become
table blocks (``domain.tables``), charts are read from the values their parts
cache (``office_charts``), speaker notes follow their slide, and pictures are
listed as assets whose bytes ``read_image_bytes`` returns on request.
"""

from __future__ import annotations

import codecs
import csv
import importlib
import io
import math
import multiprocessing
import re
import subprocess
import sys
import zipfile
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, suppress
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from html.parser import HTMLParser
from itertools import islice, pairwise
from multiprocessing.connection import Connection
from pathlib import Path, PurePosixPath
from time import monotonic
from typing import Any
from xml.etree.ElementTree import Element

import pypdfium2 as pdfium  # type: ignore[import-untyped]
from defusedxml import ElementTree
from pypdf import PdfReader
from pypdf.errors import LimitReachedError

from kg_processor.adapters.ocr.chart_labels import Label, PlacedChart, Swatch, name_chart
from kg_processor.adapters.ocr.data_files import DATA_FILE_SUFFIXES, read_data_file
from kg_processor.adapters.ocr.legacy_office import LEGACY_PRESENTATION_SUFFIX, converted_pptx
from kg_processor.adapters.ocr.office_charts import (
    EmptyChartError,
    PlotArea,
    read_chart,
    read_plot_area,
    read_series_colours,
    shape_colours,
)
from kg_processor.adapters.ocr.office_images import (
    content_type_for_member,
    image_facts,
    pdf_image_bytes,
    pdf_page_images,
)
from kg_processor.adapters.ocr.page_builder import BLOCK_BREAK, LINE_BREAK, PageBuilder
from kg_processor.adapters.ocr.page_rendering import draws_pages, rendered_pages
from kg_processor.adapters.ocr.slide_calendars import CalendarShape, calendar_lines
from kg_processor.adapters.ocr.slide_sections import SlideSections, divider_rank
from kg_processor.adapters.ocr.table_structure import (
    GridCell,
    HtmlTableCollector,
    build_rows,
    table_from_rows,
)
from kg_processor.adapters.ocr.vector_pictures import VECTOR_SUFFIXES, drawn_picture
from kg_processor.application.data_tables import SheetGrid, read_data_tables
from kg_processor.domain.data_tables import DataTable
from kg_processor.domain.documents import (
    InputFile,
    ParsedAsset,
    ParsedDocument,
    ParsedPage,
)
from kg_processor.domain.ids import stable_id
from kg_processor.domain.tables import (
    CALENDAR_HEADING,
    ChartData,
    TableData,
    is_placeholder_series_name,
    render_chart,
    render_table,
)
from kg_processor.ports.ocr import NoTextReadError, OcrOptions, RenderedPages, parse_page_range

MAX_OFFICE_ENTRY_BYTES = 25 * 1024 * 1024
# PowerPoint packages read as they are: a macro-enabled deck differs only in its
# main content type and a macro part the parser never opens.
PRESENTATION_SUFFIXES = frozenset({".pptx", ".pptm"})
MAX_OFFICE_TOTAL_BYTES = 200 * 1024 * 1024
MAX_TEXT_BYTES = 50 * 1024 * 1024
MAX_PDF_SOURCE_BYTES = 200 * 1024 * 1024
MAX_PDFIUM_FALLBACK_MEMORY_BYTES = 1024 * 1024 * 1024
MAX_PDFIUM_FALLBACK_TEXT_BYTES = 50 * 1024 * 1024
MAX_PDFIUM_FALLBACK_PAGES = 10_000
PDFIUM_FALLBACK_TIMEOUT_SECONDS = 120
MAX_PDF_RSS_SAMPLE_FAILURES = 3
MAX_OFFICE_XML_DEPTH = 256
# Two-column detection: a page needs this many text lines to be judged, runs on
# one baseline sit within these points of each other, the gutter is this share
# of the page width, and an interleaved page crosses it at least this often and
# on at least this share of its lines.
_MIN_COLUMN_LINES = 10
_SAME_LINE_POINTS = 2.0
_COLUMN_GUTTER_FRACTION = 0.04
_MIN_INTERLEAVED_CROSSINGS = 6
_INTERLEAVED_LINE_SHARE = 0.3
_OFFICE_READ_CHUNK_BYTES = 1024 * 1024
_ENCODING_SNIFF_BYTES = 4096
_UTF32_MIN_SNIFF_BYTES = 8
_UTF16_MIN_SNIFF_BYTES = 4
_UTF32_ZERO_LANE_RATIO = 0.8
_UTF16_ZERO_LANE_RATIO = 0.6
_UTF16_NONZERO_LANE_RATIO = 0.2
# A superscript written as a number: an exponent, or a footnote's mark.
_RAISED_NUMBER_RE = re.compile(r"[+\-−]?\d+(?:[.,]\d+)*\s*")
_CONTENT_CHARSET_RE = re.compile(r"\bcharset\s*=\s*([A-Za-z0-9._:-]+)", re.IGNORECASE)
# Delimited text files: their rows are records under a header, as a sheet's are.
DELIMITED_SUFFIXES = frozenset({".csv", ".tsv"})
_TEXT_BOMS = (
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)


class _EncryptedPdfError(ValueError):
    """Identify password-protected PDFs without suppressing parser fallback errors."""


class BuiltinTextOcrProvider:
    """Deterministic local parser for tests and text-native documents.

    This adapter does not attempt image OCR. It is intentionally explicit so
    production jobs can choose MinerU, Tesseract, or Snowflake instead of
    silently falling back to basic text extraction.
    """

    def parse(self, file: InputFile, options: OcrOptions) -> ParsedDocument:
        """Parse text-native formats into pages of offset-bearing blocks.

        Office files keep their tables, charts, speaker notes and pictures as
        structured blocks and assets (see ``_DocumentParts``); how many of
        each were found is recorded in the provider metadata.
        """

        suffix = file.path.suffix.lower()
        layout: dict[str, float] = {}
        parts = _DocumentParts(file)
        if suffix in {".txt", ".md", ".markdown"}:
            pages = [_page_from_text(file, 1, _read_text_document(file.path))]
        elif suffix == ".pdf":
            pages, interleaved_ratio = self._parse_pdf(file.path, file, parts)
            if interleaved_ratio is not None:
                layout["interleaved_column_page_ratio"] = interleaved_ratio
        elif suffix == ".docx":
            pages = self._parse_docx(file.path, file, parts)
        elif suffix in {".html", ".htm"}:
            pages = self._parse_html(file.path, file, parts)
        elif suffix in PRESENTATION_SUFFIXES:
            # A macro-enabled deck is the same package; its macro part is never read.
            pages = self._parse_pptx(file.path, file, parts)
        elif suffix == LEGACY_PRESENTATION_SUFFIX:
            pages = self._parse_pptx(converted_pptx(file.path), file, parts)
        elif suffix == ".xlsx":
            pages = self._parse_xlsx(file.path, file, parts)
        elif suffix in DELIMITED_SUFFIXES:
            pages = self._parse_delimited(file.path, file, parts)
        elif suffix in DATA_FILE_SUFFIXES:
            pages = self._parse_data_file(file.path, file, parts)
        else:
            raise ValueError(f"builtin_text OCR does not support {suffix}")
        pages = _select_pages(pages, options.page_range)
        # A scanned PDF has pages and no text layer. Returning it as a parsed
        # document would record the file as successfully OCR'd while it
        # contributes nothing, so the empty result is a failure the caller can
        # route to a parser that reads pixels. A text-native file with nothing
        # in it has nowhere to be routed: it is simply an empty document, and
        # the pipeline records it as one.
        if suffix == ".pdf" and not any(
            page.raw_text.strip() or page.markdown.strip() for page in pages
        ):
            raise NoTextReadError(f"builtin_text extracted no text from {file.source_uri}")
        kept_pages = {page.page_number for page in pages}
        return ParsedDocument(
            file_id=file.id,
            checksum=file.checksum,
            source_uri=file.source_uri,
            mime_type=file.mime_type,
            pages=pages,
            assets=[asset for asset in parts.assets if asset.page_number in kept_pages],
            data_tables=[table for table in parts.data_tables if table.page_number in kept_pages],
            provider_metadata={
                "provider": "builtin_text",
                "language": options.language,
                "page_range": options.page_range,
                **layout,
                **parts.counts(),
            },
        )

    def read_picture(self, file: InputFile, asset: ParsedAsset) -> bytes:
        """Return the bytes of a picture this parser reported for ``file``.

        Raises ``ValueError`` for an asset another parser produced or one
        that cannot be found in the file, and keeps the parser's size limits.
        A Windows metafile or an SVG comes back drawn, as PNG.
        """

        if asset.metadata.get("parser") != _ASSET_PARSER:
            raise ValueError(f"asset {asset.id} was not reported by builtin_text")
        payload = read_image_bytes(file.path, asset)
        content_type = str(asset.metadata.get("content_type") or "").lower()
        return drawn_picture(payload, content_type) if content_type in VECTOR_SUFFIXES else payload

    def draws_pages(self, file: InputFile) -> bool:
        """Whether this worker can draw a file of this format."""

        return draws_pages(file.path)

    def rendered_pages(
        self, file: InputFile, max_side_px: int
    ) -> AbstractContextManager[RenderedPages]:
        """Draw a deck's or PDF's pages (see ``page_rendering``)."""

        return rendered_pages(file.path, max_side_px)

    def _parse_pdf(
        self, path: Path, file: InputFile, parts: _DocumentParts
    ) -> tuple[list[ParsedPage], float | None]:
        """Extract a PDF with pypdf, falling back to PDFium for unusual fonts.

        Both engines preserve one output page per physical PDF page. PDFium is
        intentionally a text fallback rather than OCR: malformed font metadata
        should not force a text-native document through a slower OCR provider or
        collapse its page provenance.

        The second value is the share of measurable pages whose text layer runs
        across two columns line by line (see ``_interleaved_columns``), or None
        when PDFium read the file and no positions were available.

        Embedded pictures are listed on the pypdf path only, as image assets
        with a figure block that has no text: a PDF picture has no alt text
        the parser could write.
        """

        if path.stat().st_size > MAX_PDF_SOURCE_BYTES:
            raise ValueError(f"PDF exceeds the {MAX_PDF_SOURCE_BYTES} byte source limit")
        try:
            reader = PdfReader(str(path))
            if reader.is_encrypted and not reader.decrypt(""):
                raise _EncryptedPdfError(
                    "password-protected PDFs are not supported by builtin_text OCR"
                )
            if len(reader.pages) > MAX_PDFIUM_FALLBACK_PAGES:
                raise ValueError(f"PDF exceeds the {MAX_PDFIUM_FALLBACK_PAGES} page limit")
            pages: list[ParsedPage] = []
            total_text_bytes = 0
            measured_pages = interleaved_pages = 0
            for index, page in enumerate(reader.pages, start=1):
                runs: list[tuple[float, float]] = []
                text = page.extract_text(visitor_text=_text_run_collector(runs)) or ""
                interleaved = _interleaved_columns(runs, float(page.mediabox.width))
                if interleaved is not None:
                    measured_pages += 1
                    interleaved_pages += interleaved
                total_text_bytes += len(text.encode("utf-8"))
                if total_text_bytes > MAX_PDFIUM_FALLBACK_TEXT_BYTES:
                    raise ValueError(
                        f"PDF text exceeds the {MAX_PDFIUM_FALLBACK_TEXT_BYTES} byte limit"
                    )
                segments: list[_Segment] = [_Segment("lines", text)]
                segments.extend(_pdf_picture_segments(parts, page, index))
                pages.append(_page_from_segments(file, index, segments))
            return pages, (interleaved_pages / measured_pages if measured_pages else 0.0)
        except (_EncryptedPdfError, LimitReachedError):
            raise
        except Exception as primary_error:
            parts.discard_assets()
            try:
                return self._parse_pdf_with_pdfium(path, file), None
            except Exception as fallback_error:
                raise RuntimeError(
                    f"builtin_text failed to parse PDF {path}: "
                    f"{type(primary_error).__name__}; PDFium fallback: "
                    f"{type(fallback_error).__name__}"
                ) from fallback_error

    def _parse_pdf_with_pdfium(self, path: Path, file: InputFile) -> list[ParsedPage]:
        """Extract PDFium text in a resource-limited subprocess."""

        page_text = _run_guarded_pdfium_fallback(path)
        return [_page_from_text(file, index, text) for index, text in enumerate(page_text, start=1)]

    def _parse_docx(self, path: Path, file: InputFile, parts: _DocumentParts) -> list[ParsedPage]:
        """Read a Word document as one page: body, then headers and footers.

        Tables become table blocks, and charts and pictures drawn in a
        paragraph follow that paragraph's text.
        """

        with zipfile.ZipFile(path) as archive:
            member_names = _docx_text_member_names(archive)
            _validate_office_archive(path, archive, member_names)
            package = _OfficePackage(path, archive, parts, counted=member_names)
            segments: list[_Segment] = []
            for name in member_names:
                root = ElementTree.fromstring(_read_zip_member(path, archive, name))
                body = next((child for child in root if _local_name(child.tag) == "body"), root)
                context = _DocxContext(package, name, page_number=1)
                segments.extend(_docx_block_segments(body, context))
        return [_page_from_segments(file, 1, segments)]

    def _parse_html(self, path: Path, file: InputFile, parts: _DocumentParts) -> list[ParsedPage]:
        """Read an HTML page's visible text, with its tables as table blocks."""

        parser = _VisibleTextHtmlParser()
        parser.feed(_read_text_document(path, sniff_html_charset=True))
        parser.close()
        segments = parser.segments()
        parts.tables += sum(segment.kind == "table" for segment in segments)
        return [_page_from_segments(file, 1, segments)]

    def _parse_pptx(self, path: Path, file: InputFile, parts: _DocumentParts) -> list[ParsedPage]:
        """Read each slide in presentation order as one page.

        See ``_pptx_slide_segments`` for what a slide page holds and in what
        order, and ``SlideSections`` for the part of the deck it stands in.
        """

        pages: list[ParsedPage] = []
        with zipfile.ZipFile(path) as archive:
            slide_names, control_names = _pptx_slide_member_names(path, archive)
            _validate_office_archive(path, archive, [*control_names, *slide_names])
            package = _OfficePackage(path, archive, parts, counted=[*control_names, *slide_names])
            sections = SlideSections(_pptx_named_sections(path, archive, slide_names))
            for index, name in enumerate(slide_names, start=1):
                root = ElementTree.fromstring(_read_zip_member(path, archive, name))
                segments = _pptx_slide_segments(package, name, root, index)
                page = _page_from_segments(file, index, segments)
                page.sections = sections.above(name, *_divider(package, name, root, segments))
                pages.append(page)
        if not pages:
            raise ValueError(f"PPTX file contains no slides: {path}")
        return pages

    def _parse_xlsx(self, path: Path, file: InputFile, parts: _DocumentParts) -> list[ParsedPage]:
        """Read each worksheet as one page: its cells, then its charts.

        The cell text is exactly what ``_xlsx_sheet_text`` writes; charts and
        pictures the sheet's drawing holds follow it as blocks of their own.
        A sheet of records is also kept as a data table, and one too large to
        read row by row reads as its description instead of its cells (see
        ``kg_processor.application.data_tables``).
        """

        sheets: list[tuple[list[dict[int, str]], list[_Segment]]] = []
        grids: list[SheetGrid] = []
        with zipfile.ZipFile(path) as archive:
            sheet_names, shared_string_names, control_names = _xlsx_member_names(path, archive)
            styles = [_XLSX_STYLES] if _XLSX_STYLES in archive.namelist() else []
            readable = [*control_names, *shared_string_names, *styles, *sheet_names]
            _validate_office_archive(path, archive, readable)
            package = _OfficePackage(path, archive, parts, counted=readable)
            shared_strings = _xlsx_shared_strings(
                path,
                archive,
                shared_string_names[0] if shared_string_names else None,
            )
            titles = _xlsx_sheet_titles(path, archive, sheet_names)
            dates = _xlsx_dates(path, archive, bool(styles))
            for index, name in enumerate(sheet_names, start=1):
                rows = _xlsx_sheet_rows(
                    _read_zip_member(path, archive, name), shared_strings, dates
                )
                drawings = _xlsx_drawing_segments(package, name, index)
                sheets.append((rows, drawings))
                grids.append(SheetGrid(titles.get(name), index, _grid(rows)))
        if not sheets:
            raise ValueError(f"XLSX file contains no worksheets: {path}")
        read = read_data_tables(grids, path.name)
        parts.data_tables.extend(read.tables)
        pages: list[ParsedPage] = []
        for index, (rows, drawings) in enumerate(sheets, start=1):
            text = read.pages.get(index)
            if text is None:
                pages.append(
                    _page_from_segments(
                        file, index, [_Segment("lines", _rows_text(rows)), *drawings]
                    )
                )
            else:
                pages.append(_page_from_segments(file, index, [_Segment("lines", text)]))
        return pages

    def _parse_data_file(
        self, path: Path, file: InputFile, parts: _DocumentParts
    ) -> list[ParsedPage]:
        """Read a statistical, columnar, JSON-record or legacy spreadsheet file.

        Its tables are kept as data, and each page reads as its rows or, for a
        table too large to read row by row, its description (see
        ``kg_processor.adapters.ocr.data_files``).
        """

        read = read_data_file(path)
        parts.data_tables.extend(read.tables)
        return [
            _page_from_segments(file, index, [_Segment("lines", text)])
            for index, text in enumerate(read.pages, start=1)
        ]

    def _parse_delimited(
        self, path: Path, file: InputFile, parts: _DocumentParts
    ) -> list[ParsedPage]:
        """Read a CSV or TSV file as one page of tab-separated rows.

        A file of records is kept as a data table too, and one too large to
        read row by row reads as its description, as a worksheet does.
        """

        text = _read_text_document(path)
        rows = _delimited_rows(text, path.suffix.lower())
        read = read_data_tables([SheetGrid(path.stem, 1, rows)], path.name)
        parts.data_tables.extend(read.tables)
        page_text = read.pages.get(1)
        if page_text is None:
            page_text = "\n".join(
                "\t".join(cell.strip() for cell in row) for row in rows if any(row)
            )
        return [_page_from_segments(file, 1, [_Segment("lines", page_text)])]


def _text_run_collector(runs: list[tuple[float, float]]) -> Callable[..., None]:
    """Record where each non-blank text run starts, in content-stream order."""

    def visit(text: str, cm: list[float], tm: list[float], *_: object) -> None:
        if text.strip():
            runs.append(
                (
                    tm[4] * cm[0] + tm[5] * cm[2] + cm[4],
                    tm[4] * cm[1] + tm[5] * cm[3] + cm[5],
                )
            )

    return visit


def _interleaved_columns(runs: list[tuple[float, float]], width: float) -> bool | None:
    """Tell whether a page's text layer interleaves two columns line by line.

    A PDF may draw a two-column page row by row, so the text layer joins each
    left-column line to the right-column line beside it and no sentence
    survives extraction. In content-stream order such a page moves from the
    left half to the right half on the same baseline again and again, where a
    page drawn column by column crosses once. None when the page has too few
    lines to judge.
    """

    lines = {round(y) for _, y in runs}
    if width <= 0 or len(lines) < _MIN_COLUMN_LINES:
        return None
    middle = width / 2
    gutter = width * _COLUMN_GUTTER_FRACTION
    crossings = sum(
        1
        for (x1, y1), (x2, y2) in pairwise(runs)
        if abs(y1 - y2) <= _SAME_LINE_POINTS and x1 < middle - gutter and x2 >= middle
    )
    return crossings >= _MIN_INTERLEAVED_CROSSINGS and crossings >= _INTERLEAVED_LINE_SHARE * len(
        lines
    )


def _run_guarded_pdfium_fallback(path: Path) -> list[str]:
    """Run permissive PDFium parsing outside the worker's memory boundary."""

    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(
        target=_pdfium_fallback_worker,
        args=(str(path), child),
        daemon=True,
    )
    process.start()
    child.close()
    try:
        deadline = monotonic() + PDFIUM_FALLBACK_TIMEOUT_SECONDS
        unreadable_rss_samples = 0
        while not parent.poll(0.05):
            if not process.is_alive():
                break
            resident_bytes = _process_resident_memory_bytes(process.pid)
            if resident_bytes is None:
                unreadable_rss_samples += 1
                if unreadable_rss_samples >= MAX_PDF_RSS_SAMPLE_FAILURES:
                    process.terminate()
                    raise RuntimeError("Unable to enforce the PDFium fallback memory limit")
                continue
            unreadable_rss_samples = 0
            if resident_bytes > MAX_PDFIUM_FALLBACK_MEMORY_BYTES:
                process.terminate()
                raise MemoryError(
                    "PDFium fallback exceeded the "
                    f"{MAX_PDFIUM_FALLBACK_MEMORY_BYTES} byte memory limit"
                )
            if monotonic() >= deadline:
                process.terminate()
                raise TimeoutError(
                    f"PDFium fallback exceeded {PDFIUM_FALLBACK_TIMEOUT_SECONDS} seconds"
                )
        try:
            status, payload = parent.recv()
        except EOFError as exc:
            raise RuntimeError("PDFium fallback worker exited under its resource limit") from exc
    finally:
        parent.close()
        if process.is_alive():
            process.terminate()
        process.join(timeout=5)
    if status != "ok":
        raise RuntimeError(str(payload))
    if not isinstance(payload, list) or not all(isinstance(item, str) for item in payload):
        raise RuntimeError("PDFium fallback worker returned an invalid result")
    return payload


def _pdfium_fallback_worker(path: str, connection: Connection) -> None:
    """Extract bounded page text and return it through a one-way process pipe."""

    try:
        _apply_pdfium_resource_limits()
        document = pdfium.PdfDocument(path)
        try:
            if len(document) > MAX_PDFIUM_FALLBACK_PAGES:
                raise ValueError(
                    f"PDF contains {len(document)} pages, above the "
                    f"{MAX_PDFIUM_FALLBACK_PAGES} page fallback limit"
                )
            pages: list[str] = []
            total_bytes = 0
            for index in range(len(document)):
                page = document[index]
                text_page = page.get_textpage()
                try:
                    text = text_page.get_text_range()
                finally:
                    text_page.close()
                    page.close()
                total_bytes += len(text.encode("utf-8"))
                if total_bytes > MAX_PDFIUM_FALLBACK_TEXT_BYTES:
                    raise ValueError(
                        "PDFium fallback text exceeds the "
                        f"{MAX_PDFIUM_FALLBACK_TEXT_BYTES} byte limit"
                    )
                pages.append(text)
        finally:
            document.close()
        connection.send(("ok", pages))
    except BaseException as exc:  # child process must serialize all parser failures
        with suppress(BaseException):
            connection.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        connection.close()


def _apply_pdfium_resource_limits() -> None:
    """Cap address space and CPU before loading attacker-controlled PDF streams."""

    try:
        resource = importlib.import_module("resource")
    except ModuleNotFoundError as exc:
        raise RuntimeError("PDFium fallback requires OS resource-limit support") from exc
    # Darwin reserves a very large virtual address range before user code starts
    # and rejects practical RLIMIT_AS values. The parent process's resident-memory
    # watchdog remains authoritative on that platform.
    with suppress(OSError, ValueError):
        resource.setrlimit(
            resource.RLIMIT_AS,
            (MAX_PDFIUM_FALLBACK_MEMORY_BYTES, MAX_PDFIUM_FALLBACK_MEMORY_BYTES),
        )
    cpu_limit = max(PDFIUM_FALLBACK_TIMEOUT_SECONDS - 5, 1)
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))


def _process_resident_memory_bytes(process_id: int | None) -> int | None:
    """Read one child process's RSS without adding a runtime dependency."""

    if process_id is None:
        return None
    if sys.platform.startswith("linux"):
        try:
            status = Path(f"/proc/{process_id}/status").read_text(encoding="ascii")
        except OSError:
            return None
        match = re.search(r"^VmRSS:\s+(\d+)\s+kB$", status, re.MULTILINE)
        return int(match.group(1)) * 1024 if match else None
    if sys.platform == "darwin":
        try:
            result = subprocess.run(
                ["/bin/ps", "-o", "rss=", "-p", str(process_id)],
                check=False,
                capture_output=True,
                text=True,
                timeout=1,
            )
            return int(result.stdout.strip()) * 1024 if result.returncode == 0 else None
        except (OSError, subprocess.SubprocessError, ValueError):
            return None
    return None


def _page_from_text(file: InputFile, page_number: int, text: str) -> ParsedPage:
    """Convert plain text into one page with offset-bearing layout blocks.

    The normalized page text and every block are built from the same rendered
    lines, ensuring evidence offsets point into the exact text later chunked by
    the pipeline.
    """

    return _page_from_segments(file, page_number, [_Segment("lines", text)])


@dataclass
class _Segment:
    """One piece of a page before it is written: text lines or a structure.

    ``lines`` is running text, one block per non-blank line; ``table``,
    ``chart`` and ``notes`` are blocks set off by a blank line; ``figure``
    is a picture, written as "Figure: <alt text>" only when it has alt text.
    """

    kind: str
    text: str = ""
    table: TableData | None = None
    chart: ChartData | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    # Where a chart draws its plot in its frame, when its layout says.
    plot: PlotArea | None = None
    # The colour a chart draws each series in, and whether as a line.
    colours: list[tuple[tuple[str, ...], bool]] = field(default_factory=list)


# Segments that sit on the page as blocks of their own, set off by blank lines.
_STRUCTURED_SEGMENTS = frozenset({"table", "chart", "notes"})
_FIGURE_PREFIX = "Figure: "
_NOTES_HEADING = "Speaker notes:"


def _page_from_segments(file: InputFile, page_number: int, segments: list[_Segment]) -> ParsedPage:
    """Write a page's segments in order, each block over its exact span.

    Every block's ``start_offset``/``end_offset`` is where the page builder
    wrote its text, so ``page.markdown[start:end] == block.text`` always.
    """

    builder = PageBuilder(file.id, page_number)
    previous_structured = False
    for segment in segments:
        structured = segment.kind in _STRUCTURED_SEGMENTS
        separator = BLOCK_BREAK if structured or previous_structured else LINE_BREAK
        if segment.kind == "lines":
            written = _write_lines(builder, segment.text, separator)
        elif segment.kind == "figure":
            written = _write_figure(builder, segment, separator)
        else:
            block = _structured_block(segment)
            written = block is not None and (
                builder.add(block[0], block[1], block[2], separator=separator) is not None
            )
        if written:
            previous_structured = structured
    return builder.page()


def _write_lines(builder: PageBuilder, text: str, separator: str) -> bool:
    """Write running text one classified block per non-blank line."""

    written = False
    for raw_line in text.lstrip("\ufeff").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        kind, rendered, metadata = _classify_text_line(line)
        builder.add(kind, rendered, metadata, separator=LINE_BREAK if written else separator)
        written = True
    return written


def _write_figure(builder: PageBuilder, segment: _Segment, separator: str) -> bool:
    """Write "Figure: <alt text>", or mark where a picture without alt text sits."""

    alt = " ".join(segment.text.split())
    if not alt:
        builder.mark("figure", segment.metadata)
        return False
    builder.add("figure", alt, segment.metadata, separator=separator, prefix=_FIGURE_PREFIX)
    return True


def _structured_block(segment: _Segment) -> tuple[str, str, dict[str, Any]] | None:
    """The kind, rendered text and metadata of a table, chart or notes segment."""

    if segment.kind == "table" and segment.table is not None:
        table = segment.table
        return "table", render_table(table), {"table": table.model_dump(mode="json")}
    if segment.kind == "chart" and segment.chart is not None:
        chart = segment.chart
        return "chart", render_chart(chart), {"chart": chart.model_dump(mode="json")}
    if segment.kind == "notes":
        return "notes", segment.text, dict(segment.metadata)
    return None


def _classify_text_line(line: str) -> tuple[str, str, dict[str, object]]:
    """Classify one normalized line as heading, table row, list, or paragraph.

    Lightweight structural metadata gives smoke and text-native inputs useful
    layout semantics without pretending to perform visual OCR.
    """

    heading = re.fullmatch(r"(#{1,6})\s+(.+)", line)
    if heading:
        level = len(heading.group(1))
        return "heading", line, {"level": level}
    if "\t" in line:
        cells = [re.sub(r"\s+", " ", value).strip() for value in line.split("\t")]
        rendered = " | ".join(cells)
        return "table_row", rendered, {"cells": cells}
    if re.match(r"^(?:[-*+] |\d+[.)] )", line):
        return "list_item", line, {}
    return "paragraph", re.sub(r"\s+", " ", line), {}


# Pictures are reported as assets that name this parser, so ``read_picture``
# can refuse an asset another parser produced.
_ASSET_PARSER = "builtin_text"
# Reading every picture in a package to hash it decompresses this much at most;
# pictures past it are listed without a hash or pixel size.
MAX_OFFICE_MEDIA_TOTAL_BYTES = 1024 * 1024 * 1024
_RELATIONSHIP_TYPE_SUFFIXES = {
    "chart": "/chart",
    "image": "/image",
    "notes": "/notesSlide",
    "layout": "/slideLayout",
    "master": "/slideMaster",
    "drawing": "/drawing",
    "diagram_data": "/diagramData",
}


class _OfficeBudgetError(ValueError):
    """The aggregate XML limit was reached: the document fails, not one part."""


class _DocumentParts:
    """What one parse found besides text: assets, and counts of structures.

    The counts land in the provider metadata, so a run report can say how
    many charts a corpus held and how many of them could not be read.
    """

    def __init__(self, file: InputFile) -> None:
        """Start an empty record for ``file``."""

        self.file = file
        self.assets: list[ParsedAsset] = []
        self.data_tables: list[DataTable] = []
        self.charts = 0
        self.charts_unreadable = 0
        self.charts_empty = 0
        self.tables = 0
        self.notes_pages = 0
        self.images_unreadable = 0
        self.parts_unreadable = 0

    def add_asset(self, page_number: int, metadata: dict[str, Any]) -> ParsedAsset:
        """Record one picture on ``page_number`` and return its asset."""

        asset = ParsedAsset(
            id=stable_id(
                "asset",
                self.file.id,
                page_number,
                len(self.assets),
                str(metadata.get("member", "")),
            ),
            kind="image",
            page_number=page_number,
            metadata={"parser": _ASSET_PARSER, **metadata},
        )
        self.assets.append(asset)
        return asset

    def name_picture(self, asset_id: str, name: str) -> None:
        """Note what a picture that heads a table's column or row is called there."""

        for asset in self.assets:
            if asset.id == asset_id:
                asset.metadata["heading"] = name

    def mark_legend(self, asset_id: str) -> None:
        """Note that a picture may be the legend of a chart that colours its points."""

        for asset in self.assets:
            if asset.id == asset_id:
                asset.metadata["chart_legend"] = True

    def discard_assets(self) -> None:
        """Forget assets from a parse that is being redone another way."""

        self.assets.clear()
        self.images_unreadable = 0

    def counts(self) -> dict[str, int]:
        """The non-zero counts, for the provider metadata."""

        counts = {
            "charts": self.charts,
            "charts_unreadable": self.charts_unreadable,
            "charts_empty": self.charts_empty,
            "tables": self.tables,
            "notes_pages": self.notes_pages,
            "images": len(self.assets),
            "images_unreadable": self.images_unreadable,
            "parts_unreadable": self.parts_unreadable,
        }
        return {key: value for key, value in counts.items() if value}


# A chart's data, where it is plotted, and each series' colour.
_ReadChart = tuple[ChartData, PlotArea | None, list[tuple[tuple[str, ...], bool]]]


class _OfficePackage:
    """Bounded access to the parts of one open Office package.

    Every XML part read through it counts toward ``MAX_OFFICE_TOTAL_BYTES``
    together with the parts the caller already validated, and every part
    keeps the per-entry limit, so following relationships to charts, notes
    and layouts cannot read past the limits the parser always applied.
    Picture bytes have a budget of their own (``MAX_OFFICE_MEDIA_TOTAL_BYTES``).
    """

    def __init__(
        self,
        path: Path,
        archive: zipfile.ZipFile,
        parts: _DocumentParts,
        *,
        counted: list[str],
    ) -> None:
        """Wrap ``archive``; ``counted`` names parts already in the total."""

        self.path = path
        self.archive = archive
        self.parts = parts
        self.names = set(archive.namelist())
        self._counted: set[str] = set()
        self._total = 0
        for name in counted:
            self._count(name)
        self._relationships: dict[str, dict[str, tuple[str, str]]] = {}
        self._roots: dict[str, Element | None] = {}
        self._media: dict[str, Any] = {}
        self._media_total = 0
        self._content_types: dict[str, str] | None = None

    def xml(self, name: str) -> Element | None:
        """Parse an auxiliary part once; None if missing or unreadable.

        A chart, notes page or layout that cannot be read costs that part,
        not the document. The aggregate limit still fails the document.
        """

        if name in self._roots:
            return self._roots[name]
        root: Element | None = None
        if name in self.names:
            try:
                self._count(name)
                root = ElementTree.fromstring(_read_zip_member(self.path, self.archive, name))
            except _OfficeBudgetError:
                raise
            except Exception:  # noqa: BLE001 - one unreadable part must not fail the document
                self.parts.parts_unreadable += 1
                root = None
        self._roots[name] = root
        return root

    def read_xml_bytes(self, name: str) -> bytes:
        """Read an auxiliary XML part's bytes under the same limits as ``xml``."""

        self._count(name)
        return _read_zip_member(self.path, self.archive, name)

    def relationships(self, source: str) -> dict[str, tuple[str, str]]:
        """A part's relationships by id, empty when it has none or they are unreadable."""

        if source not in self._relationships:
            rels = _relationships_member(source)
            found: dict[str, tuple[str, str]] = {}
            if rels in self.names:
                try:
                    self._count(rels)
                    found = _office_relationships(self.path, self.archive, source, rels)
                except _OfficeBudgetError:
                    raise
                except Exception:  # noqa: BLE001 - unreadable links lose only what they link
                    self.parts.parts_unreadable += 1
            self._relationships[source] = found
        return self._relationships[source]

    def target(self, source: str, relationship_id: str | None, kind: str) -> str | None:
        """The part ``relationship_id`` of ``source`` names, if it is of ``kind``."""

        if not relationship_id:
            return None
        found = self.relationships(source).get(relationship_id)
        if found is None or found[0] not in self.names:
            return None
        member, relationship_type = found
        return member if relationship_type.endswith(_RELATIONSHIP_TYPE_SUFFIXES[kind]) else None

    def first_target(self, source: str, kind: str) -> str | None:
        """The first part of ``kind`` that ``source`` links to."""

        suffix = _RELATIONSHIP_TYPE_SUFFIXES[kind]
        return next(
            (
                member
                for member, relationship_type in self.relationships(source).values()
                if relationship_type.endswith(suffix) and member in self.names
            ),
            None,
        )

    def layout_kind(self, slide: str) -> tuple[str, str]:
        """The name and type of a slide's layout, empty where it states none."""

        member = self.first_target(slide, "layout")
        root = self.xml(member) if member is not None else None
        body = _child_by_local_name(root, "cSld")
        if root is None or body is None:
            return "", ""
        return _attribute_by_local_name(body, "name") or "", root.get("type") or ""

    def chart(self, member: str | None) -> _ReadChart | None:
        """Read one chart part, where and in what colours it plots, and count it."""

        if member is None:
            self.parts.charts_unreadable += 1
            return None
        try:
            payload = self.read_xml_bytes(member)
            chart = read_chart(payload)
            plot = read_plot_area(payload)
            colours = read_series_colours(payload)
        except _OfficeBudgetError:
            raise
        except EmptyChartError:
            # An empty chart is read correctly; it just plots nothing.
            self.parts.charts_empty += 1
            return None
        except Exception:  # noqa: BLE001 - an unreadable chart must not fail the document
            self.parts.charts_unreadable += 1
            return None
        self.parts.charts += 1
        return chart, plot, colours

    def picture(
        self,
        page_number: int,
        member: str | None,
        *,
        alt_text: str,
        extra: dict[str, Any],
    ) -> _Segment | None:
        """Record a picture part as an asset; its figure segment, or None.

        The picture is read once per package to hash it and read its pixel
        size from its header. One past the entry limit or the media budget is
        listed with its size alone.
        """

        if member is None:
            return None
        metadata: dict[str, Any] = {
            "member": member,
            "content_type": self._content_type(member),
            **self._media_facts(member),
            "alt_text": alt_text or None,
            **extra,
        }
        asset = self.parts.add_asset(page_number, metadata)
        return _Segment("figure", alt_text, metadata={"asset_id": asset.id})

    def _media_facts(self, member: str) -> dict[str, Any]:
        if member in self._media:
            return dict(self._media[member])
        info = self.archive.getinfo(member)
        facts: dict[str, Any] = {
            "sha256": None,
            "size_bytes": info.file_size,
            "width_px": None,
            "height_px": None,
        }
        if (
            info.file_size <= MAX_OFFICE_ENTRY_BYTES
            and self._media_total + info.file_size <= MAX_OFFICE_MEDIA_TOTAL_BYTES
        ):
            self._media_total += info.file_size
            try:
                found = image_facts(_read_zip_member(self.path, self.archive, member))
            except ValueError:
                self.parts.images_unreadable += 1
            else:
                facts.update(
                    sha256=found.sha256,
                    size_bytes=found.size_bytes,
                    width_px=found.width_px,
                    height_px=found.height_px,
                )
        else:
            self.parts.images_unreadable += 1
        self._media[member] = facts
        return dict(facts)

    def _content_type(self, member: str) -> str | None:
        if self._content_types is None:
            self._content_types = {}
            root = self.xml("[Content_Types].xml")
            for node in root if root is not None else []:
                content_type = (node.get("ContentType") or "").strip().lower()
                if not content_type:
                    continue
                if _local_name(node.tag) == "Default" and node.get("Extension"):
                    self._content_types[str(node.get("Extension")).lower()] = content_type
                elif _local_name(node.tag) == "Override" and node.get("PartName"):
                    self._content_types[str(node.get("PartName"))] = content_type
        found = content_type_for_member(member, self._content_types)
        return found.lower() if found else None

    def _count(self, name: str) -> None:
        if name in self._counted or name not in self.names:
            return
        info = self.archive.getinfo(name)
        _validate_zip_member_size(self.path, info)
        self._counted.add(name)
        self._total += info.file_size
        if self._total > MAX_OFFICE_TOTAL_BYTES:
            raise _OfficeBudgetError(
                f"Office file {self.path} contains {self._total} bytes of readable XML, "
                f"above the {MAX_OFFICE_TOTAL_BYTES} byte aggregate limit"
            )


def _relationships_member(source: str) -> str:
    """The relationships part of ``source``: ``dir/_rels/name.rels``."""

    parent = PurePosixPath(source).parent
    rels = PurePosixPath("_rels") / f"{PurePosixPath(source).name}.rels"
    return str(parent / rels) if str(parent) not in {"", "."} else str(rels)


def read_image_bytes(path: Path, asset: ParsedAsset) -> bytes:
    """Return the bytes of a picture ``builtin_text`` reported for ``path``.

    An Office picture is its package part, read under the same per-entry
    limit as every part the parser reads. A PDF picture is decoded from the
    page that draws it and returned as JPEG or PNG, as its ``content_type``
    says. Raises ``ValueError`` when the asset does not locate a picture in
    the file.
    """

    member = asset.metadata.get("member")
    if not isinstance(member, str) or not member:
        raise ValueError(f"asset {asset.id} names no picture")
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _read_pdf_image(path, asset)
    if suffix == LEGACY_PRESENTATION_SUFFIX:
        path = converted_pptx(path)
    elif suffix not in {".docx", ".xlsx", *PRESENTATION_SUFFIXES}:
        raise ValueError(f"builtin_text reports no pictures in {suffix} files")
    with zipfile.ZipFile(path) as archive:
        if member not in set(archive.namelist()):
            raise ValueError(f"Office file {path} has no part {member}")
        return _read_zip_member(path, archive, member)


def _read_pdf_image(path: Path, asset: ParsedAsset) -> bytes:
    page_number = asset.metadata.get("pdf_page_number")
    names = asset.metadata.get("pdf_xobject_path")
    if (
        not isinstance(page_number, int)
        or not isinstance(names, list)
        or not names
        or not all(isinstance(name, str) for name in names)
    ):
        raise ValueError(f"asset {asset.id} does not locate a PDF image")
    if path.stat().st_size > MAX_PDF_SOURCE_BYTES:
        raise ValueError(f"PDF exceeds the {MAX_PDF_SOURCE_BYTES} byte source limit")
    reader = PdfReader(str(path))
    if reader.is_encrypted and not reader.decrypt(""):
        raise ValueError("password-protected PDFs are not supported by builtin_text OCR")
    if not 1 <= page_number <= len(reader.pages):
        raise ValueError(f"PDF has no page {page_number}")
    payload, _content_type = pdf_image_bytes(reader.pages[page_number - 1], tuple(names))
    return payload


def _pdf_picture_segments(parts: _DocumentParts, page: Any, page_number: int) -> list[_Segment]:
    """Image assets for the pictures one PDF page holds, found without decoding.

    A page whose resources cannot be walked loses its pictures, not its text.
    """

    segments: list[_Segment] = []
    try:
        found = list(pdf_page_images(page))
    except Exception:  # noqa: BLE001 - broken resources cost the pictures only
        parts.images_unreadable += 1
        return segments
    for image in found:
        asset = parts.add_asset(
            page_number,
            {
                "member": f"page:{page_number}/xobject:{'/'.join(image.path)}",
                "pdf_page_number": page_number,
                "pdf_xobject_path": list(image.path),
                "content_type": image.content_type,
                "sha256": image.sha256,
                "size_bytes": image.size_bytes,
                "width_px": image.width_px,
                "height_px": image.height_px,
                "alt_text": None,
            },
        )
        segments.append(_Segment("figure", "", metadata={"asset_id": asset.id}))
    return segments


# --- DrawingML shapes (slides, and the drawings of sheets and documents) ---

# Placeholder types that are the slide's title.
_TITLE_PLACEHOLDERS = frozenset({"title", "ctrTitle"})
# Notes-page placeholders that show the slide or page furniture, not notes.
_NOTES_SKIPPED_PLACEHOLDERS = frozenset({"sldImg", "sldNum", "hdr", "ftr", "dt"})
# A master names its placeholders by kind only; these kinds inherit from the
# master's placeholder of the kind on the right.
_MASTER_PLACEHOLDER_KINDS = {
    "ctrTitle": "title",
    "subTitle": "body",
    "obj": "body",
}
# Shapes whose tops lie within this many EMU (0.15 inch) of each other are
# read as one row, left to right: text boxes laid out side by side rarely
# share an exact top, and a strict top-then-left sort would read the one a
# hair higher first even when it stands to the right.
_SAME_ROW_EMU = 137_160
# How much of a label laid over a table must stand within one cell to be its text.
_MIN_LABEL_IN_CELL = 2 / 3
_BAR_ARROWS = {"homePlate", "chevron", "rightArrow", "leftRightArrow", "notchedRightArrow"}
_FILLS = {"solidFill", "gradFill", "blipFill", "pattFill", "grpFill"}
# Two edges bound one row; two labelled columns make a header band.
_MIN_EDGES = 2
# A slide with more shapes than this is read without looking for which stands
# on which, a comparison of every pair.
_MAX_STACKED_ITEMS = 2_000
# A label set over a chart is at most this long, and a number in one stands on
# its own ("62%") rather than in a name ("V2x").
_MAX_CHART_LABEL_CHARACTERS = 40
_NUMBER_RE = re.compile(r"(?<![\w.,])\d")
# The shapes a legend shows a line by; bars have a square.
_LINE_MARKS = frozenset({"ellipse", "line", "straightConnector1"})
# Marks a slide sets beside a value to say it rose or fell significantly.
_CHANGE_MARKS = frozenset("▲▼△▽↑↓")
# A mark laid on a chart's bar: the letters of the groups the bar differs from
# significantly ("BC"), in one case, or arrows and asterisks. A word ("Total")
# mixes cases and is a label, not a mark.
_POINT_MARK_RE = re.compile(r"[A-Z]{1,6}|[a-z]{1,6}|[▲▼△▽↑↓*†‡]{1,3}")
# A full turn in DrawingML's 60,000ths of a degree.
_FULL_TURN = 21_600_000
# SmartArt data-model points that hold the diagram's own text.
_SMARTART_TEXT_POINTS = frozenset({"", "node", "asst"})


@dataclass(frozen=True)
class _Transform:
    """Maps a group's child coordinates to slide coordinates (EMU).

    ``x' = scale_x * x + offset_x``; a group scales its children from its
    child extent (``a:chExt``) to its own extent (``a:ext``).
    """

    scale_x: float = 1.0
    scale_y: float = 1.0
    offset_x: float = 0.0
    offset_y: float = 0.0

    def point(self, x: float, y: float) -> tuple[float, float]:
        """A child point in slide coordinates."""

        return self.scale_x * x + self.offset_x, self.scale_y * y + self.offset_y

    def size(self, cx: float, cy: float) -> tuple[float, float]:
        """A child extent in slide coordinates."""

        return self.scale_x * cx, self.scale_y * cy

    def group(self, xfrm: Element | None) -> _Transform:
        """The transform for the children of a group with this ``a:xfrm``."""

        if xfrm is None:
            return self
        off = _xy(_child_by_local_name(xfrm, "off"), "x", "y")
        ext = _xy(_child_by_local_name(xfrm, "ext"), "cx", "cy")
        child_off = _xy(_child_by_local_name(xfrm, "chOff"), "x", "y")
        child_ext = _xy(_child_by_local_name(xfrm, "chExt"), "cx", "cy")
        if off is None:
            return self
        ext = ext or (1.0, 1.0)
        child_off = child_off or (0.0, 0.0)
        child_ext = child_ext or ext
        scale_x = ext[0] / child_ext[0] if child_ext[0] else 1.0
        scale_y = ext[1] / child_ext[1] if child_ext[1] else 1.0
        local = _Transform(
            scale_x, scale_y, off[0] - scale_x * child_off[0], off[1] - scale_y * child_off[1]
        )
        return _Transform(
            self.scale_x * local.scale_x,
            self.scale_y * local.scale_y,
            self.scale_x * local.offset_x + self.offset_x,
            self.scale_y * local.offset_y + self.offset_y,
        )


@dataclass
class _Item:
    """One shape (or group) on a slide, where it sits, and what it says."""

    top: float | None
    left: float | None
    segments: list[_Segment]
    # A shape's box (left, top, right, bottom); a table's column and row
    # edges. Both in slide EMU, so what stands on a shape is read with it and
    # a label set over a table finds its cell.
    box: tuple[float, float, float, float] | None = None
    edges: tuple[list[float], list[float]] | None = None
    # An arrow shape's direction, and a group's own items: either may stand
    # in a table's cell.
    arrow: str = ""
    # Whether the shape is drawn - filled, or outlined without text - rather
    # than words alone: on a calendar it is then a mark or a bar.
    drawn: bool = False
    geometry: str = ""
    # What a shape without words is filled or outlined with, such as the
    # squares of a legend.
    colours: tuple[str, ...] = ()
    parts: list[_Item] = field(default_factory=list)


@dataclass
class _SlideContext:
    """What reading one slide's shapes needs: its package, part and page."""

    package: _OfficePackage
    member: str
    page_number: int
    placeholders: dict[tuple[str, str], tuple[float, float]]
    title: list[str] = field(default_factory=list)
    heading_pictures: int = 0


def _pptx_slide_segments(
    package: _OfficePackage, member: str, root: Element, page_number: int
) -> list[_Segment]:
    """A slide's content in reading order, then its speaker notes.

    The title placeholder comes first as a level-one heading, so chunks of
    the slide carry it as their section; a slide hidden from the show says so.
    The remaining shapes follow top to bottom, then left to right
    (``_reading_order``); a group is read as one unit at its own position, its
    shapes in the same order inside it.
    """

    context = _SlideContext(package, member, page_number, _layout_placeholders(package, member))
    tree = next((node for node in root.iter() if _local_name(node.tag) == "spTree"), None)
    items = _shape_items(tree, _Transform(), context, depth=0) if tree is not None else []
    named = _name_charts(items)
    segments: list[_Segment] = []
    title = " ".join(line for line in context.title if line)
    if title:
        segments.append(_Segment("lines", f"# {title}"))
    if root.get("show") in {"0", "false"}:
        # Often a draft or a backup the slides shown have replaced.
        segments.append(_Segment("lines", "(Hidden slide: in the file but not shown.)"))
    for item in _reading_order(items):
        segments.extend(segment for segment in item.segments if id(segment) not in named)
    for segment in segments:
        if segment.kind == "table" and segment.table is not None:
            _tidy_slide_table(segment.table)
    notes = _pptx_notes(package, member)
    if notes:
        package.parts.notes_pages += 1
        segments.append(_Segment("notes", "\n".join([_NOTES_HEADING, *notes])))
    return segments


def _name_charts(items: list[_Item]) -> set[int]:
    """Name what the slide's charts leave unnamed from the labels around them.

    Returns the ids of the segments that are now a chart's categories, which
    are not read a second time as text.
    """

    shapes = _single_shapes(items)
    charts = [
        (segment, shape.box)
        for shape in shapes
        if shape.box is not None and (segment := _plot_segment(shape)) is not None
    ]
    if not charts:
        return set()
    segments: dict[int, _Segment] = {}
    labels: list[Label] = []
    swatches: list[Swatch] = []
    for shape in shapes:
        if shape.box is None:
            continue
        if len(shape.segments) == 1 and shape.segments[0].kind == "lines":
            label = Label(shape.box, " ".join(shape.segments[0].text.split()))
            segments[id(label)] = shape.segments[0]
            labels.append(label)
        elif not shape.segments and shape.colours:
            swatches.append(Swatch(shape.box, shape.colours, line=shape.geometry in _LINE_MARKS))
    named: set[int] = set()
    for segment, box in charts:
        if segment.chart is not None:
            chart = PlacedChart(segment.chart, box, segment.plot, segment.colours)
            others = [other for held, other in charts if held is not segment]
            taken = name_chart(chart, labels, swatches, others)
            named.update(id(segments[id(label)]) for label in taken)
    return named


def _divider(
    package: _OfficePackage, member: str, root: Element, segments: list[_Segment]
) -> tuple[int, str]:
    """A slide's rank as a divider and its title; rank 0 is a slide with content."""

    if any(_local_name(node.tag) == "graphicFrame" for node in root.iter()):
        return 0, ""
    lines = [
        line.strip()
        for segment in segments
        if segment.kind == "lines"
        for line in segment.text.split("\n")
        if line.strip()
    ]
    name, kind = package.layout_kind(member)
    rank = divider_rank(name, kind, " ".join(lines))
    return (rank, lines[0].removeprefix("# ")) if rank else (0, "")


def _reading_order(items: list[_Item]) -> list[_Item]:
    """Positioned items top to bottom, a row left to right; then the rest.

    What stands on another shape - a panel, a chart, a picture - is read with
    it, so the labels of one of several panels side by side stay together
    rather than being read straight across them. Items whose tops lie within
    ``_SAME_ROW_EMU`` of the first item of a row are that row. A shape with no
    position of its own or from its layout is read after every positioned one,
    in document order, since nothing says where it stands.
    """

    above = _standing_on(items)
    held = {id(item) for group in above.values() for item in group}
    return [
        read
        for item in _in_rows([item for item in items if id(item) not in held])
        for read in (item, *_flattened(item, above))
    ]


def _flattened(item: _Item, above: dict[int, list[_Item]]) -> Iterator[_Item]:
    """What stands on an item, and on that in turn, in reading order."""

    children = above.get(id(item), [])
    if any(segment.kind == "chart" for segment in item.segments):
        children = _numbers_with_labels(children)
    for child in _in_rows(children):
        yield child
        yield from _flattened(child, above)


def _standing_on(items: list[_Item]) -> dict[int, list[_Item]]:
    """The items on each item: those whose centre the smallest larger box holds."""

    boxed = sorted(
        ((item, item.box) for item in items if item.box is not None),
        key=lambda entry: (entry[1][2] - entry[1][0]) * (entry[1][3] - entry[1][1]),
    )
    above: dict[int, list[_Item]] = {}
    if len(boxed) > _MAX_STACKED_ITEMS:
        return above
    for at, (item, (left, top, right, bottom)) in enumerate(boxed):
        x, y = (left + right) / 2, (top + bottom) / 2
        area = (right - left) * (bottom - top)
        for holder, box in boxed[at + 1 :]:
            larger = (box[2] - box[0]) * (box[3] - box[1]) > area
            if larger and box[0] <= x <= box[2] and box[1] <= y <= box[3]:
                above.setdefault(id(holder), []).append(item)
                break
    return above


def _numbers_with_labels(items: list[_Item]) -> list[_Item]:
    """A chart's labels, each with the number set right above or below it.

    A number written beside a chart, such as another group's share, stands over
    or under the label it is of. Read in rows it would follow whatever label
    happens to be level with it.
    """

    labels = [item for item in items if _chart_label(item)]
    kept = list(items)
    for number in [item for item in labels if _NUMBER_RE.search(item.segments[0].text)]:
        near = [
            (gap, at)
            for at, label in enumerate(labels)
            if not _NUMBER_RE.search(label.segments[0].text)
            and (gap := _stacked_gap(number, label)) is not None
        ]
        if not near:
            continue
        label = labels[min(near)[1]]
        first, second = sorted((number, label), key=lambda item: item.top or 0.0)
        text = f"{first.segments[0].text} {second.segments[0].text}"
        label.segments = [_Segment("lines", text)]
        kept = [item for item in kept if item is not number]
    return kept


def _chart_label(item: _Item) -> bool:
    return (
        item.box is not None
        and len(item.segments) == 1
        and item.segments[0].kind == "lines"
        and "\n" not in item.segments[0].text
        and len(item.segments[0].text) <= _MAX_CHART_LABEL_CHARACTERS
    )


def _stacked_gap(one: _Item, other: _Item) -> float | None:
    """How far apart two boxes are when one stands right above the other, else None."""

    if one.box is None or other.box is None:
        return None
    left, top, right, bottom = one.box
    shared = min(right, other.box[2]) - max(left, other.box[0])
    if shared * 2 < min(right - left, other.box[2] - other.box[0]):
        return None
    gap = max(top, other.box[1]) - min(bottom, other.box[3])
    return gap if gap <= max(bottom - top, other.box[3] - other.box[1]) else None


def _in_rows(items: list[_Item]) -> list[_Item]:
    positioned = sorted(
        (item for item in items if item.top is not None),
        key=lambda item: (item.top or 0.0, item.left or 0.0),
    )
    ordered: list[_Item] = []
    row: list[_Item] = []
    for item in positioned:
        if row and (item.top or 0.0) - (row[0].top or 0.0) > _SAME_ROW_EMU:
            ordered.extend(sorted(row, key=lambda entry: entry.left or 0.0))
            row = []
        row.append(item)
    ordered.extend(sorted(row, key=lambda entry: entry.left or 0.0))
    ordered.extend(item for item in items if item.top is None)
    return ordered


def _shape_items(
    container: Element, transform: _Transform, context: _SlideContext, *, depth: int
) -> list[_Item]:
    """The items of a shape tree or group, with positions in slide EMU."""

    _validate_office_xml_depth(depth)
    items: list[_Item] = []
    for node in container:
        name = _local_name(node.tag)
        if name == "AlternateContent":
            items.extend(_alternate_content_items(node, transform, context, depth=depth + 1))
            continue
        item: _Item | None = None
        if name == "sp":
            item = _text_shape_item(node, transform, context)
        elif name == "pic":
            item = _picture_item(node, transform, context)
        elif name == "graphicFrame":
            item = _graphic_frame_item(node, transform, context, depth=depth + 1)
        elif name == "grpSp":
            properties = _child_by_local_name(node, "grpSpPr")
            xfrm = _child_by_local_name(properties, "xfrm") if properties is not None else None
            children = _shape_items(node, transform.group(xfrm), context, depth=depth + 1)
            segments = [segment for child in _reading_order(children) for segment in child.segments]
            top, left = _position(node, transform, context)
            item = _Item(top, left, segments, parts=children) if segments else None
        if item is not None:
            item.box = _box(node, transform, item.top, item.left)
            if item.segments or item.box is not None:
                items.append(item)
            if item.edges is not None:
                items.extend(_cell_items(*item.edges))
    items, held = _labels_onto_charts(items, context)
    return _labels_into_tables(items, context, held)


def _cell_items(columns: list[float], rows: list[float]) -> list[_Item]:
    """A table's cells as places to stand on: a slide is often laid out by one."""

    return [
        _Item(top, left, [], box=(left, top, right, bottom))
        for top, bottom in pairwise(rows)
        for left, right in pairwise(columns)
    ]


def _labels_onto_charts(items: list[_Item], context: _SlideContext) -> tuple[list[_Item], set[int]]:
    """What a slide sets above and on a chart, read as part of the chart.

    A slide often names a chart's one series with a logo or a short label set
    above it, leaving the series Office's placeholder ("Series 1"), and marks
    its bars with significance letters in text boxes laid over them. Read in
    reading order, the name comes apart from the chart and the letters from
    the bars they qualify; laid over a table, both would be read into its
    cells. A label just above the chart's plot names a series that has no
    name of its own, and a mark laid over the plot is written beside the value
    of the category whose band it stands in. Returns the items still to read
    and the ids of every item a chart took, which are not a table's; a picture
    that names a series stays to be read.
    """

    charts = [item for item in items if item.box is not None and _plot_segment(item) is not None]
    held: set[int] = set()
    for chart in charts:
        # A label standing on another chart is that chart's, however near.
        others = {
            id(item)
            for item in items
            if any(_stands_on(item, other) for other in charts if other is not chart)
        }
        skipped = held | others
        _name_series(chart, items, skipped, context)
        held.update(skipped - others)
        _mark_points(chart, items, held)
        _mark_legends(chart, items, context)
    taken = {id(item) for item in items if id(item) in held and not _pictures_only(item)}
    return [item for item in items if id(item) not in taken], held


def _plot_segment(item: _Item) -> _Segment | None:
    """The chart an item draws, when it is a chart and nothing else."""

    if len(item.segments) == 1 and item.segments[0].kind == "chart":
        return item.segments[0]
    return None


def _pictures_only(item: _Item) -> bool:
    return bool(item.segments) and all(segment.kind == "figure" for segment in item.segments)


def _stands_on(item: _Item, holder: _Item) -> bool:
    """Whether an item's centre lies on another, smaller item's box."""

    if item is holder or item.box is None or holder.box is None:
        return False
    left, top, right, bottom = item.box
    x, y = (left + right) / 2, (top + bottom) / 2
    box = holder.box
    larger = (box[2] - box[0]) * (box[3] - box[1]) > (right - left) * (bottom - top)
    return larger and box[0] <= x <= box[2] and box[1] <= y <= box[3]


def _name_series(
    chart: _Item, items: list[_Item], skipped: set[int], context: _SlideContext
) -> None:
    """Name a chart's one unnamed series from the labels set just above its plot.

    A label heads the chart when its centre lies over the chart's width, no
    higher above the chart than the label is tall and no lower than the top
    of the plot, and it states no number (a value label stands on a bar).
    Labels in ``skipped`` (taken by a chart, or standing on another) never do.
    Several such labels, such as a logo and a letter, read left to right; a
    picture among them is named as it is when it heads a table's column.
    """

    segment = _plot_segment(chart)
    data = segment.chart if segment is not None else None
    if segment is None or data is None or chart.box is None or len(data.series) != 1:
        return
    if not is_placeholder_series_name(data.series[0].name):
        return
    left, top, right, bottom = chart.box
    plot_top = top + (bottom - top) * segment.plot.top if segment.plot is not None else top
    heads: list[_Item] = []
    for item in items:
        if item is chart or item.box is None or id(item) in skipped or not _is_label(item):
            continue
        item_left, item_top, item_right, item_bottom = item.box
        x, y = (item_left + item_right) / 2, (item_top + item_bottom) / 2
        text = "" if _pictures_only(item) else item.segments[0].text
        if (
            left <= x <= right
            and top - (item_bottom - item_top) <= y <= plot_top
            and item_right - item_left <= right - left
            and not _NUMBER_RE.search(text)
        ):
            heads.append(item)
    names: list[str] = []
    for item in sorted(heads, key=lambda entry: entry.left or 0.0):
        if not _pictures_only(item):
            names.append(item.segments[0].text)
            continue
        for picture in item.segments:
            context.heading_pictures += 1
            name = f"picture {context.heading_pictures}"
            context.package.parts.name_picture(picture.metadata["asset_id"], name)
            names.append(f"({name})")
    if names:
        data.series[0].name = " ".join(names)
        skipped.update(id(item) for item in heads)


def _mark_points(chart: _Item, items: list[_Item], held: set[int]) -> None:
    """Write the marks laid over a chart of bars beside the values they stand by.

    A mark is an arrow shape or a short run of letters, arrows or asterisks
    (``_POINT_MARK_RE``). It belongs to the category whose band across the
    plot holds its centre; this needs the plot's place in the frame, which
    only a chart with a manual layout states, and one series.
    """

    segment = _plot_segment(chart)
    data = segment.chart if segment is not None else None
    plot = segment.plot if segment is not None else None
    if data is None or plot is None or chart.box is None or len(data.series) != 1:
        return
    series = data.series[0]
    count = len(series.values) or len(data.categories)
    left, top, right, bottom = chart.box
    if right <= left or bottom <= top:
        return
    marks = [""] * count
    for item in items:
        if item is chart or item.box is None or id(item) in held:
            continue
        mark = item.arrow or (
            item.segments[0].text.strip()
            if len(item.segments) == 1 and item.segments[0].kind == "lines"
            else ""
        )
        if not mark or not _POINT_MARK_RE.fullmatch(mark):
            continue
        item_left, item_top, item_right, item_bottom = item.box
        x = ((item_left + item_right) / 2 - left) / (right - left)
        y = ((item_top + item_bottom) / 2 - top) / (bottom - top)
        if not plot.top <= y <= plot.top + plot.height:
            continue
        at = plot.category_at(x, y, count) if plot.left <= x <= plot.left + plot.width else None
        if at is None:
            continue
        marks[at] = f"{marks[at]} {mark}".strip()
        held.add(id(item))
    if any(marks):
        series.point_marks = marks


def _mark_legends(chart: _Item, items: list[_Item], context: _SlideContext) -> None:
    """Mark the pictures on or beside a chart that colours its points by group.

    Such a chart often keeps its legend as a small picture of coloured squares
    and names, too small to be read as a figure of its own; without it the
    points' colours name nothing.
    """

    segment = _plot_segment(chart)
    data = segment.chart if segment is not None else None
    if data is None or chart.box is None:
        return
    if not any(series.point_colours and not series.point_groups for series in data.series):
        return
    left, top, right, bottom = chart.box
    for item in items:
        if item.box is None or not _pictures_only(item):
            continue
        item_left, item_top, item_right, item_bottom = item.box
        if item_left < right and left < item_right and item_top < bottom and top < item_bottom:
            for picture in item.segments:
                context.package.parts.mark_legend(picture.metadata["asset_id"])


def _labels_into_tables(items: list[_Item], context: _SlideContext, held: set[int]) -> list[_Item]:
    """What is laid over a table's cells, read as part of those cells.

    A slide often labels a table's columns or rows with text boxes or pictures
    (flags, logos) placed on top of empty header cells rather than typed into
    them, and marks a change with an arrow beside the value. Read in reading
    order these come after the table, which then has columns named by nothing
    and values without their direction. One line of text that stands on an empty
    cell, alone or grouped with an icon, is that cell's text instead; a callout
    laid across several cells stays text. A picture that heads a column or row
    is named in its cell, and an arrow on or beside a value stands in the cell
    it is on. What a chart took (``held``) is the chart's, even where the
    chart itself is laid over a table.
    """

    tables = [item for item in items if item.edges is not None and item.segments]
    if not tables:
        return items
    free = [item for item in items if id(item) not in held]
    dates = [_calendar_dates(table, free) for table in tables]
    for table in tables:
        _header_band(table, free)
    kept: list[_Item] = []
    for item in items:
        if id(item) in held:
            kept.append(item)
            continue
        pictures = [segment for segment in item.segments if segment.kind == "figure"]
        words = [segment for segment in item.segments if segment.kind != "figure"]
        label = words[0].text if len(words) == 1 and words[0].kind == "lines" else "\n"
        box = item.box
        if box and "\n" not in label and any(_fill_cell(table, box, label) for table in tables):
            item.segments, item.parts = pictures, []
        if item.segments or item.arrow or not words:
            kept.append(item)
    # After the labels: a flag beside a country's name leaves the name its cell.
    for item in kept:
        if id(item) in held:
            continue
        for part in (item, *item.parts):
            _mark_cell(tables, part, context)
    for table, lines in zip(tables, dates, strict=True):
        if lines:
            text = "\n".join([CALENDAR_HEADING, *(f"- {line}" for line in lines)])
            table.segments.append(_Segment("lines", text))
    return kept


def _calendar_dates(table: _Item, items: list[_Item]) -> list[str]:
    """When what is drawn over a table of months, quarters or years happens."""

    columns, rows = table.edges or ([], [])
    data = table.segments[0].table
    if data is None:
        return []
    shapes = [
        CalendarShape(
            item.box,
            "\n".join(segment.text for segment in item.segments if segment.kind == "lines"),
            item.drawn,
            any(segment.kind == "figure" for segment in item.segments),
            arrow=item.geometry in _BAR_ARROWS,
            callout="callout" in item.geometry.lower(),
        )
        for item in _single_shapes(items)
        if item.box is not None and item.edges is None
    ]
    return calendar_lines(columns, rows, data.rows, shapes)


def _single_shapes(items: list[_Item]) -> list[_Item]:
    """The shapes of a slide, a group's own in its place."""

    return [
        shape for item in items for shape in (_single_shapes(item.parts) if item.parts else [item])
    ]


def _header_band(table: _Item, items: list[_Item]) -> None:
    """Give a table a header row for the column labels set just above it.

    A slide often names a table's columns with flags, logos or short words in a
    band above the table rather than in a header row of its own. Two or more
    such labels, each over a column of its own and nearer the table than its
    first row is tall, head those columns: the table gets an empty first row
    reaching up to them, which they then stand in like any label on a cell.
    """

    columns, rows = table.edges or ([], [])
    data = table.segments[0].table
    if data is None or len(rows) < _MIN_EDGES or not data.rows:
        return
    top, reach = rows[0], rows[1] - rows[0]
    labels = [
        item.box
        for item in items
        if item.box is not None
        and item.edges is None
        and _is_label(item)
        and top - reach <= item.box[3] <= top
    ]
    held = {_holding(columns, left, right) for left, _, right, _ in labels} - {None}
    if len(held) < _MIN_EDGES:
        return
    # A first row of values is not a header, whatever the table's style says.
    values = any(_NUMBER_RE.search(cell) for cell in data.rows[0][1:])
    data.header_rows = 1 + (0 if values else data.header_rows)
    data.rows.insert(0, [""] * data.width)
    rows.insert(0, min(box[1] for box in labels))


def _is_label(item: _Item) -> bool:
    """Whether a shape is a picture or one line of words: what may name a column."""

    segments = item.segments
    if segments and all(segment.kind == "figure" for segment in segments):
        return True
    return len(segments) == 1 and segments[0].kind == "lines" and "\n" not in segments[0].text


def _mark_cell(tables: list[_Item], item: _Item, context: _SlideContext) -> None:
    """Write an arrow, or the names of pictures that are a heading, into their cell.

    A group of pictures in one cell, such as two flags over a column that
    totals both countries, heads it together: every picture is named there,
    joined by "+", rather than the first standing for the whole group. A
    group spread over several cells leaves each of its pictures to be read
    on its own.
    """

    pictures = [segment for segment in item.segments if segment.kind == "figure"]
    picture = bool(pictures) and len(pictures) == len(item.segments)
    if item.box is None or not (item.arrow or picture):
        return
    left, top, right, bottom = item.box
    for table in tables:
        columns, rows = table.edges or ([], [])
        data = table.segments[0].table
        if len(pictures) > 1:
            column, row = _holding(columns, left, right), _holding(rows, top, bottom)
        else:
            column, row = _between(columns, (left + right) / 2), _between(rows, (top + bottom) / 2)
        if data is None or column is None or row is None or row >= len(data.rows):
            continue
        cells = data.rows[row]
        if column >= len(cells):
            continue
        if item.arrow:
            # A change is marked on its value or in a narrow column beside it,
            # and is the value's: in a column of its own it reads as the next one's.
            at = column if cells[column].strip() or not column else column - 1
            if row and _NUMBER_RE.search(cells[at]):
                cells[at] = f"{cells[at]} {item.arrow}".strip()
            return
        heads = (row == 0 and any(_cell(data, at, column) for at in range(1, len(data.rows)))) or (
            column == 0 and any(cell.strip() for cell in cells[1:])
        )
        if heads and not cells[column].strip():
            names = []
            for segment in pictures:
                context.heading_pictures += 1
                names.append(f"picture {context.heading_pictures}")
                context.package.parts.name_picture(segment.metadata["asset_id"], names[-1])
            cells[column] = " + ".join(f"({name})" for name in names)
            return


def _tidy_slide_table(data: TableData) -> None:
    """Put a change typed beside its value into the value's cell; drop empty columns.

    Slides space a table's values with narrow empty columns and often type a
    significance arrow into the one beside a value. Left there, the arrow
    reads as the next column's, and the empty columns read as columns of
    their own between the headings and the values.
    """

    for cells in data.rows[data.header_rows :]:
        for column in range(1, len(cells)):
            mark = cells[column].strip()
            if mark and all(character in _CHANGE_MARKS for character in mark.replace(" ", "")):
                value = cells[column - 1].strip()
                if _NUMBER_RE.search(value):
                    cells[column - 1], cells[column] = f"{value} {mark}", ""
    width = data.width
    kept = [
        column
        for column in range(width)
        if any(column < len(cells) and cells[column].strip() for cells in data.rows)
    ]
    if kept and len(kept) < width:
        data.rows = [
            [cells[column] if column < len(cells) else "" for column in kept] for cells in data.rows
        ]


def _cell(data: TableData, row: int, column: int) -> str:
    cells = data.rows[row]
    return cells[column].strip() if column < len(cells) else ""


def _between(edges: list[float], at: float) -> int | None:
    """Which of consecutive edges a position lies between."""

    return next(
        (index for index, (low, high) in enumerate(pairwise(edges)) if low <= at <= high), None
    )


def _fill_cell(table: _Item, box: tuple[float, float, float, float], text: str) -> bool:
    """Write ``text`` into the empty cell of ``table`` that ``box`` stands on."""

    columns, rows = table.edges or ([], [])
    left, top, right, bottom = box
    column, row = _holding(columns, left, right), _holding(rows, top, bottom)
    data = table.segments[0].table
    if column is None or row is None or data is None or row >= len(data.rows):
        return False
    cells = data.rows[row]
    if column >= len(cells) or cells[column].strip():
        return False
    cells[column] = text
    return True


def _holding(edges: list[float], low: float, high: float) -> int | None:
    """Which of consecutive edges hold most of a span: a label may overhang its cell."""

    return next(
        (
            index
            for index, (start, end) in enumerate(pairwise(edges))
            if min(high, end) - max(low, start) >= (high - low) * _MIN_LABEL_IN_CELL
        ),
        None,
    )


def _alternate_content_items(
    node: Element, transform: _Transform, context: _SlideContext, *, depth: int
) -> list[_Item]:
    """Read the first choice of an ``mc:AlternateContent``, else its fallback.

    The choice holds the shape as newer Office writes it (a chart type, an
    equation); when it yields nothing this parser can read, the fallback
    (usually a picture of the same thing) is read instead.
    """

    for branch in (
        *_children_by_local_name(node, "Choice"),
        *_children_by_local_name(node, "Fallback"),
    ):
        items = _shape_items(branch, transform, context, depth=depth)
        if items:
            return items
    return []


def _text_shape_item(node: Element, transform: _Transform, context: _SlideContext) -> _Item | None:
    body = _child_by_local_name(node, "txBody")
    lines = _drawing_text_lines(body) if body is not None else []
    placeholder = _placeholder(node)
    if (
        lines
        and placeholder is not None
        and placeholder[0] in _TITLE_PLACEHOLDERS
        and not context.title
    ):
        context.title = lines
        return None
    top, left = _position(node, transform, context)
    # A shape without text may still be the panel that others stand on, or an
    # arrow that marks a value in a table.
    segments = [_Segment("lines", "\n".join(lines))] if lines else []
    return _Item(
        top,
        left,
        segments,
        arrow="" if lines else _arrow(node),
        drawn=_is_drawn(node, lines),
        geometry=_geometry(node),
        colours=() if lines else shape_colours(_child_by_local_name(node, "spPr")),
    )


def _is_drawn(node: Element, lines: list[str]) -> bool:
    """Whether a shape shows more than its words: a fill, or an outline without words."""

    properties = _child_by_local_name(node, "spPr")
    style = _child_by_local_name(node, "style")

    def shown(holder: Element | None, fills: set[str], reference: str) -> bool:
        kinds = {_local_name(child.tag) for child in holder} if holder is not None else set()
        if kinds & (fills | {"noFill"}):
            return not kinds & {"noFill"}
        themed = _child_by_local_name(style, reference) if style is not None else None
        return themed is not None and _int_attribute(themed, "idx", 0) > 0

    line = _child_by_local_name(properties, "ln") if properties is not None else None
    outlined = shown(line, _FILLS, "lnRef")
    arrow = _geometry(node) in _BAR_ARROWS
    if shown(properties, _FILLS, "fillRef"):
        # Words on the slide's own white without an outline only cover what is behind them.
        return outlined or arrow or not lines or not _is_white(properties)
    return outlined and (arrow or not lines)


def _is_white(properties: Element | None) -> bool:
    fill = _child_by_local_name(properties, "solidFill") if properties is not None else None
    colour = next(iter(fill), None) if fill is not None else None
    value = (colour.get("val") or "").lower() if colour is not None else ""
    # A grey this pale is a highlight behind words, not a colour of its own.
    return value in {"bg1", "lt1"} or re.fullmatch(r"(?:[ef][0-9a-f]){3}", value) is not None


def _geometry(node: Element) -> str:
    """The name of a shape's preset outline, such as "rect" or "homePlate"."""

    properties = _child_by_local_name(node, "spPr")
    geometry = _child_by_local_name(properties, "prstGeom") if properties is not None else None
    return (geometry.get("prst") or "") if geometry is not None else ""


def _arrow(node: Element) -> str:
    """The direction an up or down arrow shape points, as a character."""

    shape = _geometry(node)
    if shape not in {"upArrow", "downArrow"}:
        return ""
    xfrm = _shape_xfrm(node)
    turned = _int_attribute(xfrm, "rot", 0) % _FULL_TURN if xfrm is not None else 0
    flipped = xfrm is not None and _truthy(xfrm.get("flipV"))
    if turned not in {0, _FULL_TURN // 2}:
        return ""
    turns = (shape == "downArrow") + (turned != 0) + flipped
    return "▼" if turns % 2 else "▲"


def _picture_item(node: Element, transform: _Transform, context: _SlideContext) -> _Item | None:
    segment = _drawing_picture(
        context.package, context.member, context.page_number, node, transform
    )
    if segment is None:
        return None
    top, left = _position(node, transform, context)
    return _Item(top, left, [segment])


def _graphic_frame_item(
    node: Element, transform: _Transform, context: _SlideContext, *, depth: int
) -> _Item | None:
    """A table, chart, SmartArt diagram or embedded object's preview picture."""

    data = next((child for child in node.iter() if _local_name(child.tag) == "graphicData"), None)
    if data is None:
        return None
    segments = _graphic_data_segments(
        context.package, context.member, context.page_number, data, transform, depth=depth
    )
    top, left = _position(node, transform, context)
    table = next((child for child in data if _local_name(child.tag) == "tbl"), None)
    edges = _table_edges(table, transform, top, left) if table is not None else None
    return _Item(top, left, segments, edges=edges)


def _box(
    node: Element, transform: _Transform, top: float | None, left: float | None
) -> tuple[float, float, float, float] | None:
    """A shape's box in slide EMU, when it has its own position and extent."""

    xfrm = _shape_xfrm(node)
    extent = _xy(_child_by_local_name(xfrm, "ext"), "cx", "cy") if xfrm is not None else None
    if extent is None or top is None or left is None:
        return None
    width, height = transform.size(*extent)
    return left, top, left + width, top + height


def _table_edges(
    table: Element, transform: _Transform, top: float | None, left: float | None
) -> tuple[list[float], list[float]] | None:
    """A table's column and row edges in slide EMU, from its grid and row heights."""

    if top is None or left is None:
        return None
    grid = _child_by_local_name(table, "tblGrid")
    widths = (
        [_int_attribute(column, "w", 0) for column in _children_by_local_name(grid, "gridCol")]
        if grid is not None
        else []
    )
    heights = [_int_attribute(row, "h", 0) for row in _children_by_local_name(table, "tr")]
    if not widths or not heights:
        return None
    columns, rows = [left], [top]
    for width in widths:
        columns.append(columns[-1] + transform.scale_x * width)
    for height in heights:
        rows.append(rows[-1] + transform.scale_y * height)
    return columns, rows


def _graphic_data_segments(
    package: _OfficePackage,
    member: str,
    page_number: int,
    data: Element,
    transform: _Transform,
    *,
    depth: int,
) -> list[_Segment]:
    """The segments one ``a:graphicData`` holds, whatever document it is in."""

    _validate_office_xml_depth(depth)
    uri = (data.get("uri") or "").rstrip("/")
    for child in data:
        name = _local_name(child.tag)
        if name == "tbl":
            table = _drawing_table(child)
            if table is None:
                return []
            package.parts.tables += 1
            return [_Segment("table", table=table)]
        if name == "chart" and uri.endswith("/chart"):
            relationship_id = _office_document_relationship_id(child)
            read = package.chart(package.target(member, relationship_id, "chart"))
            if read is None:
                return []
            chart, plot, colours = read
            return [_Segment("chart", chart=chart, plot=plot, colours=colours)]
        if name == "relIds" and uri.endswith("/diagram"):
            lines = _smartart_lines(package, member, child)
            return [_Segment("lines", "\n".join(lines))] if lines else []
    # An embedded object (OLE) shows a picture of itself; that picture is
    # what the slide displays.
    segments: list[_Segment] = []
    for picture in _descendants(data, "pic", depth=depth + 1):
        segment = _drawing_picture(package, member, page_number, picture, transform)
        if segment is not None:
            segments.append(segment)
    return segments


def _drawing_picture(
    package: _OfficePackage,
    member: str,
    page_number: int,
    node: Element,
    transform: _Transform,
) -> _Segment | None:
    """A ``p:pic``/``xdr:pic``/``pic:pic`` as an asset and its figure segment."""

    blip = next((child for child in node.iter() if _local_name(child.tag) == "blip"), None)
    if blip is None:
        return None
    target = package.target(member, _picture_relationship(blip), "image")
    if target is None:
        return None
    properties = next((child for child in node.iter() if _local_name(child.tag) == "cNvPr"), None)
    extra: dict[str, Any] = {}
    xfrm = _shape_xfrm(node)
    extent = _xy(_child_by_local_name(xfrm, "ext"), "cx", "cy") if xfrm is not None else None
    if extent is not None:
        width, height = transform.size(*extent)
        extra["extent_emu"] = {"cx": round(width), "cy": round(height)}
    return package.picture(page_number, target, alt_text=_alt_text(properties), extra=extra)


def _picture_relationship(blip: Element) -> str | None:
    """Which part holds a picture: its image, or its SVG when it has no other.

    Office names an SVG in an extension of the blip, beside a PNG of the same
    drawing for readers that cannot draw it; some files hold the SVG alone.
    """

    drawings = (child for child in blip.iter() if _local_name(child.tag) == "svgBlip")
    parts = (_attribute_by_local_name(part, "embed") for part in (blip, *drawings))
    return next((part for part in parts if part), None)


def _alt_text(properties: Element | None) -> str:
    """A picture's alt text: its description, else its title."""

    if properties is None:
        return ""
    return " ".join((properties.get("descr") or properties.get("title") or "").split())


def _drawing_table(table: Element) -> TableData | None:
    """A DrawingML ``a:tbl`` with merged cells repeated across their span.

    ``header_rows`` is 1 when the table's ``firstRow`` flag marks its first
    row as a header; without the flag nothing says which rows label columns,
    so none are counted rather than guessing.
    """

    properties = _child_by_local_name(table, "tblPr")
    header_rows = 1 if properties is not None and _truthy(properties.get("firstRow")) else 0
    rows: list[list[GridCell]] = []
    for row in _children_by_local_name(table, "tr"):
        cells: list[GridCell] = []
        for cell in _children_by_local_name(row, "tc"):
            body = _child_by_local_name(cell, "txBody")
            cells.append(
                GridCell(
                    text="\n".join(_drawing_text_lines(body)) if body is not None else "",
                    column_span=_int_attribute(cell, "gridSpan"),
                    row_span=_int_attribute(cell, "rowSpan"),
                    continues_left=_truthy(cell.get("hMerge")),
                    continues_up=_truthy(cell.get("vMerge")),
                )
            )
        rows.append(cells)
    return table_from_rows(build_rows(rows), header_rows=header_rows)


def _drawing_text_lines(body: Element) -> list[str]:
    """A text body's paragraphs, one line each, line breaks kept.

    Runs within a paragraph join without separators, as they display; a
    field (a slide number, a date) reads as its cached text.
    """

    lines: list[str] = []
    for paragraph in body.iter():
        if _local_name(paragraph.tag) != "p":
            continue
        text = _drawing_paragraph_text(paragraph, depth=0)
        lines.extend(line.strip() for line in text.split("\n") if line.strip())
    return lines


def _drawing_paragraph_text(node: Element, *, depth: int) -> str:
    _validate_office_xml_depth(depth)
    parts: list[str] = []
    for child in node:
        name = _local_name(child.tag)
        if name in {"r", "fld"}:
            text = "".join(item.text or "" for item in child if _local_name(item.tag) == "t")
            _append_run(parts, child, text)
        elif name == "br":
            parts.append("\n")
        elif name == "AlternateContent":
            # An equation's choice is OMML; its fallback is ordinary runs.
            branches = [
                *_children_by_local_name(child, "Fallback"),
                *_children_by_local_name(child, "Choice"),
            ]
            for branch in branches:
                text = _drawing_paragraph_text(branch, depth=depth + 1)
                if text.strip():
                    parts.append(text)
                    break
    return "".join(parts)


def _append_run(parts: list[str], run: Element, text: str) -> None:
    """Add a run's text, with a raised number after a word or number set off by a caret.

    Joined as plain text, a count of 103 with footnote 1 reads 1031 and ten to
    the sixth reads 106: another number, which nothing on the page corrects.
    """

    properties = _child_by_local_name(run, "rPr")
    if properties is not None and text and parts:
        align = _child_by_local_name(properties, "vertAlign")
        raised = _int_attribute(properties, "baseline", 0) > 0 or (
            align is not None and any(value == "superscript" for value in align.attrib.values())
        )
        follows_text = parts[-1][-1:].isalnum() and not parts[-1].startswith("^")
        if raised and follows_text and _RAISED_NUMBER_RE.fullmatch(text):
            text = f"^{text}"
    if text:
        parts.append(text)


def _smartart_lines(package: _OfficePackage, member: str, relationship_ids: Element) -> list[str]:
    """The text of a SmartArt diagram's nodes, from its data part."""

    data_member = package.target(
        member, _attribute_by_local_name(relationship_ids, "dm"), "diagram_data"
    )
    root = package.xml(data_member) if data_member is not None else None
    if root is None:
        return []
    lines: list[str] = []
    for point in root.iter():
        if _local_name(point.tag) != "pt" or (point.get("type") or "") not in _SMARTART_TEXT_POINTS:
            continue
        body = _child_by_local_name(point, "t")
        if body is not None:
            lines.extend(_drawing_text_lines(body))
    return lines


def _pptx_notes(package: _OfficePackage, slide: str) -> list[str]:
    """A slide's speaker notes, one line per paragraph.

    The notes page also shows a picture of the slide, its number and page
    furniture; only its body text, and any text box added to it, is notes.
    """

    member = package.first_target(slide, "notes")
    root = package.xml(member) if member is not None else None
    if root is None:
        return []
    lines: list[str] = []
    for shape in root.iter():
        if _local_name(shape.tag) != "sp":
            continue
        placeholder = _placeholder(shape)
        if placeholder is not None and placeholder[0] in _NOTES_SKIPPED_PLACEHOLDERS:
            continue
        body = _child_by_local_name(shape, "txBody")
        if body is not None:
            lines.extend(_drawing_text_lines(body))
    return lines


def _position(
    node: Element, transform: _Transform, context: _SlideContext
) -> tuple[float | None, float | None]:
    """A shape's top and left in slide EMU, from it or its layout placeholder."""

    xfrm = _shape_xfrm(node)
    offset = _xy(_child_by_local_name(xfrm, "off"), "x", "y") if xfrm is not None else None
    if offset is not None:
        left, top = transform.point(*offset)
        return top, left
    placeholder = _placeholder(node)
    if placeholder is None:
        return None, None
    kind, index = placeholder
    inherited = (
        (context.placeholders.get(("idx", index)) if index else None)
        or context.placeholders.get(("type", kind))
        or context.placeholders.get(("master", _MASTER_PLACEHOLDER_KINDS.get(kind, kind)))
    )
    if inherited is None:
        return None, None
    left, top = inherited
    return top, left


def _layout_placeholders(
    package: _OfficePackage, slide: str
) -> dict[tuple[str, str], tuple[float, float]]:
    """Where the slide's layout and master put each placeholder.

    A placeholder on a slide usually has no position of its own and stands
    where its layout's placeholder of the same index (or kind) stands, or
    else where the master's placeholder of that kind does.
    """

    positions: dict[tuple[str, str], tuple[float, float]] = {}
    layout = package.first_target(slide, "layout")
    master = package.first_target(layout, "master") if layout is not None else None
    for member, keys in ((master, ("master",)), (layout, ("idx", "type"))):
        root = package.xml(member) if member is not None else None
        if root is None:
            continue
        for shape in root.iter():
            placeholder = _placeholder(shape)
            xfrm = _shape_xfrm(shape) if placeholder is not None else None
            offset = _xy(_child_by_local_name(xfrm, "off"), "x", "y") if xfrm is not None else None
            if placeholder is None or offset is None:
                continue
            kind, index = placeholder
            for key in keys:
                if key == "master":
                    positions.setdefault(
                        ("master", _MASTER_PLACEHOLDER_KINDS.get(kind, kind)), offset
                    )
                elif key == "idx" and index:
                    positions.setdefault(("idx", index), offset)
                elif key == "type":
                    positions.setdefault(("type", kind), offset)
    return positions


def _placeholder(node: Element) -> tuple[str, str] | None:
    """A shape's placeholder kind and index, if it is a placeholder.

    A placeholder that names no kind is a content placeholder ("obj").
    """

    properties = next((child for child in node if _local_name(child.tag).startswith("nv")), None)
    application = _child_by_local_name(properties, "nvPr") if properties is not None else None
    placeholder = _child_by_local_name(application, "ph") if application is not None else None
    if placeholder is None:
        return None
    return placeholder.get("type") or "obj", placeholder.get("idx") or ""


def _shape_xfrm(node: Element) -> Element | None:
    """The ``xfrm`` of a shape, picture, graphic frame or group."""

    for child in node:
        name = _local_name(child.tag)
        if name == "xfrm":
            return child
        if name in {"spPr", "grpSpPr"}:
            return _child_by_local_name(child, "xfrm")
    return None


def _xy(node: Element | None, x_name: str, y_name: str) -> tuple[float, float] | None:
    if node is None:
        return None
    try:
        x, y = float(node.get(x_name, "")), float(node.get(y_name, ""))
    except ValueError:
        return None
    return (x, y) if math.isfinite(x) and math.isfinite(y) else None


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "on"}


def _int_attribute(node: Element, local_name: str, default: int = 1) -> int:
    value = _attribute_by_local_name(node, local_name)
    try:
        return int(value) if value is not None else default
    except ValueError:
        return default


def _descendants(node: Element, local_name: str | frozenset[str], *, depth: int) -> list[Element]:
    """Descendants named ``local_name`` (or any of a set), one branch of each alternative.

    An ``mc:AlternateContent`` states one thing twice; its first branch that
    holds a match is read, so a picture is not counted once per branch.
    """

    _validate_office_xml_depth(depth)
    names = frozenset({local_name}) if isinstance(local_name, str) else local_name
    found: list[Element] = []
    for child in node:
        name = _local_name(child.tag)
        if name in names:
            found.append(child)
        elif name == "AlternateContent":
            for branch in child:
                matches = _descendants(branch, names, depth=depth + 1)
                if matches:
                    found.extend(matches)
                    break
        else:
            found.extend(_descendants(child, names, depth=depth + 1))
    return found


def _child_by_local_name(node: Element | None, local_name: str) -> Element | None:
    if node is None:
        return None
    return next((child for child in node if _local_name(child.tag) == local_name), None)


def _children_by_local_name(node: Element, local_name: str) -> list[Element]:
    return [child for child in node if _local_name(child.tag) == local_name]


# --- XLSX drawings ---


def _xlsx_drawing_segments(package: _OfficePackage, sheet: str, page_number: int) -> list[_Segment]:
    """The charts and pictures a worksheet's drawing holds, top to bottom.

    Anchors are ordered by the cell they start in (row, then column), the
    way a reader scanning the sheet meets them.
    """

    drawing = package.first_target(sheet, "drawing")
    root = package.xml(drawing) if drawing is not None else None
    if drawing is None or root is None:
        return []
    anchored: list[tuple[tuple[float, float], int, list[_Segment]]] = []
    for order, anchor in enumerate(root):
        if not _local_name(anchor.tag).endswith("Anchor"):
            continue
        segments = _xlsx_shape_segments(package, drawing, page_number, anchor, depth=1)
        if segments:
            anchored.append((_anchor_cell(anchor), order, segments))
    anchored.sort(key=lambda entry: (entry[0], entry[1]))
    return [segment for _cell, _order, segments in anchored for segment in segments]


def _xlsx_shape_segments(
    package: _OfficePackage, drawing: str, page_number: int, container: Element, *, depth: int
) -> list[_Segment]:
    """Charts and pictures among an anchor's shapes, through groups and alternatives."""

    _validate_office_xml_depth(depth)
    segments: list[_Segment] = []
    for node in container:
        name = _local_name(node.tag)
        if name == "graphicFrame":
            data = next(
                (child for child in node.iter() if _local_name(child.tag) == "graphicData"), None
            )
            if data is not None:
                segments.extend(
                    _graphic_data_segments(
                        package, drawing, page_number, data, _Transform(), depth=depth + 1
                    )
                )
        elif name == "pic":
            segment = _drawing_picture(package, drawing, page_number, node, _Transform())
            if segment is not None:
                segments.append(segment)
        elif name == "grpSp":
            segments.extend(
                _xlsx_shape_segments(package, drawing, page_number, node, depth=depth + 1)
            )
        elif name == "AlternateContent":
            for branch in node:
                found = _xlsx_shape_segments(package, drawing, page_number, branch, depth=depth + 1)
                if found:
                    segments.extend(found)
                    break
    return segments


def _anchor_cell(anchor: Element) -> tuple[float, float]:
    start = _child_by_local_name(anchor, "from")
    if start is not None:
        row = _child_by_local_name(start, "row")
        column = _child_by_local_name(start, "col")
        try:
            return float((row.text if row is not None else "") or 0), float(
                (column.text if column is not None else "") or 0
            )
        except ValueError:
            return 0.0, 0.0
    position = _xy(_child_by_local_name(anchor, "pos"), "y", "x")
    return position or (0.0, 0.0)


# --- DOCX ---


@dataclass
class _DocxContext:
    """The package and part a Word body is read from, for its relationships."""

    package: _OfficePackage
    member: str
    page_number: int


# Where a Word paragraph draws: DrawingML, or a legacy VML picture.
_DOCX_PICTURE_ELEMENTS = frozenset({"drawing", "imagedata"})
# Word's ``w:tblLook`` packs its flags into a hex ``w:val`` in older files;
# this bit is "first row is a header".
_TBL_LOOK_FIRST_ROW = 0x0020
_HEX_BASE = 16


def _docx_block_segments(
    container: Element, context: _DocxContext, depth: int = 0
) -> list[_Segment]:
    """A Word body's paragraphs, tables, charts and pictures, in order."""

    _validate_office_xml_depth(depth)
    segments: list[_Segment] = []
    for child in container:
        local_name = _local_name(child.tag)
        if local_name == "p":
            text = _docx_inline_text(child).strip()
            if text:
                heading_level = _docx_heading_level(child)
                segments.append(
                    _Segment("lines", f"{'#' * heading_level} {text}" if heading_level else text)
                )
            segments.extend(_docx_drawing_segments(child, context))
        elif local_name == "tbl":
            table = _docx_table(child)
            if table is not None:
                context.package.parts.tables += 1
                segments.append(_Segment("table", table=table))
        elif local_name in {"sdt", "sdtContent"}:
            segments.extend(_docx_block_segments(child, context, depth + 1))
    return segments


def _docx_drawing_segments(paragraph: Element, context: _DocxContext) -> list[_Segment]:
    """Charts and pictures drawn in one paragraph, in document order."""

    segments: list[_Segment] = []
    for node in _descendants(paragraph, _DOCX_PICTURE_ELEMENTS, depth=1):
        name = _local_name(node.tag)
        if name == "drawing":
            properties = next(
                (child for child in node.iter() if _local_name(child.tag) == "docPr"), None
            )
            extent = next(
                (child for child in node.iter() if _local_name(child.tag) == "extent"), None
            )
            data = next(
                (child for child in node.iter() if _local_name(child.tag) == "graphicData"), None
            )
            if data is None:
                continue
            uri = (data.get("uri") or "").rstrip("/")
            if uri.endswith("/chart"):
                segments.extend(
                    _graphic_data_segments(
                        context.package,
                        context.member,
                        context.page_number,
                        data,
                        _Transform(),
                        depth=1,
                    )
                )
                continue
            size = _xy(extent, "cx", "cy")
            for blip in (child for child in data.iter() if _local_name(child.tag) == "blip"):
                target = context.package.target(
                    context.member, _picture_relationship(blip), "image"
                )
                segment = context.package.picture(
                    context.page_number,
                    target,
                    alt_text=_alt_text(properties),
                    extra=(
                        {"extent_emu": {"cx": round(size[0]), "cy": round(size[1])}}
                        if size is not None
                        else {}
                    ),
                )
                if segment is not None:
                    segments.append(segment)
        elif name == "imagedata":
            # A legacy VML picture (``w:pict``).
            target = context.package.target(
                context.member, _office_document_relationship_id(node), "image"
            )
            segment = context.package.picture(
                context.page_number, target, alt_text=node.get("title") or "", extra={}
            )
            if segment is not None:
                segments.append(segment)
    return segments


def _docx_table(table: Element) -> TableData | None:
    """A Word table with merged cells repeated across their span.

    Rows marked to repeat as a header on every page (``w:tblHeader``) are
    header rows. Without them, the table style's "first row" flag
    (``w:tblLook``) says the first row is a header, as Word displays it.
    """

    rows: list[list[GridCell]] = []
    repeated_headers = 0
    counting_headers = True
    for row in _docx_flat_children(table, "tr"):
        properties = _child_by_local_name(row, "trPr")
        is_header = properties is not None and _docx_on(
            _child_by_local_name(properties, "tblHeader")
        )
        if counting_headers and is_header:
            repeated_headers += 1
        else:
            counting_headers = False
        cells: list[GridCell] = []
        for cell in _docx_flat_children(row, "tc"):
            cell_properties = _child_by_local_name(cell, "tcPr")
            span = _child_by_local_name(cell_properties, "gridSpan")
            merge = _child_by_local_name(cell_properties, "vMerge")
            horizontal = _child_by_local_name(cell_properties, "hMerge")
            cells.append(
                GridCell(
                    text=_docx_cell_text(cell),
                    column_span=_int_attribute(span, "val") if span is not None else 1,
                    continues_up=merge is not None
                    and (_attribute_by_local_name(merge, "val") or "continue") == "continue",
                    continues_left=horizontal is not None
                    and (_attribute_by_local_name(horizontal, "val") or "continue") == "continue",
                )
            )
        rows.append(cells)
    header_rows = repeated_headers or (1 if _docx_first_row_is_header(table) else 0)
    return table_from_rows(build_rows(rows), header_rows=header_rows)


def _docx_first_row_is_header(table: Element) -> bool:
    properties = _child_by_local_name(table, "tblPr")
    look = _child_by_local_name(properties, "tblLook")
    if look is None:
        return False
    first_row = _attribute_by_local_name(look, "firstRow")
    if first_row is not None:
        return _truthy(first_row)
    try:
        return bool(
            int(_attribute_by_local_name(look, "val") or "0", _HEX_BASE) & _TBL_LOOK_FIRST_ROW
        )
    except ValueError:
        return False


def _docx_on(node: Element | None) -> bool:
    """A Word on/off property: present without ``w:val``, or set to true."""

    if node is None:
        return False
    value = _attribute_by_local_name(node, "val")
    return value is None or _truthy(value)


def _docx_flat_children(node: Element, local_name: str, depth: int = 0) -> Iterator[Element]:
    """Children named ``local_name``, looking through content controls."""

    _validate_office_xml_depth(depth)
    for child in node:
        name = _local_name(child.tag)
        if name == local_name:
            yield child
        elif name in {"sdt", "sdtContent", "customXml"}:
            yield from _docx_flat_children(child, local_name, depth + 1)


def _select_pages(pages: list[ParsedPage], page_range: str | None) -> list[ParsedPage]:
    if page_range is None or not page_range.strip():
        return pages
    selected_numbers = _parse_builtin_page_range(page_range)
    selected = [page for page in pages if page.page_number in selected_numbers]
    if not selected:
        raise ValueError(f"builtin_text page_range '{page_range}' selected no pages")
    return selected


def _parse_builtin_page_range(page_range: str) -> set[int]:
    selected: set[int] = set()
    for start, end in parse_page_range(page_range, "builtin_text"):
        if start is None or end is None:
            # The parser refuses open ends for this provider; this keeps the
            # bounds typed as integers for the arithmetic below.
            raise ValueError(f"Invalid builtin_text page_range '{page_range}': open-ended range")
        if end - start >= MAX_PDFIUM_FALLBACK_PAGES:
            raise ValueError(f"Invalid builtin_text page_range '{page_range}': range is too large")
        selected.update(range(start, end + 1))
    return selected


def _docx_text_member_names(archive: zipfile.ZipFile) -> list[str]:
    """Return only DOCX XML parts read by the text extractor in stable order."""

    names = set(archive.namelist())
    if "word/document.xml" not in names:
        raise ValueError("DOCX file is missing word/document.xml")
    headers = sorted(name for name in names if re.fullmatch(r"word/header\d+\.xml", name))
    footers = sorted(name for name in names if re.fullmatch(r"word/footer\d+\.xml", name))
    return ["word/document.xml", *headers, *footers]


def _validate_office_archive(
    path: Path,
    archive: zipfile.ZipFile,
    member_names: list[str],
) -> None:
    """Bound every Office part that will actually be decompressed, including the total."""

    total_bytes = 0
    seen: set[str] = set()
    for name in member_names:
        if name in seen:
            continue
        seen.add(name)
        info = archive.getinfo(name)
        _validate_zip_member_size(path, info)
        total_bytes += info.file_size
    if total_bytes > MAX_OFFICE_TOTAL_BYTES:
        raise ValueError(
            f"Office file {path} contains {total_bytes} bytes of readable XML, "
            f"above the {MAX_OFFICE_TOTAL_BYTES} byte aggregate limit"
        )


def _docx_heading_level(paragraph: Element) -> int | None:
    properties = next(
        (child for child in paragraph if _local_name(child.tag) == "pPr"),
        None,
    )
    if properties is None:
        return None
    for node in properties:
        if _local_name(node.tag) != "pStyle":
            continue
        style = next(
            (str(value) for key, value in node.attrib.items() if _local_name(key) == "val"),
            "",
        )
        match = re.fullmatch(r"Heading\s*(\d+)", style, re.IGNORECASE)
        if match:
            return min(max(int(match.group(1)), 1), 6)
    return None


def _docx_cell_text(cell: Element) -> str:
    """Render cell paragraphs with boundaries instead of concatenating their runs."""

    paragraphs = _docx_cell_paragraphs(cell)
    return "\n".join(paragraph for paragraph in paragraphs if paragraph)


def _docx_cell_paragraphs(container: Element, depth: int = 0) -> list[str]:
    _validate_office_xml_depth(depth)
    paragraphs: list[str] = []
    for child in container:
        local_name = _local_name(child.tag)
        if local_name == "p":
            paragraphs.append(_docx_inline_text(child).strip())
        elif local_name in {"sdt", "sdtContent"}:
            paragraphs.extend(_docx_cell_paragraphs(child, depth + 1))
    return paragraphs


def _docx_inline_text(node: Element, depth: int = 0) -> str:
    """Render Word inline text while preserving tabs, breaks, and nested paragraphs."""

    _validate_office_xml_depth(depth)
    parts: list[str] = []
    for child in node:
        local_name = _local_name(child.tag)
        if local_name == "t":
            parts.append(child.text or "")
        elif local_name == "tab":
            parts.append("\t")
        elif local_name in {"br", "cr"}:
            parts.append("\n")
        elif local_name == "txbxContent":
            nested = _docx_inline_text(child, depth + 1).strip()
            if nested:
                parts.extend(("\n", nested, "\n"))
        elif local_name == "p":
            nested = _docx_inline_text(child, depth + 1).strip()
            if nested:
                if parts and not parts[-1].endswith((" ", "\t", "\n")):
                    parts.append("\n")
                parts.extend((nested, "\n"))
        else:
            _append_run(parts, child, _docx_inline_text(child, depth + 1))
    return "".join(parts)


def _read_zip_member(path: Path, archive: zipfile.ZipFile, name: str) -> bytes:
    info = archive.getinfo(name)
    _validate_zip_member_size(path, info)
    payload = bytearray()
    with archive.open(info) as member:
        while chunk := member.read(_OFFICE_READ_CHUNK_BYTES):
            payload.extend(chunk)
            if len(payload) > MAX_OFFICE_ENTRY_BYTES:
                raise ValueError(
                    f"Office file {path} contains entry {info.filename} whose actual "
                    f"output exceeds the {MAX_OFFICE_ENTRY_BYTES} byte limit"
                )
    if len(payload) != info.file_size:
        raise ValueError(
            f"Office file {path} entry {info.filename} produced {len(payload)} bytes, "
            f"but its archive metadata declares {info.file_size}"
        )
    return bytes(payload)


def _validate_zip_member_size(path: Path, info: zipfile.ZipInfo) -> None:
    if info.file_size > MAX_OFFICE_ENTRY_BYTES:
        raise ValueError(
            f"Office file {path} contains entry {info.filename} with "
            f"{info.file_size} bytes, above the {MAX_OFFICE_ENTRY_BYTES} byte limit"
        )


class _HtmlCharsetParser(HTMLParser):
    """Capture encoding declarations only from real meta tags."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.encoding: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Record direct and HTTP-equiv charset declarations from meta attributes."""

        if tag.casefold() != "meta" or self.encoding is not None:
            return
        attributes = {name.casefold(): value or "" for name, value in attrs}
        charset = attributes.get("charset", "").strip()
        if charset:
            self.encoding = charset
            return
        if attributes.get("http-equiv", "").casefold() != "content-type":
            return
        match = _CONTENT_CHARSET_RE.search(attributes.get("content", ""))
        if match is not None:
            self.encoding = match.group(1)


class _VisibleTextHtmlParser(HTMLParser):
    """Extract visible, structurally useful HTML text without a browser runtime.

    Script-like content is ignored while headings, lists and paragraph
    boundaries are represented in the same lightweight syntax used by the
    text page classifier. A table is read into a ``TableData`` by the shared
    ``HtmlTableCollector`` and becomes a table block of its own.
    """

    def __init__(self) -> None:
        """Initialize parser state for visible text, open tables, and ignored elements."""

        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._segments: list[_Segment] = []
        self._ignored_depth = 0
        self._table: HtmlTableCollector | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Track ignored regions and emit separators for structural start tags.

        Attributes are used only for table cell spans; visible text structure
        is otherwise sufficient for deterministic chunking and avoids
        interpreting scripts or style-dependent presentation.
        """

        normalized = tag.lower()
        if normalized in {"script", "style", "noscript"}:
            self._ignored_depth += 1
        elif self._ignored_depth:
            return
        elif self._table is not None:
            self._table.start(normalized, attrs)
        elif normalized == "table":
            self._flush_text()
            self._table = HtmlTableCollector("native")
        elif normalized in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self._parts.append("\n")
            self._parts.append(f"{'#' * int(normalized[1])} ")
        elif normalized == "li":
            self._parts.append("\n- ")
        elif normalized in {"br", "p", "div", "section", "article", "tr"}:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        """Close ignored regions and preserve boundaries between visible blocks.

        Balanced ignored-depth tracking prevents script or style text from
        leaking into the normalized document even when such tags are nested.
        """

        normalized = tag.lower()
        if normalized in {"script", "style", "noscript"}:
            if self._ignored_depth:
                self._ignored_depth -= 1
        elif self._ignored_depth:
            return
        elif self._table is not None:
            if self._table.end(normalized):
                self._finish_table()
        elif normalized in {
            "p",
            "div",
            "section",
            "article",
            "li",
            "tr",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
        }:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        """Capture text nodes that are not inside ignored tags."""

        if self._ignored_depth:
            return
        if self._table is not None:
            self._table.data(data)
        else:
            self._parts.append(data)

    def close(self) -> None:
        """Finish a table the document never closed."""

        super().close()
        if self._table is not None:
            self._finish_table()

    def segments(self) -> list[_Segment]:
        """The page's text and tables, in document order."""

        self._flush_text()
        return list(self._segments)

    def _finish_table(self) -> None:
        table = self._table.table() if self._table is not None else None
        self._table = None
        if table is not None:
            self._segments.append(_Segment("table", table=table))

    def _flush_text(self) -> None:
        """Turn the text seen since the last table into one lines segment.

        Layout whitespace collapses but paragraph-ish breaks stay, so
        chunking sees human-readable text rather than a browser DOM dump.
        """

        lines = []
        for line in "".join(self._parts).splitlines():
            normalized = re.sub(r"[ ]+", " ", line).strip()
            if normalized:
                lines.append(normalized)
        self._parts = []
        if lines:
            self._segments.append(_Segment("lines", "\n".join(lines)))


def _is_pptx_slide_xml(name: str) -> bool:
    return bool(re.fullmatch(r"ppt/slides/slide\d+\.xml", name))


def _slide_sort_key(name: str) -> int:
    match = re.search(r"slide(\d+)\.xml$", name)
    return int(match.group(1)) if match else 0


def _pptx_named_sections(
    path: Path, archive: zipfile.ZipFile, slide_names: list[str]
) -> dict[str, str]:
    """The section a deck's author put each slide in, by slide part."""

    presentation = "ppt/presentation.xml"
    relationships = "ppt/_rels/presentation.xml.rels"
    names = set(archive.namelist())
    if presentation not in names or relationships not in names:
        return {}
    targets = _office_relationships(path, archive, presentation, relationships)
    root = ElementTree.fromstring(_read_zip_member(path, archive, presentation))
    parts: dict[str, str] = {}
    sections: dict[str, str] = {}
    for node in root.iter():
        kind = _local_name(node.tag)
        if kind == "sldId" and (
            target := targets.get(_office_document_relationship_id(node) or "")
        ):
            parts[node.get("id") or ""] = target[0]
        elif kind == "section":
            for child in node.iter():
                if _local_name(child.tag) == "sldId":
                    sections[child.get("id") or ""] = node.get("name") or ""
    held = {parts[key]: name for key, name in sections.items() if key in parts}
    return {name: held[name] for name in slide_names if name in held}


def _pptx_slide_member_names(
    path: Path,
    archive: zipfile.ZipFile,
) -> tuple[list[str], list[str]]:
    """Resolve slide parts in presentation order, including nonstandard part names."""

    names = set(archive.namelist())
    presentation_name = "ppt/presentation.xml"
    relationships_name = "ppt/_rels/presentation.xml.rels"
    fallback = sorted(
        (name for name in names if _is_pptx_slide_xml(name)),
        key=_slide_sort_key,
    )
    if presentation_name not in names or relationships_name not in names:
        return fallback, []

    relationships = _office_relationships(
        path,
        archive,
        presentation_name,
        relationships_name,
    )
    root = ElementTree.fromstring(_read_zip_member(path, archive, presentation_name))
    ordered: list[str] = []
    for node in root.iter():
        if _local_name(node.tag) != "sldId":
            continue
        relationship_id = _office_document_relationship_id(node)
        target = relationships.get(relationship_id or "")
        if target and target[1].endswith("/slide") and target[0] in names:
            ordered.append(target[0])
    return list(dict.fromkeys(ordered)) or fallback, [presentation_name, relationships_name]


def _is_xlsx_sheet_xml(name: str) -> bool:
    return bool(re.fullmatch(r"xl/worksheets/sheet\d+\.xml", name))


def _xlsx_sheet_sort_key(name: str) -> int:
    match = re.search(r"sheet(\d+)\.xml$", name)
    return int(match.group(1)) if match else 0


def _xlsx_member_names(
    path: Path,
    archive: zipfile.ZipFile,
) -> tuple[list[str], list[str], list[str]]:
    """Resolve worksheet and shared-string parts through workbook relationships."""

    names = set(archive.namelist())
    workbook_name = "xl/workbook.xml"
    relationships_name = "xl/_rels/workbook.xml.rels"
    fallback_sheets = sorted(
        (name for name in names if _is_xlsx_sheet_xml(name)),
        key=_xlsx_sheet_sort_key,
    )
    fallback_shared = ["xl/sharedStrings.xml"] if "xl/sharedStrings.xml" in names else []
    if workbook_name not in names or relationships_name not in names:
        return fallback_sheets, fallback_shared, []

    relationships = _office_relationships(
        path,
        archive,
        workbook_name,
        relationships_name,
    )
    root = ElementTree.fromstring(_read_zip_member(path, archive, workbook_name))
    sheets: list[str] = []
    for node in root.iter():
        if _local_name(node.tag) != "sheet":
            continue
        relationship_id = _office_document_relationship_id(node)
        target = relationships.get(relationship_id or "")
        if target and target[1].endswith("/worksheet") and target[0] in names:
            sheets.append(target[0])
    shared_strings = [
        target
        for target, relationship_type in relationships.values()
        if relationship_type.endswith("/sharedStrings") and target in names
    ]
    return (
        list(dict.fromkeys(sheets)) or fallback_sheets,
        list(dict.fromkeys(shared_strings)) or fallback_shared,
        [workbook_name, relationships_name],
    )


def _office_relationships(
    path: Path,
    archive: zipfile.ZipFile,
    source_member: str,
    relationships_member: str,
) -> dict[str, tuple[str, str]]:
    """Return internal OOXML relationships keyed by their relationship IDs."""

    root = ElementTree.fromstring(_read_zip_member(path, archive, relationships_member))
    relationships: dict[str, tuple[str, str]] = {}
    for node in root:
        if _local_name(node.tag) != "Relationship":
            continue
        if (_attribute_by_local_name(node, "TargetMode") or "").lower() == "external":
            continue
        relationship_id = _attribute_by_local_name(node, "Id")
        target = _attribute_by_local_name(node, "Target")
        relationship_type = _attribute_by_local_name(node, "Type")
        if not relationship_id or not target or not relationship_type:
            continue
        resolved = _resolve_office_relationship_target(source_member, target)
        if resolved is not None:
            relationships[relationship_id] = (resolved, relationship_type)
    return relationships


def _resolve_office_relationship_target(source_member: str, target: str) -> str | None:
    """Resolve an OOXML relationship without allowing traversal outside the archive root."""

    if target.startswith("/"):
        parts = list(PurePosixPath(target.lstrip("/")).parts)
    else:
        parts = list(PurePosixPath(source_member).parent.parts)
        parts.extend(PurePosixPath(target).parts)
    normalized: list[str] = []
    for part in parts:
        if part in {"", "."}:
            continue
        if part == "..":
            if not normalized:
                return None
            normalized.pop()
        else:
            normalized.append(part)
    return "/".join(normalized)


def _attribute_by_local_name(node: Element, local_name: str) -> str | None:
    return next(
        (str(value) for key, value in node.attrib.items() if _local_name(key) == local_name),
        None,
    )


def _office_document_relationship_id(node: Element) -> str | None:
    return next(
        (
            str(value)
            for key, value in node.attrib.items()
            if key.endswith("}id") and "officeDocument/2006/relationships" in key
        ),
        None,
    )


def _xlsx_shared_strings(
    path: Path,
    archive: zipfile.ZipFile,
    member_name: str | None,
) -> list[str]:
    if member_name is None:
        return []
    root = ElementTree.fromstring(_read_zip_member(path, archive, member_name))
    return [_xlsx_display_text(item).strip() for item in root if _local_name(item.tag) == "si"]


def _xlsx_sheet_text(xml_payload: bytes, shared_strings: list[str]) -> str:
    """Render a sheet as tab-separated rows whose cells stay under their columns.

    A workbook omits empty cells, so a row with a gap would otherwise shift
    every later cell left, under the wrong header, and a reader pairing cells
    with headers would pair them wrongly. Each cell is placed by its reference
    ("C5" is the third column); a gap is an empty field. Columns empty in every
    row before the first used one are left out, and so is a row's run past the
    table that only repeats what the row already says (_beyond_the_table).
    """

    return _rows_text(_xlsx_sheet_rows(xml_payload, shared_strings))


def _xlsx_sheet_rows(
    xml_payload: bytes, shared_strings: list[str], dates: _XlsxDates | None = None
) -> list[dict[int, str]]:
    """A sheet's non-empty rows, each cell under its column (see _xlsx_sheet_text).

    A number in a cell formatted as a date reads as the ISO date it stands
    for (``dates``), not as its serial day number.
    """

    root = ElementTree.fromstring(xml_payload)
    rows: list[dict[int, str]] = []
    for row in root.iter():
        if _local_name(row.tag) != "row":
            continue
        cells: dict[int, str] = {}
        next_column = 0
        for cell in row:
            if _local_name(cell.tag) != "c":
                continue
            column = _xlsx_column_index(cell.attrib.get("r", ""))
            if column is None:
                column = next_column
            next_column = column + 1
            value = _xlsx_cell_text(cell, shared_strings)
            if value and dates is not None and not cell.attrib.get("t"):
                value = dates.text(cell.attrib.get("s"), value)
            if value:
                cells[column] = value
        if cells:
            rows.append(cells)
    return _beyond_the_table(rows) if rows else rows


_XLSX_STYLES = "xl/styles.xml"
# Built-in number formats that show a date (14-17, 22 and the East Asian
# 27-36 and 50-58); those that show only a time are left as numbers.
_XLSX_DATE_FORMATS = frozenset({14, 15, 16, 17, 22, *range(27, 37), *range(50, 59)})
_XLSX_QUOTED_RE = re.compile(r'"[^"]*"|\[[^\]]*\]|\\.')
_XLSX_DAY_ZERO = datetime(1899, 12, 30)
_XLSX_1904_DAYS = 1462


@dataclass(frozen=True)
class _XlsxDates:
    """Which cell styles show a date, and the day a workbook counts from."""

    styles: frozenset[int]
    date1904: bool = False

    def text(self, style: str | None, value: str) -> str:
        if style is None or not style.isdigit() or int(style) not in self.styles:
            return value
        try:
            serial = float(value)
            moment = _XLSX_DAY_ZERO + timedelta(
                days=serial + (_XLSX_1904_DAYS if self.date1904 else 0)
            )
        except (ValueError, OverflowError):
            return value
        moment = moment.replace(microsecond=0)
        return moment.date().isoformat() if moment.time() == time(0) else moment.isoformat()


def _xlsx_dates(path: Path, archive: zipfile.ZipFile, has_styles: bool) -> _XlsxDates:
    """The styles of a workbook whose number format shows a date."""

    if not has_styles:
        return _XlsxDates(frozenset())
    root = ElementTree.fromstring(_read_zip_member(path, archive, _XLSX_STYLES))
    custom: dict[int, str] = {}
    formats: list[int] = []
    for node in root.iter():
        name = _local_name(node.tag)
        if name == "numFmt" and node.attrib.get("numFmtId", "").isdigit():
            custom[int(node.attrib["numFmtId"])] = node.attrib.get("formatCode", "")
        elif name == "cellXfs":
            formats = [
                int(xf.attrib.get("numFmtId", "0") or 0)
                for xf in node
                if _local_name(xf.tag) == "xf"
            ]
    styles = frozenset(
        index
        for index, number_format in enumerate(formats)
        if number_format in _XLSX_DATE_FORMATS
        or (number_format in custom and _shows_date(custom[number_format]))
    )
    date1904 = False
    if "xl/workbook.xml" in archive.namelist():
        workbook = ElementTree.fromstring(_read_zip_member(path, archive, "xl/workbook.xml"))
        date1904 = any(
            _local_name(node.tag) == "workbookPr"
            and node.attrib.get("date1904", "").lower() in {"1", "true"}
            for node in workbook.iter()
        )
    return _XlsxDates(styles, date1904)


def _shows_date(format_code: str) -> bool:
    """Whether a custom number format shows a day or a year (an "m" alone may be minutes)."""

    bare = _XLSX_QUOTED_RE.sub("", format_code).lower()
    return "y" in bare or "d" in bare


def _rows_text(rows: list[dict[int, str]]) -> str:
    if not rows:
        return ""
    first = min(min(cells) for cells in rows)
    return "\n".join(
        "\t".join(cells.get(column, "") for column in range(first, max(cells) + 1))
        for cells in rows
    )


def _grid(rows: list[dict[int, str]]) -> list[list[str]]:
    """Rows as lists of cells from the sheet's first used column."""

    if not rows:
        return []
    first = min(min(cells) for cells in rows)
    return [[cells.get(column, "") for column in range(first, max(cells) + 1)] for cells in rows]


def _delimited_rows(text: str, suffix: str) -> list[list[str]]:
    """A CSV or TSV file's rows; a CSV may use commas, semicolons, tabs or pipes.

    The delimiter is the one that splits the file's first records into the
    same number of fields most often - a semicolon file of decimal commas has
    more commas than semicolons, but only its semicolons split it evenly -
    and quoted fields keep the line breaks inside them.
    """

    delimiter = "\t" if suffix == ".tsv" else _delimiter(text)
    return list(csv.reader(io.StringIO(text, newline=""), delimiter=delimiter))


_DELIMITERS = (",", ";", "\t", "|")
_DELIMITER_SAMPLE_RECORDS = 50
_MIN_DELIMITED_FIELDS = 2


def _delimiter(text: str) -> str:
    sample = text[:200_000]
    best: tuple[float, int, str] | None = None
    for mark in _DELIMITERS:
        reader = csv.reader(io.StringIO(sample, newline=""), delimiter=mark)
        try:
            widths = [len(row) for row in islice(reader, _DELIMITER_SAMPLE_RECORDS) if row]
        except csv.Error:
            continue
        if not widths:
            continue
        width, count = Counter(widths).most_common(1)[0]
        if width < _MIN_DELIMITED_FIELDS:
            continue
        # How evenly the mark splits the records, then into how many fields.
        score = (count / len(widths), width, mark)
        if best is None or score[:2] > best[:2]:
            best = score
    return best[2] if best else ","


def _xlsx_sheet_titles(path: Path, archive: zipfile.ZipFile, members: list[str]) -> dict[str, str]:
    """The name each worksheet part has in the workbook, as its tab shows it."""

    names = set(archive.namelist())
    workbook_name = "xl/workbook.xml"
    relationships_name = "xl/_rels/workbook.xml.rels"
    if workbook_name not in names or relationships_name not in names:
        return {}
    relationships = _office_relationships(path, archive, workbook_name, relationships_name)
    root = ElementTree.fromstring(_read_zip_member(path, archive, workbook_name))
    titles: dict[str, str] = {}
    for node in root.iter():
        if _local_name(node.tag) != "sheet":
            continue
        target = relationships.get(_office_document_relationship_id(node) or "")
        title = node.attrib.get("name")
        if target and title and target[0] in members:
            titles[target[0]] = title
    return titles


# The rows that must use a column for it to be part of the table, and how often
# a run past it must repeat one sequence to be read as a copy of that sequence.
_TABLE_ROWS = 2
_REPEATS = 3


def _beyond_the_table(rows: list[dict[int, str]]) -> list[dict[int, str]]:
    """Keep one copy of a sequence a row repeats past the table's last column.

    A row copied across the sheet - out to its last column, sixteen thousand
    cells wide - repeats a few cells thousands of times, and read as text it
    is a line of hundreds of thousands of characters that says what its first
    copy says. The table ends at the last column two rows use; a row's run past
    it that repeats one sequence at least three times keeps the sequence once,
    and any other run is kept whole.
    """

    used: Counter[int] = Counter(column for cells in rows for column in cells)
    shared = [column for column, count in used.items() if count >= _TABLE_ROWS]
    if not shared:
        return rows
    last = max(shared)
    trimmed: list[dict[int, str]] = []
    for cells in rows:
        beyond = sorted(column for column in cells if column > last)
        period = _period([cells[column] for column in beyond])
        if period is None:
            trimmed.append(cells)
            continue
        keep = set(beyond[:period])
        trimmed.append(
            {column: value for column, value in cells.items() if column <= last or column in keep}
        )
    return trimmed


def _period(values: list[str]) -> int | None:
    """The length of the sequence ``values`` repeats at least ``_REPEATS`` times, if any."""

    for period in range(1, len(values) // _REPEATS + 1):
        if all(value == values[index % period] for index, value in enumerate(values)):
            return period
    return None


def _xlsx_column_index(reference: str) -> int | None:
    """The zero-based column of a cell reference such as "AB12", or None without one."""

    letters = ""
    for character in reference:
        if not ("A" <= character.upper() <= "Z"):
            break
        letters += character.upper()
    if not letters:
        return None
    index = 0
    for character in letters:
        index = index * 26 + (ord(character) - ord("A") + 1)
    return index - 1


def _xlsx_cell_text(cell: Element, shared_strings: list[str]) -> str:
    cell_type = cell.attrib.get("t")
    if cell_type == "inlineStr":
        return _xlsx_display_text(cell).strip()
    value = next((child.text or "" for child in cell if _local_name(child.tag) == "v"), "")
    if cell_type == "s" and value.isdigit():
        index = int(value)
        if index < len(shared_strings):
            return shared_strings[index]
        return ""
    return value.strip()


def _xlsx_display_text(node: Element, depth: int = 0) -> str:
    """Render cell text while excluding phonetic pronunciation guides."""

    _validate_office_xml_depth(depth)
    if _local_name(node.tag) == "rPh":
        return ""
    if _local_name(node.tag) == "t":
        return node.text or ""
    parts: list[str] = []
    for child in node:
        _append_run(parts, child, _xlsx_display_text(child, depth + 1))
    return "".join(parts)


def _validate_office_xml_depth(depth: int) -> None:
    if depth > MAX_OFFICE_XML_DEPTH:
        raise ValueError(f"Office XML nesting exceeds the {MAX_OFFICE_XML_DEPTH} level limit")


def _read_text_document(path: Path, *, sniff_html_charset: bool = False) -> str:
    """Decode bounded text using BOMs, HTML declarations, and mixed-byte recovery."""

    size_bytes = path.stat().st_size
    if size_bytes > MAX_TEXT_BYTES:
        raise ValueError(
            f"Text file {path} contains {size_bytes} bytes, above the {MAX_TEXT_BYTES} byte limit"
        )
    payload = path.read_bytes()
    encoding = next(
        (name for marker, name in _TEXT_BOMS if payload.startswith(marker)),
        None,
    )
    bom_encoding = encoding is not None
    declared_encoding = False
    if encoding is None and sniff_html_charset:
        parser = _HtmlCharsetParser()
        parser.feed(payload[:8192].decode("ascii", errors="ignore"))
        if parser.encoding is not None:
            encoding = parser.encoding
            declared_encoding = True
    if encoding is None:
        encoding = _bomless_unicode_encoding(payload) or "utf-8-sig"
    try:
        text = payload.decode(encoding)
    except LookupError:
        if not declared_encoding:
            raise ValueError(f"Unsupported text encoding {encoding!r} in {path}") from None
        text = _decode_mixed_utf8(payload)
    except UnicodeDecodeError:
        normalized_encoding = encoding.replace("_", "-").casefold()
        if bom_encoding and normalized_encoding.startswith(("utf-16", "utf-32")):
            text = payload.decode(encoding, errors="replace")
        elif normalized_encoding in {"utf-8", "utf-8-sig"}:
            text = _decode_mixed_utf8(payload)
        else:
            text = _decode_legacy_bytes(payload)
    if "\x00" in text:
        raise ValueError(f"Decoded text file contains NUL characters: {path}")
    return text.lstrip("\ufeff")


def _bomless_unicode_encoding(payload: bytes) -> str | None:
    """Recognize strongly patterned BOM-less UTF-16/32 without guessing prose encodings."""

    sample = payload[:_ENCODING_SNIFF_BYTES]
    if len(sample) >= _UTF32_MIN_SNIFF_BYTES:
        quartets = len(sample) // 4
        if quartets:
            lanes = [sample[index::4].count(0) / quartets for index in range(4)]
            if all(lanes[index] > _UTF32_ZERO_LANE_RATIO for index in (1, 2, 3)):
                return "utf-32-le"
            if all(lanes[index] > _UTF32_ZERO_LANE_RATIO for index in (0, 1, 2)):
                return "utf-32-be"
    if len(sample) >= _UTF16_MIN_SNIFF_BYTES:
        pairs = len(sample) // 2
        even_zero = sample[0::2].count(0) / pairs
        odd_zero = sample[1::2].count(0) / pairs
        if odd_zero > _UTF16_ZERO_LANE_RATIO and even_zero < _UTF16_NONZERO_LANE_RATIO:
            return "utf-16-le"
        if even_zero > _UTF16_ZERO_LANE_RATIO and odd_zero < _UTF16_NONZERO_LANE_RATIO:
            return "utf-16-be"
    return None


def _decode_mixed_utf8(payload: bytes) -> str:
    """Preserve valid UTF-8 spans while decoding isolated legacy bytes as CP1252."""

    decoded = payload.decode("utf-8-sig", errors="surrogateescape")
    return re.sub(
        r"[\udc80-\udcff]+",
        lambda match: _decode_legacy_bytes(
            bytes(ord(character) - 0xDC00 for character in match.group())
        ),
        decoded,
    )


def _decode_legacy_bytes(payload: bytes) -> str:
    """Prefer Windows-1252 typography while retaining every byte via Latin-1."""

    try:
        return payload.decode("cp1252")
    except UnicodeDecodeError:
        return payload.decode("latin-1")


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]
