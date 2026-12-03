# SPDX-License-Identifier: Apache-2.0
"""Data files read as data tables: statistical, columnar and record formats, and
the spreadsheets ``builtin_text`` reads besides ``.xlsx``.

A statistical file (SPSS ``.sav``/``.zsav``/``.por``, Stata ``.dta``, SAS
``.sas7bdat``/``.xpt``), a columnar file (Parquet, Feather/Arrow) and a file
of JSON records is a table by construction: its reader gives each column's
values and whatever the file says they mean - a statistical file's variable
labels, value labels and measurement levels are its codebook - and the table
is built by ``kg_processor.application.data_tables.table_from_columns``. A
legacy Excel (``.xls``) or OpenDocument (``.ods``) workbook is read sheet by
sheet as text cells and tested for the shape of a table like an ``.xlsx``.

Each file reads as pages too: a table small enough to read row by row as its
rows, one too large as its description (see ``describe_data_table``).

Every reader bounds what it holds before it holds it: a file of more cells
than ``MAX_CELLS`` - counted before its values are decoded wherever the format
says how many there are - is refused with the reason, never read in part.
"""

from __future__ import annotations

import base64
import codecs
import json
import math
import re
import zipfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyreadstat
import xlrd  # type: ignore[import-untyped]
from defusedxml import ElementTree
from pyarrow import feather, ipc

from kg_processor.application.data_tables import (
    ColumnSource,
    SheetGrid,
    describe_data_table,
    read_data_tables,
    table_from_columns,
)
from kg_processor.domain.data_tables import DataTable, DataValue

STATISTICAL_SUFFIXES = frozenset({".sav", ".zsav", ".por", ".dta", ".sas7bdat", ".xpt"})
COLUMNAR_SUFFIXES = frozenset({".parquet", ".feather", ".arrow"})
RECORD_SUFFIXES = frozenset({".jsonl", ".ndjson", ".json"})
SPREADSHEET_SUFFIXES = frozenset({".xls", ".ods"})
DATA_FILE_SUFFIXES = (
    STATISTICAL_SUFFIXES | COLUMNAR_SUFFIXES | RECORD_SUFFIXES | SPREADSHEET_SUFFIXES
)

# A file is read whole into memory, about 75 bytes a cell; one with more
# filled cells than this is refused with a reason rather than read in part.
MAX_CELLS = 20_000_000
# A text file (JSON) or an archive member (an OpenDocument sheet) is read only
# up to this size, as the built-in parser reads any other text or Office part.
MAX_FILE_BYTES = 50 * 1024 * 1024
# One cell's text is kept up to this many characters, and a table's rows read
# as its page only up to this many; a longer table reads as its description.
_CELL_CHARACTERS = 10_000
_PAGE_CHARACTERS = 2_000_000
# A JSON document's text, when it is not a list of records, reads as its page
# up to this many characters.
_JSON_PAGE_CHARACTERS = 200_000
# A JSON Lines file may hold this share of lines that are no JSON object and
# still be a table; a file with more is read as text.
_BAD_LINE_SHARE = 0.1
_LEVELS = frozenset({"nominal", "ordinal", "scale"})
# Nested JSON objects are flattened into dotted columns ("address.city") this deep.
_JSON_DEPTH = 3
# Whole numbers past this lose digits as floats, and are kept as their text.
_EXACT_INTEGER = 2**53
_EXACT_DIGITS = 15
# A missing-value range a statistical file declares is listed code by code up
# to this wide.
_MISSING_RANGE = 100
_ODS_NS = {
    "office": "urn:oasis:names:tc:opendocument:xmlns:office:1.0",
    "table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
    "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
}
_ODS_DURATION_RE = re.compile(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?")
_TEXT_BOMS = (
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)


class DataFileTooLargeError(ValueError):
    """A data file holds more than is read into memory at once."""


@dataclass(frozen=True)
class DataFileRead:
    """A data file's tables, and the text each of its pages reads as, page 1 first."""

    tables: list[DataTable]
    pages: list[str]


def read_data_file(path: Path) -> DataFileRead:
    """Read a data file of any suffix in ``DATA_FILE_SUFFIXES``."""

    suffix = path.suffix.lower()
    if suffix in STATISTICAL_SUFFIXES:
        return _typed(path, *_statistical_columns(path))
    if suffix in COLUMNAR_SUFFIXES:
        return _typed(path, _columnar_columns(path), None)
    if suffix in RECORD_SUFFIXES:
        return _records(path)
    if suffix == ".xls":
        return _sheets(path, _xls_grids(path))
    if suffix == ".ods":
        return _sheets(path, _ods_grids(path))
    raise ValueError(f"not a data file: {path.name}")


def _typed(
    path: Path,
    columns: list[ColumnSource],
    labels_from: str | None,
    extra_pages: Iterable[str] = (),
) -> DataFileRead:
    """A file that is one table: the table, and the page it reads as."""

    if not columns:
        return DataFileRead(tables=[], pages=["", *extra_pages])
    table = table_from_columns(path.stem, 1, columns, labels_from=labels_from)
    rows = None if table.described else _rows_text(table)
    if rows is None:
        # Too many cells, or too much text, to read row by row: the table
        # reads as its description.
        table = table.model_copy(update={"described": True})
        page = describe_data_table(table, path.name)
    else:
        page = rows
    return DataFileRead(tables=[table], pages=[page, *extra_pages])


def _rows_text(table: DataTable) -> str | None:
    """A table's rows as tab-separated lines under its header, codes shown by their labels.

    None when they run past ``_PAGE_CHARACTERS``.
    """

    lines = ["\t".join(column.name for column in table.columns)]
    size = len(lines[0])
    for row in range(table.row_count):
        cells = []
        for column in table.columns:
            value = column.values[row] if row < len(column.values) else None
            text = "" if value is None else _code(value)
            label = column.value_labels.get(text, text)
            cells.append(label.replace("\t", " ").replace("\n", " "))
        line = "\t".join(cells)
        size += len(line) + 1
        if size > _PAGE_CHARACTERS:
            return None
        lines.append(line)
    return "\n".join(lines)


def _sheets(path: Path, grids: list[SheetGrid]) -> DataFileRead:
    """A workbook's sheets as pages, each tested for the shape of a data table."""

    read = read_data_tables(grids, path.name)
    pages = [
        read.pages.get(grid.page_number)
        or "\n".join("\t".join(row).rstrip() for row in grid.rows if any(row))
        for grid in grids
    ]
    return DataFileRead(tables=read.tables, pages=pages or [""])


# ---------------------------------------------------------------------------
# Statistical files

_STATISTICAL_KINDS = {
    ".sav": "SPSS",
    ".zsav": "SPSS",
    ".por": "SPSS",
    ".dta": "Stata",
    ".sas7bdat": "SAS",
    ".xpt": "SAS",
}


def _statistical_columns(path: Path) -> tuple[list[ColumnSource], str | None]:
    """A statistical file's columns, with its variable labels, value labels and levels.

    A value the file declares missing (an SPSS user-missing code) is a blank,
    and its label says it is a missing value, so a question about who refused
    or did not know is told why those rows have none.
    """

    readers: dict[str, Any] = {
        ".sav": pyreadstat.read_sav,
        ".zsav": pyreadstat.read_sav,
        ".por": pyreadstat.read_por,
        ".dta": pyreadstat.read_dta,
        ".sas7bdat": pyreadstat.read_sas7bdat,
        ".xpt": pyreadstat.read_xport,
    }
    reader = readers[path.suffix.lower()]
    _, meta = reader(str(path), metadataonly=True)
    width = max(len(meta.column_names), 1)
    if meta.number_rows is not None:
        _check_size(path, int(meta.number_rows) * width)
        frame, meta = reader(str(path))
    else:
        # A format that does not say how many rows it holds is read one row
        # past the limit, to tell whether it passes it.
        limit = MAX_CELLS // width + 1
        frame, meta = reader(str(path), row_limit=limit)
        _check_size(path, len(frame) * width if len(frame) < limit else MAX_CELLS + 1)
    names_to_labels = dict(meta.column_names_to_labels or {})
    value_labels = dict(meta.variable_value_labels or {})
    levels = dict(getattr(meta, "variable_measure", None) or {})
    missing = _declared_missing(_missing_meta(reader, path, meta))
    columns = [
        ColumnSource(
            name=str(name),
            values=[_cell(value) for value in frame[name].tolist()],
            **_label_or_question(names_to_labels.get(name)),
            value_labels=_value_labels(value_labels.get(name, {}), missing.get(str(name), set())),
            level=_level(levels.get(name)),
        )
        for name in meta.column_names
    ]
    labelled = any(column.label or column.question or column.value_labels for column in columns)
    kind = _STATISTICAL_KINDS[path.suffix.lower()]
    return columns, (f"the {kind} file's own variable and value labels" if labelled else None)


def _missing_meta(reader: Any, path: Path, meta: Any) -> Any:
    """The file's metadata with its declared missing values, which a plain read leaves out."""

    try:
        _, declared = reader(str(path), metadataonly=True, user_missing=True)
    except TypeError:
        # A reader that takes no user_missing (SPSS portable, SAS transport).
        return meta
    return declared


def _declared_missing(meta: Any) -> dict[str, set[str]]:
    """The codes each variable declares missing, as text: SPSS ranges and values."""

    declared: dict[str, set[str]] = {}
    for name, ranges in (getattr(meta, "missing_ranges", None) or {}).items():
        for item in ranges or []:
            low, high = item.get("lo"), item.get("hi")
            codes: set[str] = set()
            numeric = isinstance(low, int | float) and isinstance(high, int | float)
            if numeric and float(high) - float(low) <= _MISSING_RANGE:
                codes = {_code(float(value)) for value in range(int(low), int(high) + 1)}
            else:
                codes = {_code(_cell(bound)) for bound in (low, high) if _cell(bound) is not None}
            declared.setdefault(str(name), set()).update(codes)
    for name, values in (getattr(meta, "missing_user_values", None) or {}).items():
        declared.setdefault(str(name), set()).update(
            _code(_cell(value)) for value in values if _cell(value) is not None
        )
    return declared


def _value_labels(labels: dict[object, object], missing: set[str]) -> dict[str, str]:
    """A variable's value labels keyed by its codes as text: 1.0 is "1"."""

    coded: dict[str, str] = {}
    for code, label in labels.items():
        key = _cell(code)
        if key is None or label is None:
            continue
        text = _code(key)
        coded[text] = f"{label} (missing value)" if text in missing else str(label)
    return coded


def _level(value: object) -> str | None:
    level = str(value or "").lower()
    return level if level in _LEVELS else None


def _label_or_question(value: object) -> dict[str, str | None]:
    """A variable's label; one that asks is the variable's question."""

    text = " ".join(str(value).split()) if value is not None else ""
    if not text:
        return {"label": None}
    if text.endswith("?"):
        return {"label": None, "question": text}
    return {"label": text}


# ---------------------------------------------------------------------------
# Columnar files


def _columnar_columns(path: Path) -> list[ColumnSource]:
    """A Parquet, Feather or Arrow file's columns, decoded to plain values."""

    table = _arrow_table(path)
    columns: list[ColumnSource] = []
    for field_, column in zip(table.schema, table.columns, strict=True):
        description = (field_.metadata or {}).get(b"description")
        columns.append(
            ColumnSource(
                name=field_.name,
                values=[_cell(value) for value in column.to_pylist()],
                label=description.decode("utf-8", "replace") if description else None,
            )
        )
    return columns


def _arrow_table(path: Path) -> pa.Table:
    """A columnar file's table, its size checked from its metadata before it is read."""

    if path.suffix.lower() == ".parquet":
        parquet = cast(Any, pq).ParquetFile(path)
        _check_size(path, parquet.metadata.num_rows * parquet.metadata.num_columns)
        _check_nested(path, parquet.schema_arrow)
        return cast(pa.Table, parquet.read())
    try:
        reader = cast(Any, ipc).open_file(pa.memory_map(str(path)))
    except pa.ArrowInvalid:
        return _arrow_stream(path)
    _check_nested(path, reader.schema)
    # Batches of an Arrow file are mapped, not read: counting their rows
    # touches only their headers.
    rows = sum(reader.get_batch(index).num_rows for index in range(reader.num_record_batches))
    _check_size(path, rows * len(reader.schema))
    return cast(pa.Table, reader.read_all())


def _arrow_stream(path: Path) -> pa.Table:
    """An Arrow stream's table, counted batch by batch; Feather version 1 read whole."""

    try:
        stream = cast(Any, ipc).open_stream(pa.memory_map(str(path)))
    except pa.ArrowInvalid:
        # Feather version 1 is neither an Arrow file nor a stream.
        table = cast(pa.Table, cast(Any, feather).read_table(str(path)))
        _check_size(path, table.num_rows * table.num_columns)
        _check_nested(path, table.schema)
        return table
    _check_nested(path, stream.schema)
    batches = []
    cells = 0
    for batch in stream:
        cells += batch.num_rows * batch.num_columns
        _check_size(path, cells)
        batches.append(batch)
    return pa.Table.from_batches(batches, schema=stream.schema)


def _check_nested(path: Path, schema: pa.Schema) -> None:
    """Refuse a list column: one cell of it may hold any number of values.

    A struct is a few named fields, kept as JSON text as a nested JSON object
    is; a list's length is bounded by nothing the size check reads.
    """

    for field_ in schema:
        if pa.types.is_list(field_.type) or pa.types.is_large_list(field_.type):
            raise DataFileTooLargeError(
                f"{path.name}: column {field_.name} holds lists, which a data table does not keep"
            )


# ---------------------------------------------------------------------------
# JSON records


def _records(path: Path) -> DataFileRead:
    """A file of JSON records as a table; any other JSON document as a page of text.

    The fields beside a document's list of records (a title, a summary) read
    as a page of their own; JSON that does not parse reads as text.
    """

    text = _read_text(path)
    records: list[object] | None
    siblings: dict[str, object] = {}
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        records = _json_lines(text)
    else:
        try:
            document = json.loads(text)
        except ValueError:
            return DataFileRead(tables=[], pages=[_text_page(text)])
        records, siblings = _json_records(document)
    if not records or not all(isinstance(record, dict) for record in records):
        return DataFileRead(tables=[], pages=[_text_page(text)])
    rows = [_flat(cast(dict[str, object], record)) for record in records]
    names: dict[str, None] = {}
    for row in rows:
        names.update(dict.fromkeys(row))
    # Sparse records - each with a few keys of many - count the cells they fill.
    _check_size(path, sum(len(row) for row in rows))
    columns = [
        ColumnSource(name=name, values=[_cell(row.get(name)) for row in rows]) for name in names
    ]
    extra = (
        [_text_page(json.dumps(siblings, ensure_ascii=False, indent=1, default=_json_default))]
        if siblings
        else []
    )
    return _typed(path, columns, None, extra)


def _json_lines(text: str) -> list[object] | None:
    """A JSON Lines file's records, without lines that hold none; None when too many do not."""

    lines = [line for line in text.splitlines() if line.strip()]
    records: list[object] = []
    for line in lines:
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            records.append(value)
    if not lines or len(lines) - len(records) > _BAD_LINE_SHARE * len(lines):
        return None
    return records


def _json_records(document: object) -> tuple[list[object] | None, dict[str, object]]:
    """The records a JSON document holds - a list of them, or the one list an
    object wraps - and the object's other fields."""

    if isinstance(document, list):
        return document, {}
    if isinstance(document, dict):
        lists = {key: value for key, value in document.items() if isinstance(value, list)}
        if len(lists) == 1:
            key, records = next(iter(lists.items()))
            return records, {name: value for name, value in document.items() if name != key}
    return None, {}


def _flat(record: dict[str, object], prefix: str = "", depth: int = 1) -> dict[str, object]:
    """A record's nested objects as dotted columns; lists and deeper objects stay JSON.

    A dotted name a record also uses as a key of its own keeps both values,
    the nested one under the name with "(nested)" added.
    """

    flat: dict[str, object] = {}
    for key, value in record.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict) and depth < _JSON_DEPTH:
            for inner, item in _flat(cast(dict[str, object], value), f"{name}.", depth + 1).items():
                flat[f"{inner} (nested)" if inner in flat else inner] = item
        elif name in flat:
            flat[f"{name} (nested)"] = flat[name]
            flat[name] = value
        else:
            flat[name] = value
    return flat


def _read_text(path: Path) -> str:
    """A text file's text, its encoding taken from its byte order mark (UTF-8 without one)."""

    size = path.stat().st_size
    if size > MAX_FILE_BYTES:
        raise DataFileTooLargeError(
            f"{path.name} is {size:,} bytes, more than the {MAX_FILE_BYTES:,} a text file may have"
        )
    payload = path.read_bytes()
    for bom, encoding in _TEXT_BOMS:
        if payload.startswith(bom):
            return payload.decode(encoding, errors="replace")
    return payload.decode("utf-8", errors="replace")


def _text_page(text: str) -> str:
    if len(text) <= _JSON_PAGE_CHARACTERS:
        return text
    return (
        text[:_JSON_PAGE_CHARACTERS]
        + f"\n[... {len(text) - _JSON_PAGE_CHARACTERS:,} more characters not read]"
    )


# ---------------------------------------------------------------------------
# Legacy Excel and OpenDocument spreadsheets


def _xls_grids(path: Path) -> list[SheetGrid]:
    """A legacy Excel workbook's worksheets as text cells, row by row."""

    book = xlrd.open_workbook(str(path), on_demand=True)
    try:
        cells = sum(sheet.nrows * sheet.ncols for sheet in book.sheets())
        _check_size(path, cells)
        grids = []
        for index, sheet in enumerate(book.sheets(), start=1):
            rows = []
            for row in range(sheet.nrows):
                rows.append(
                    [
                        _xls_text(sheet.cell(row, column), book.datemode)
                        for column in range(sheet.ncols)
                    ]
                )
            grids.append(SheetGrid(sheet.name, index, rows))
        return grids
    finally:
        book.release_resources()


def _xls_text(cell: Any, datemode: int) -> str:
    if cell.ctype == xlrd.XL_CELL_DATE:
        return _xls_date(cell.value, datemode)
    if cell.ctype == xlrd.XL_CELL_NUMBER:
        return _code(float(cell.value))
    if cell.ctype == xlrd.XL_CELL_BOOLEAN:
        return "1" if cell.value else "0"
    if cell.ctype in {xlrd.XL_CELL_EMPTY, xlrd.XL_CELL_BLANK, xlrd.XL_CELL_ERROR}:
        return ""
    return str(cell.value).strip()


def _xls_date(value: float, datemode: int) -> str:
    """A date cell as an ISO date, date and time, or - with no date part - time."""

    try:
        year, month, day, hour, minute, second = xlrd.xldate_as_tuple(value, datemode)
    except (ValueError, OverflowError, xlrd.xldate.XLDateError):
        return str(value)
    if (year, month, day) == (0, 0, 0):
        return time(hour, minute, second).isoformat()
    return _iso(datetime(year, month, day, hour, minute, second))


def _ods_grids(path: Path) -> list[SheetGrid]:
    """An OpenDocument spreadsheet's sheets as text cells, row by row."""

    with zipfile.ZipFile(path) as archive:
        member = archive.getinfo("content.xml")
        if member.file_size > MAX_FILE_BYTES:
            raise DataFileTooLargeError(
                f"{path.name}: its sheets are {member.file_size:,} bytes of XML, more than the "
                f"{MAX_FILE_BYTES:,} read"
            )
        content = archive.read(member)
    root = ElementTree.fromstring(content)
    budget = _CellBudget(path)
    # The workbook's own sheets: a table nested in a shape or a cell is none.
    sheets = [
        sheet
        for body in root.iter(f"{{{_ODS_NS['office']}}}spreadsheet")
        for sheet in body
        if sheet.tag == f"{{{_ODS_NS['table']}}}table"
    ]
    return [
        SheetGrid(sheet.attrib.get(f"{{{_ODS_NS['table']}}}name"), index, _ods_rows(sheet, budget))
        for index, sheet in enumerate(sheets, start=1)
    ]


class _CellBudget:
    """The cells a workbook may still expand into, counted before they are made."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.used = 0

    def spend(self, cells: int) -> None:
        self.used += cells
        _check_size(self.path, self.used)


def _ods_rows(sheet: Any, budget: _CellBudget) -> list[list[str]]:
    """A sheet's rows, repeats expanded only where content follows them.

    A sheet's formatting often repeats an empty row or cell to the sheet's
    last row or column; such a run at the end is no content and is dropped,
    and every repeat that is kept counts towards the cell budget before it is
    expanded.
    """

    table = _ODS_NS["table"]
    runs: list[tuple[list[tuple[str, int]], int]] = []
    for row in _ods_children(sheet, "table-row"):
        cells: list[tuple[str, int]] = []
        for cell in row:
            tag = cell.tag.rsplit("}", 1)[-1]
            if tag not in {"table-cell", "covered-table-cell"}:
                continue
            repeat = max(int(cell.attrib.get(f"{{{table}}}number-columns-repeated", "1")), 1)
            cells.append((_ods_text(cell), repeat))
        while cells and not cells[-1][0]:
            cells.pop()
        repeat = max(int(row.attrib.get(f"{{{table}}}number-rows-repeated", "1")), 1)
        runs.append((cells, repeat))
    while runs and not runs[-1][0]:
        runs.pop()
    rows: list[list[str]] = []
    for cells, repeat in runs:
        budget.spend(max(sum(count for _, count in cells), 1) * repeat)
        expanded = [text for text, count in cells for _ in range(count)]
        rows.extend(list(expanded) for _ in range(repeat))
    return rows


def _ods_children(sheet: Any, name: str) -> Iterator[Any]:
    """A sheet's rows, including those inside row groups and header rows."""

    for child in sheet:
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == name:
            yield child
        elif tag in {"table-row-group", "table-header-rows", "table-rows"}:
            yield from _ods_children(child, name)


def _ods_text(cell: Any) -> str:
    office = _ODS_NS["office"]
    kind = cell.attrib.get(f"{{{office}}}value-type")
    text = ""
    if kind in {"float", "percentage", "currency"}:
        value = cell.attrib.get(f"{{{office}}}value")
        if value is not None:
            try:
                text = _code(float(value))
            except ValueError:
                text = str(value)
    elif kind == "date":
        text = str(cell.attrib.get(f"{{{office}}}date-value", ""))
    elif kind == "time":
        text = _ods_duration(str(cell.attrib.get(f"{{{office}}}time-value", "")))
    elif kind == "boolean":
        text = "1" if cell.attrib.get(f"{{{office}}}boolean-value") == "true" else "0"
    if text:
        return text
    paragraphs = cell.findall(f"{{{_ODS_NS['text']}}}p")
    return "\n".join(_ods_paragraph(paragraph) for paragraph in paragraphs).strip()


def _ods_paragraph(node: Any) -> str:
    """A paragraph's text with its spaces (``text:s``), tabs and line breaks."""

    text_ns = _ODS_NS["text"]
    parts = [node.text or ""]
    for child in node:
        tag = child.tag
        if tag == f"{{{text_ns}}}s":
            parts.append(" " * int(child.attrib.get(f"{{{text_ns}}}c", "1")))
        elif tag == f"{{{text_ns}}}tab":
            parts.append("\t")
        elif tag == f"{{{text_ns}}}line-break":
            parts.append("\n")
        else:
            parts.append(_ods_paragraph(child))
        parts.append(child.tail or "")
    return "".join(parts)


def _ods_duration(value: str) -> str:
    """An OpenDocument time ("PT10H30M00S") as a clock time ("10:30:00")."""

    match = _ODS_DURATION_RE.fullmatch(value)
    if not match:
        return value
    hours, minutes, seconds = (float(part or 0) for part in match.groups())
    return f"{int(hours):02d}:{int(minutes):02d}:{int(seconds):02d}"


# ---------------------------------------------------------------------------
# Values


def _cell(value: object) -> DataValue:
    """A decoded value as a data table keeps it: a number, text, or None for a blank.

    A whole number too large to be exact as a float keeps its text, as does a
    decimal with more digits than a float holds; a duration is its seconds.
    """

    cell: DataValue
    if value is None or value is pd.NaT or (isinstance(value, float) and math.isnan(value)):
        cell = None
    elif isinstance(value, bool):
        cell = 1.0 if value else 0.0
    elif isinstance(value, int):
        cell = float(value) if abs(value) <= _EXACT_INTEGER else str(value)
    elif isinstance(value, Decimal):
        exact = value.is_finite() and len(value.as_tuple().digits) <= _EXACT_DIGITS
        cell = float(value) if exact else str(value)
    elif isinstance(value, float):
        cell = value if math.isfinite(value) else None
    elif isinstance(value, timedelta):
        cell = value.total_seconds()
    elif isinstance(value, datetime | date | time):
        cell = _iso(value)
    elif isinstance(value, bytes):
        cell = _clip(base64.b64encode(value).decode("ascii")) or None
    elif isinstance(value, dict | list):
        cell = _clip(json.dumps(value, ensure_ascii=False, sort_keys=True, default=_json_default))
    else:
        # Anything else as its text: a pandas Timestamp's is ISO.
        isoformat = getattr(value, "isoformat", None)
        text = str(isoformat() if callable(isoformat) else value).strip()
        cell = _clip(text) or None
    return cell


def _json_default(value: object) -> object:
    """A nested value JSON cannot hold, as text: a date as ISO, bytes as base64."""

    if isinstance(value, datetime | date | time):
        return _iso(value)
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    return str(value)


def _iso(value: datetime | date | time) -> str:
    """A date as ISO text, without a time of midnight."""

    if isinstance(value, datetime) and value.time() == time(0) and value.tzinfo is None:
        return value.date().isoformat()
    return value.isoformat()


def _code(value: object) -> str:
    """A value as a codebook writes it: 1.0 is "1"."""

    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else repr(value)
    return str(value)


def _clip(text: str) -> str:
    if len(text) <= _CELL_CHARACTERS:
        return text
    return text[: _CELL_CHARACTERS - 1] + "…"


def _check_size(path: Path, cells: int) -> None:
    if cells > MAX_CELLS:
        raise DataFileTooLargeError(
            f"{path.name} holds {cells:,} cells, more than the {MAX_CELLS:,} a data file "
            "may have to be read as data"
        )
