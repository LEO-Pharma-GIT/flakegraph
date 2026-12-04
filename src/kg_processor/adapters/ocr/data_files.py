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
import pyarrow.compute as pc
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
# A file's cells may hold this many characters of text in all, and its decoded
# columns this many bytes - what a compressed or dictionary-encoded file can
# unpack to is bounded however small the file is.
MAX_CHARACTERS = 50_000_000
MAX_DECODED_BYTES = 512 * 1024 * 1024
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
# Text whose every other byte is mostly zero is UTF-16.
_UTF16_ZEROS = 0.3
_LEVELS = frozenset({"nominal", "ordinal", "scale"})
# A columnar file is decoded this many rows at a time.
_ARROW_BATCH_ROWS = 10_000
# Nested JSON objects are flattened into dotted columns ("address.city") this deep.
_JSON_DEPTH = 3
# Whole numbers past this lose digits as floats, and are kept as their text.
_EXACT_INTEGER = 2**53
_EXACT_DIGITS = 15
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

    A value the file declares missing (an SPSS user-missing code, a Stata
    ``.a``-``.z``) is a blank in its column, so no mean counts it; beside the
    column, "<name> (missing)" says which missing value each such row has,
    by its label, so who refused or did not know can still be counted.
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
    declared = _missing_meta(reader, path, meta)
    keep_missing = declared is not meta
    options: dict[str, Any] = {"user_missing": True} if keep_missing else {}
    if meta.number_rows is not None:
        rows = int(meta.number_rows)
        _check_size(path, rows * width)
        _check_text_width(path, meta, rows)
        frame, meta = reader(str(path), **options)
    else:
        # A format that does not say how many rows it holds is read one row
        # past the limit, to tell whether it passes it.
        limit = MAX_CELLS // width + 1
        frame, meta = reader(str(path), row_limit=limit, **options)
        _check_size(path, len(frame) * width if len(frame) < limit else MAX_CELLS + 1)
    names_to_labels = dict(meta.column_names_to_labels or {})
    value_labels = dict(meta.variable_value_labels or {})
    levels = dict(getattr(meta, "variable_measure", None) or {})
    missing = _declared_missing(declared)
    columns: list[ColumnSource] = []
    for name in meta.column_names:
        labels = _value_labels(value_labels.get(name, {}))
        raw = [_cell(value) for value in frame[name].tolist()]
        is_missing = missing.get(str(name))
        numeric = sum(1 for value in raw if isinstance(value, float))
        reasons: list[DataValue] = []
        values: list[DataValue] = []
        for value in raw:
            # Stata's extended missing values come as their letter in a numeric variable.
            letter = isinstance(value, str) and numeric and len(value) == 1 and value.isalpha()
            if letter or (is_missing is not None and value is not None and is_missing(value)):
                text = f".{value}" if letter else _code(value)
                reasons.append(labels.get(text) or labels.get(str(value)) or text)
                values.append(None)
            else:
                reasons.append(None)
                values.append(value)
        columns.append(
            ColumnSource(
                name=str(name),
                values=values,
                **_label_or_question(names_to_labels.get(name)),
                value_labels=labels,
                level=_level(levels.get(name)),
            )
        )
        if any(reason is not None for reason in reasons):
            columns.append(
                ColumnSource(
                    name=f"{name} (missing)",
                    values=reasons,
                    label=f"Which missing value {name} holds, where it holds one",
                )
            )
    labelled = any(column.label or column.question or column.value_labels for column in columns)
    kind = _STATISTICAL_KINDS[path.suffix.lower()]
    return columns, (f"the {kind} file's own variable and value labels" if labelled else None)


def _check_text_width(path: Path, meta: Any, rows: int) -> None:
    """Refuse a file whose text variables would unpack to more than the character budget."""

    types = dict(getattr(meta, "readstat_variable_types", None) or {})
    widths = dict(getattr(meta, "variable_storage_width", None) or {})
    per_row = sum(int(widths.get(name) or 0) for name, kind in types.items() if kind == "string")
    if per_row * rows > MAX_CHARACTERS:
        raise DataFileTooLargeError(
            f"{path.name}'s text variables hold up to {per_row * rows:,} characters, more than "
            f"the {MAX_CHARACTERS:,} a data file may have to be read as data"
        )


def _missing_meta(reader: Any, path: Path, meta: Any) -> Any:
    """The file's metadata with its declared missing values, which a plain read leaves out;
    ``meta`` itself for a format that declares none."""

    try:
        _, declared = reader(str(path), metadataonly=True, user_missing=True)
    except TypeError:
        # A reader that takes no user_missing (SPSS portable, SAS transport).
        return meta
    return declared


@dataclass(frozen=True)
class _Missing:
    """The values a variable declares missing: codes, and ranges of numbers."""

    codes: frozenset[str]
    ranges: tuple[tuple[object, object], ...]

    def __call__(self, value: DataValue) -> bool:
        if _code(value) in self.codes:
            return True
        return any(_within(value, low, high) for low, high in self.ranges)


def _within(value: DataValue, low: object, high: object) -> bool:
    if isinstance(value, float) and isinstance(low, int | float) and isinstance(high, int | float):
        return float(low) <= value <= float(high)
    return _code(value) in {_code(_cell(low)), _code(_cell(high))}


def _declared_missing(meta: Any) -> dict[str, _Missing]:
    """For each variable that declares missing values, which values are."""

    ranges_by_name = dict(getattr(meta, "missing_ranges", None) or {})
    values_by_name = dict(getattr(meta, "missing_user_values", None) or {})
    declared: dict[str, _Missing] = {}
    for name in {*ranges_by_name, *values_by_name}:
        ranges = tuple(
            (item.get("lo"), item.get("hi"))
            for item in ranges_by_name.get(name) or []
            if isinstance(item, dict)
        )
        cells = (_cell(value) for value in values_by_name.get(name) or [])
        codes = frozenset(_code(cell) for cell in cells if cell is not None)
        declared[str(name)] = _Missing(codes, ranges)
    return declared


def _value_labels(labels: dict[object, object]) -> dict[str, str]:
    """A variable's value labels keyed by its codes as text: 1.0 is "1"."""

    coded: dict[str, str] = {}
    for code, label in labels.items():
        key = _cell(code)
        if key is not None and label is not None:
            coded[_code(key)] = str(label)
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
    """A Parquet, Feather or Arrow file's columns, decoded batch by batch within the budget."""

    schema, batches = _arrow_batches(path)
    budget = _Budget(path)
    values: list[list[DataValue]] = [[] for _ in schema]
    for batch in batches:
        budget.spend_cells(batch.num_rows * batch.num_columns)
        budget.spend_bytes(batch.nbytes)
        for index, column in enumerate(batch.columns):
            values[index].extend(_decoded(column, budget))
    columns: list[ColumnSource] = []
    for field_, column_values in zip(schema, values, strict=True):
        description = (field_.metadata or {}).get(b"description")
        columns.append(
            ColumnSource(
                name=field_.name,
                values=_exact_integers(field_.type, column_values),
                label=description.decode("utf-8", "replace") if description else None,
            )
        )
    return columns


def _arrow_batches(path: Path) -> tuple[pa.Schema, Iterator[pa.RecordBatch]]:
    """A columnar file's schema and its batches, read one at a time.

    A Parquet file's row and column counts are checked from its footer before
    any batch is read; an Arrow file or stream is checked as each batch comes.
    """

    if path.suffix.lower() == ".parquet":
        parquet = cast(Any, pq).ParquetFile(path)
        _check_size(path, parquet.metadata.num_rows * parquet.metadata.num_columns)
        return parquet.schema_arrow, parquet.iter_batches(batch_size=_ARROW_BATCH_ROWS)
    try:
        reader = cast(Any, ipc).open_file(pa.memory_map(str(path)))
    except pa.ArrowInvalid:
        try:
            stream = cast(Any, ipc).open_stream(pa.memory_map(str(path)))
        except pa.ArrowInvalid:
            # Feather version 1 is neither an Arrow file nor a stream.
            table = cast(pa.Table, cast(Any, feather).read_table(str(path)))
            return table.schema, iter(table.to_batches(max_chunksize=_ARROW_BATCH_ROWS))
        return stream.schema, iter(stream)
    return reader.schema, (reader.get_batch(index) for index in range(reader.num_record_batches))


def _decoded(column: pa.Array, budget: _Budget) -> list[DataValue]:
    """One batch's values of a column, text clipped before it is unpacked.

    A dictionary-encoded column repeats one long string by reference; its
    dictionary is clipped first, so each row unpacks a clipped copy.
    """

    if pa.types.is_dictionary(column.type):
        dictionary = column.dictionary
        if pa.types.is_string(dictionary.type) or pa.types.is_large_string(dictionary.type):
            dictionary = cast(Any, pc).utf8_slice_codeunits(dictionary, 0, _CELL_CHARACTERS)
        column = pa.DictionaryArray.from_arrays(column.indices, dictionary)
    elif pa.types.is_string(column.type) or pa.types.is_large_string(column.type):
        column = cast(Any, pc).utf8_slice_codeunits(column, 0, _CELL_CHARACTERS)
    values = [_cell(value) for value in column.to_pylist()]
    budget.spend_characters(sum(len(value) for value in values if isinstance(value, str)))
    return values


def _exact_integers(kind: pa.DataType, values: list[DataValue]) -> list[DataValue]:
    """An integer column with a value no float holds exactly keeps every value as text.

    Such a column is an identifier (an order number), whose values a float
    would merge; kept as text, its values stay apart and are never summed.
    """

    if not pa.types.is_integer(kind) or not any(isinstance(value, str) for value in values):
        return values
    return [None if value is None else _code(value) for value in values]


# ---------------------------------------------------------------------------
# JSON records


def _records(path: Path) -> DataFileRead:
    """A file of JSON records as a table; any other JSON document as a page of text.

    The fields beside a document's list of records (a title, a summary) read
    as a page of their own; JSON that does not parse, and records too sparse
    to be a table of cells (a log whose every line has keys of its own), read
    as text.
    """

    text = _read_text(path)
    records: list[object] | None
    siblings: dict[str, object] = {}
    skipped = 0
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        records, skipped = _json_lines(text)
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
    # Every column holds a value per row, filled or not.
    if len(rows) * len(names) > MAX_CELLS:
        return DataFileRead(tables=[], pages=[_text_page(text)])
    budget = _Budget(path)
    budget.spend_characters(len(text))
    columns = [
        ColumnSource(name=name, values=[_cell(row.get(name)) for row in rows]) for name in names
    ]
    notes = dict(siblings)
    if skipped:
        notes["lines that are no JSON object and were left out"] = skipped
    extra = (
        [_text_page(json.dumps(notes, ensure_ascii=False, indent=1, default=_json_default))]
        if notes
        else []
    )
    return _typed(path, columns, None, extra)


def _json_lines(text: str) -> tuple[list[object] | None, int]:
    """A JSON Lines file's records and how many lines held none; None when too many did not.

    Records are split at line feeds only: a JSON string may hold any other
    line-separating character.
    """

    lines = [line for line in text.split("\n") if line.strip()]
    records: list[object] = []
    for line in lines:
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            records.append(value)
    skipped = len(lines) - len(records)
    if not lines or skipped > _BAD_LINE_SHARE * len(lines):
        return None, skipped
    return records, skipped


def _json_records(document: object) -> tuple[list[object] | None, dict[str, object]]:
    """The records a JSON document holds - a list of them, or the one list of
    objects an object wraps - and the object's other fields."""

    if isinstance(document, list):
        return document, {}
    if isinstance(document, dict):
        lists = {
            key: value
            for key, value in document.items()
            if isinstance(value, list) and value and all(isinstance(item, dict) for item in value)
        }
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
    # UTF-16 without a mark: one byte of each pair is zero for ASCII text.
    sample = payload[:4096]
    pairs = len(sample) // 2
    if pairs and sample[1::2].count(0) > _UTF16_ZEROS * pairs:
        return payload.decode("utf-16-le", errors="replace")
    if pairs and sample[0::2].count(0) > _UTF16_ZEROS * pairs:
        return payload.decode("utf-16-be", errors="replace")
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
    """A legacy Excel workbook's worksheets as text cells, one sheet loaded at a time."""

    size = path.stat().st_size
    if size > MAX_FILE_BYTES:
        raise DataFileTooLargeError(
            f"{path.name} is {size:,} bytes, more than the {MAX_FILE_BYTES:,} a workbook may have"
        )
    book = xlrd.open_workbook(str(path), on_demand=True)
    budget = _Budget(path)
    try:
        grids = []
        for index in range(book.nsheets):
            sheet = book.sheet_by_index(index)
            budget.spend_cells(sheet.nrows * sheet.ncols)
            rows = [
                [
                    _clip(_xls_text(sheet.cell(row, column), book.datemode))
                    for column in range(sheet.ncols)
                ]
                for row in range(sheet.nrows)
            ]
            budget.spend_characters(sum(len(cell) for row in rows for cell in row))
            grids.append(SheetGrid(sheet.name, index + 1, rows))
            book.unload_sheet(index)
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
    budget = _Budget(path)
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


class _Budget:
    """What a file may still unpack into - cells, characters, decoded bytes - counted
    before it is made."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.cells = 0
        self.characters = 0
        self.bytes = 0

    def spend_cells(self, cells: int) -> None:
        self.cells += cells
        _check_size(self.path, self.cells)

    def spend_characters(self, characters: int) -> None:
        self.characters += characters
        if self.characters > MAX_CHARACTERS:
            raise DataFileTooLargeError(
                f"{self.path.name} holds more than {MAX_CHARACTERS:,} characters of text, "
                "more than a data file may have to be read as data"
            )

    def spend_bytes(self, size: int) -> None:
        self.bytes += size
        if self.bytes > MAX_DECODED_BYTES:
            raise DataFileTooLargeError(
                f"{self.path.name} unpacks to more than {MAX_DECODED_BYTES:,} bytes of values"
            )


def _ods_rows(sheet: Any, budget: _Budget) -> list[list[str]]:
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
            cells.append((_clip(_ods_text(cell)), repeat))
        while cells and not cells[-1][0]:
            cells.pop()
        repeat = max(int(row.attrib.get(f"{{{table}}}number-rows-repeated", "1")), 1)
        runs.append((cells, repeat))
    while runs and not runs[-1][0]:
        runs.pop()
    rows: list[list[str]] = []
    for cells, repeat in runs:
        budget.spend_cells(max(sum(count for _, count in cells), 1) * repeat)
        budget.spend_characters(sum(len(text) * count for text, count in cells) * repeat)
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
            spaces = int(child.attrib.get(f"{{{text_ns}}}c", "1"))
            parts.append(" " * min(max(spaces, 0), _CELL_CHARACTERS))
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
